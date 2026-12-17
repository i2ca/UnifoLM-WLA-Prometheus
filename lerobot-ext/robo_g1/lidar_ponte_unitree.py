#!/usr/bin/env python
"""O lidar da UNITREE para o nosso formato ZMQ (09/11/2026): o caminho inverso do lidar_servidor.py.

Com o MID-360 de volta ao driver da Unitree (init USE_LIDAR=false), o SLAM dela funciona (slam_unitree.py), e esta
ponte mantém tudo o que já usava o nosso lidar (FAST-LIO, mapa da sala, mapas, Studio):

  rt/utlidar/cloud_livox_mid360 (PointCloud2) -> tcp://*:5558  [JSON {t0, t, n}, float32 (n,4) x,y,z,intensidade]
  rt/utlidar/imu_livox_mid360   (Imu)        -> tcp://*:5559  JSON {t, n, acc [g], gyro [rad/s]}

Os campos e unidades da Unitree são conferidos na primeira mensagem (o log diz o que chegou): aceleração em m/s² é
convertida para g; timestamp por ponto (ns ou s) vira t0/t do lote.

    python lidar_ponte_unitree.py [--interface eth0]
"""
import argparse
import json
import threading
import time
from dataclasses import dataclass

import cyclonedds.idl as idl
import cyclonedds.idl.annotations as annotate
import cyclonedds.idl.types as types
import numpy as np
import zmq


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interface", default="eth0")
    ap.add_argument("--porta", type=int, default=5558)
    ap.add_argument("--porta-imu", type=int, default=5559)
    a = ap.parse_args()
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import Quaternion_, Vector3_
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_

    @dataclass
    @annotate.final
    @annotate.autoid("sequential")
    class Imu_(idl.IdlStruct, typename="sensor_msgs.msg.dds_.Imu_"):   # sensor_msgs/Imu (com as covariâncias)
        header: Header_
        orientation: Quaternion_
        orientation_covariance: types.array[types.float64, 9]
        angular_velocity: Vector3_
        angular_velocity_covariance: types.array[types.float64, 9]
        linear_acceleration: Vector3_
        linear_acceleration_covariance: types.array[types.float64, 9]

    ChannelFactoryInitialize(0, a.interface)
    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 4)
    pub.bind(f"tcp://0.0.0.0:{a.porta}")
    pub_imu = ctx.socket(zmq.PUB)
    pub_imu.setsockopt(zmq.SNDHWM, 50)
    pub_imu.bind(f"tcp://0.0.0.0:{a.porta_imu}")
    trava = threading.Lock()
    estado = {"nuvens": 0, "imu": 0, "visto": False, "visto_imu": False, "escala_acc": None}
    TIPOS = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 8: "<f8"}

    def nuvem(m):
        campos = {f.name: (f.offset, TIPOS.get(f.datatype, "u1")) for f in m.fields}
        if not estado["visto"]:
            estado["visto"] = True
            print(f"   nuvem da Unitree: {m.width}x{m.height} pts, passo {m.point_step}, campos "
                  f"{ {k: v for k, v in campos.items()} }, frame '{m.header.frame_id}'", flush=True)
        if not all(k in campos for k in "xyz"):
            return
        b = np.frombuffer(bytes(m.data), np.uint8)
        n = len(b) // m.point_step
        if not n:
            return
        b = b[: n * m.point_step].reshape(n, m.point_step)
        col = lambda k: b[:, campos[k][0]:campos[k][0] + np.dtype(campos[k][1]).itemsize].copy().view(campos[k][1])[:, 0]  # noqa: E731
        P = np.zeros((n, 4), np.float32)
        P[:, 0], P[:, 1], P[:, 2] = col("x"), col("y"), col("z")
        if "intensity" in campos:
            P[:, 3] = col("intensity")
        ok = np.isfinite(P[:, :3]).all(1) & (np.abs(P[:, :3]).sum(1) > 1e-3)
        P = P[ok]
        t1 = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        t0 = t1 - 0.1
        if "timestamp" in campos:
            ts = col("timestamp")[ok].astype(np.float64)
            if len(ts):
                ts = ts * 1e-9 if ts.max() > 1e12 else ts                # ns ou s
                if abs(ts.max() - t1) < 5:
                    t0, t1 = float(ts.min()), float(ts.max())
        cab = {"t0": t0, "t": t1, "n": int(len(P))}
        with trava:
            pub.send_multipart([json.dumps(cab).encode(), P.tobytes()])
        estado["nuvens"] += 1

    def imu(m):
        acc = np.array([m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z], float)
        if estado["escala_acc"] is None:
            g = float(np.linalg.norm(acc))
            estado["escala_acc"] = 1.0 / 9.81 if g > 3 else 1.0          # m/s² -> g (o nosso formato é em g)
            print(f"   IMU da Unitree: |acc| = {g:.2f} ({'m/s², convertendo para g' if g > 3 else 'em g'}), "
                  f"frame '{m.header.frame_id}'", flush=True)
        acc = acc * estado["escala_acc"]
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        pub_imu.send_string(json.dumps({"t": t, "n": 1, "acc": [round(float(v), 5) for v in acc],
                                        "gyro": [round(float(v), 5) for v in (m.angular_velocity.x, m.angular_velocity.y,
                                                                              m.angular_velocity.z)]}))
        estado["imu"] += 1

    s1 = ChannelSubscriber("rt/utlidar/cloud_livox_mid360", PointCloud2_)
    s1.Init(nuvem, 4)
    s2 = ChannelSubscriber("rt/utlidar/imu_livox_mid360", Imu_)
    s2.Init(imu, 50)
    print(f"📡 lidar da Unitree -> tcp://0.0.0.0:{a.porta} (nuvem), :{a.porta_imu} (IMU)", flush=True)
    t0 = time.time()
    while True:
        time.sleep(10)
        dt = time.time() - t0
        print(f"   {estado['nuvens'] / dt:.1f} nuvens/s · {estado['imu'] / dt:.0f} IMU/s", flush=True)
        estado["nuvens"] = estado["imu"] = 0
        t0 = time.time()


if __name__ == "__main__":
    main()
