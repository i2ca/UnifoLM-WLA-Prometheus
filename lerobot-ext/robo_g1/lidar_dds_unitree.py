#!/usr/bin/env python
"""Republica o nosso lidar (lidar_servidor.py, ZMQ :5558/:5559) nos tópicos DDS da UNITREE (09/11/2026).

O SLAM da Unitree (slam_operate) lê rt/utlidar/cloud_livox_mid360 e rt/utlidar/imu_livox_mid360, que o driver dela
publicaria — mas o MID-360 está com o nosso lidar_servidor.py (Livox-SDK2), e ela respondia "Lack of lidar or imu data".
Aqui os mesmos dados vão para o DDS, no formato do livox_ros_driver2 (PointXYZRTLT: x, y, z, intensity float32, tag,
line uint8, timestamp float64 por ponto) e a IMU como sensor_msgs/Imu (aceleração em g, como o driver Livox), no
referencial CRU do lidar (o SLAM da Unitree já sabe que ele está de cabeça para baixo).

    python lidar_dds_unitree.py [--interface eth0]
"""
import argparse
import json
import time
from dataclasses import dataclass

import cyclonedds.idl as idl
import cyclonedds.idl.annotations as annotate
import cyclonedds.idl.types as types
import numpy as np
import zmq

CAMPOS = [("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("intensity", 12, 7), ("tag", 16, 2), ("line", 17, 2),
          ("timestamp", 18, 8)]           # datatype: 2 = uint8, 7 = float32, 8 = float64
PASSO = 26


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interface", default="eth0")
    ap.add_argument("--zmq", default="tcp://127.0.0.1")
    a = ap.parse_args()
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
    from unitree_sdk2py.idl.builtin_interfaces.msg.dds_ import Time_
    from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import Quaternion_, Vector3_
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_, PointField_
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
    pub_nuvem = ChannelPublisher("rt/utlidar/cloud_livox_mid360", PointCloud2_)
    pub_nuvem.Init()
    pub_imu = ChannelPublisher("rt/utlidar/imu_livox_mid360", Imu_)
    pub_imu.Init()
    campos = [PointField_(name=n, offset=o, datatype=d, count=1) for n, o, d in CAMPOS]

    def cab(t):
        s = int(t)
        return Header_(stamp=Time_(sec=s, nanosec=int((t - s) * 1e9)), frame_id="livox_frame")

    ctx = zmq.Context.instance()
    sn = ctx.socket(zmq.SUB)
    sn.setsockopt_string(zmq.SUBSCRIBE, "")
    sn.setsockopt(zmq.RCVHWM, 4)
    sn.connect(f"{a.zmq}:5558")
    si = ctx.socket(zmq.SUB)
    si.setsockopt_string(zmq.SUBSCRIBE, "")
    si.setsockopt(zmq.RCVHWM, 50)
    si.connect(f"{a.zmq}:5559")
    poller = zmq.Poller()
    poller.register(sn, zmq.POLLIN)
    poller.register(si, zmq.POLLIN)
    n_n = n_i = 0
    t_log = time.time()
    print("📡 lidar -> DDS da Unitree (rt/utlidar/cloud_livox_mid360, rt/utlidar/imu_livox_mid360)", flush=True)
    while True:
        for s, _ in poller.poll(500):
            if s is si:
                d = json.loads(si.recv())
                z9 = [0.0] * 9
                m = Imu_(header=cab(float(d["t"])), orientation=Quaternion_(x=0.0, y=0.0, z=0.0, w=1.0),
                         orientation_covariance=z9, angular_velocity=Vector3_(*map(float, d["gyro"])),
                         angular_velocity_covariance=z9, linear_acceleration=Vector3_(*map(float, d["acc"])),
                         linear_acceleration_covariance=z9)
                pub_imu.Write(m)
                n_i += 1
            else:
                c, b = sn.recv_multipart()
                h = json.loads(c)
                P = np.frombuffer(b, np.float32).reshape(-1, 4)
                n = len(P)
                if not n:
                    continue
                t0, t1 = float(h.get("t0", h["t"])), float(h["t"])
                reg = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"),
                                         ("tag", "u1"), ("line", "u1"), ("timestamp", "<f8")])
                reg["x"], reg["y"], reg["z"], reg["intensity"] = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
                reg["tag"], reg["line"] = 0x10, 0
                reg["timestamp"] = np.linspace(t0, t1, n) * 1e9       # ns, como o livox_ros_driver2
                pub_nuvem.Write(PointCloud2_(header=cab(t1), height=1, width=n, fields=campos, is_bigendian=False,
                                             point_step=PASSO, row_step=PASSO * n, data=reg.tobytes(), is_dense=True))
                n_n += 1
        if time.time() - t_log > 10:
            print(f"   {n_n / (time.time() - t_log):.1f} nuvens/s · {n_i / (time.time() - t_log):.0f} IMU/s", flush=True)
            n_n = n_i = 0
            t_log = time.time()


if __name__ == "__main__":
    main()
