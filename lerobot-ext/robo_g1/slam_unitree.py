#!/usr/bin/env python
"""SLAM DA UNITREE no G1 (09/11/2026): comandar o serviço "slam_operate" e repassar o mapa/pose por ZMQ.

O G1 já vem com SLAM próprio (feito para o MID-360 de cabeça para baixo), que mapeia, salva o mapa em PCD e depois
RELOCALIZA o robô nesse mapa — o "mapa + localização" sem deriva. Os tópicos DDS existem mas ficam parados até ligar.

    python slam_unitree.py mapear                 # 1801: começa a mapear (não mexe o robô)
    python slam_unitree.py salvar /home/unitree/sala.pcd    # 1802: termina e salva o mapa
    python slam_unitree.py localizar /home/unitree/sala.pcd [x y z qx qy qz qw]   # 1804: localiza no mapa salvo
    python slam_unitree.py desligar               # 1901
    python slam_unitree.py ponte [--porta 5572]   # DDS -> ZMQ para o Studio/PGX (deixe rodando)

NAVEGAÇÃO (10/11, liberada pela equipe): 1102 navegar até uma pose (<= 10 m; a Unitree planeja, desvia e anda com a
locomoção dela), 1201 pausar, 1202 retomar. MEXE O ROBÔ: só pelo Studio, com confirmação, e com o PARAR à mão
(o botão de pânico também manda pausar).
    python slam_unitree.py navegar - x y z qx qy qz qw
    python slam_unitree.py pausar | retomar

Ponte, tcp://*:5572 PUB, multipart [JSON {tipo, t, ...}, bytes]:
  tipo "odom"       pos[3], quat[4] (x,y,z,w) da odometria do SLAM (mapeando ou localizado), frame do mapa
  tipo "pontos"     float32 (N,3) da nuvem em tempo real (no mapa)
  tipo "mapa"       float32 (N,3) do mapa global (vem 1 vez quando a localização começa)
  tipo "info"       o texto do rt/slam_info / rt/slam_key_info
"""
import argparse
import json
import sys
import threading
import time

import numpy as np

ULTIMA = {}   # última resposta da Unitree (o Studio mostra o motivo da recusa)
API = {"mapear": 1801, "salvar": 1802, "localizar": 1804, "desligar": 1901, "navegar": 1102, "pausar": 1201, "retomar": 1202}
VERSAO = "1.0.0.1"


def inicia_dds(interface):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    if interface:
        ChannelFactoryInitialize(0, interface)
    else:
        ChannelFactoryInitialize(0)


def comando(nome, args):
    from unitree_sdk2py.rpc.client import Client

    class Slam(Client):
        def __init__(self):
            super().__init__("slam_operate", False)

        def Init(self):
            self._SetApiVerson(VERSAO)
            for i in API.values():
                self._RegistApi(i, 0)

    c = Slam()
    c.SetTimeout(10.0)
    c.Init()
    if nome == "mapear":
        par = {"data": {"slam_type": "indoor"}}
    elif nome == "salvar":
        par = {"data": {"address": args.caminho or "/home/unitree/sala.pcd"}}
    elif nome == "localizar":
        p = (args.pose or [0, 0, 0, 0, 0, 0, 1])
        par = {"data": dict(zip(["x", "y", "z", "q_x", "q_y", "q_z", "q_w"], map(float, p)),
                            address=args.caminho or "/home/unitree/sala.pcd")}
    elif nome == "navegar":
        if not args.pose or len(args.pose) != 7:
            raise ValueError("navegar precisa da pose alvo: x y z qx qy qz qw")
        # 12/11: a pose vai DENTRO de "targetPose" (antes ia solta em "data": o serviço não achava o alvo e recusava
        # com "The planning result of the graph is abnormal"). mode 1 é fixo. A Unitree anda em LINHA RETA até a pose.
        par = {"data": {"targetPose": dict(zip(["x", "y", "z", "q_x", "q_y", "q_z", "q_w"], map(float, args.pose))),
                        "mode": 1}}
    else:
        par = {"data": {}}
    cod, resp = c._Call(API[nome], json.dumps(par))
    print(f"{nome} ({API[nome]}): código {cod} · resposta {resp}", flush=True)
    ULTIMA["resp"] = resp
    try:   # o RPC pode dar 0 e a resposta dizer succeed false
        r = json.loads(resp) if isinstance(resp, str) else {}
        if cod == 0 and r.get("succeed") is False:
            cod = int(r.get("errorCode") or 1)
    except ValueError:
        pass
    return cod


def nuvem(msg):
    """PointCloud2 -> float32 (N,3) (campos x, y, z float32)."""
    off = {f.name: f.offset for f in msg.fields}
    if not all(k in off for k in "xyz") or msg.point_step == 0:
        return np.zeros((0, 3), np.float32)
    b = np.frombuffer(bytes(msg.data), np.uint8)
    n = len(b) // msg.point_step
    b = b[: n * msg.point_step].reshape(n, msg.point_step)
    P = np.stack([b[:, off[k]:off[k] + 4].copy().view(np.float32)[:, 0] for k in "xyz"], 1)
    return P[np.isfinite(P).all(1)]


def ponte(args):
    import zmq
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.nav_msgs.msg.dds_ import Odometry_
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
    pub = zmq.Context().socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 20)
    pub.bind(f"tcp://*:{args.porta}")
    trava = threading.Lock()
    cont = {"odom": 0, "pontos": 0, "mapa": 0, "info": 0}

    def manda(cab, b=b""):
        with trava:
            pub.send_multipart([json.dumps(cab).encode(), b])
        cont[cab["tipo"]] += 1

    def odom(fonte):
        def cb(m):
            p, q = m.pose.pose.position, m.pose.pose.orientation
            manda({"tipo": "odom", "fonte": fonte, "t": time.time(), "pos": [p.x, p.y, p.z], "quat": [q.x, q.y, q.z, q.w]})
        return cb

    ultimo_mapa = [None]   # 09/11: o mapa global vem UMA vez (no começo da localização): guarda e reenvia a cada 10 s

    def pontos(tipo, fonte, passo):
        def cb(m):
            P = nuvem(m)[::passo]
            cab, b = {"tipo": tipo, "fonte": fonte, "t": time.time(), "n": int(len(P))}, P.astype(np.float32).tobytes()
            if tipo == "mapa":
                ultimo_mapa[0] = (cab, b)
            manda(cab, b)
        return cb

    def info(fonte):
        def cb(m):
            if fonte == "key" or '"type":"robot_data"' not in m.data:    # robot_data é só telemetria, 2 Hz
                manda({"tipo": "info", "fonte": fonte, "t": time.time(), "texto": m.data[:2000]})
        return cb

    subs = []
    for top, tipo, cb in (("rt/unitree/slam_mapping/odom", Odometry_, odom("mapeando")),
                          ("rt/unitree/slam_relocation/odom", Odometry_, odom("localizado")),
                          ("rt/unitree/slam_mapping/points", PointCloud2_, pontos("pontos", "mapeando", args.passo)),
                          ("rt/unitree/slam_relocation/points", PointCloud2_, pontos("pontos", "localizado", args.passo)),
                          ("rt/unitree/slam_relocation/global_map", PointCloud2_, pontos("mapa", "global", 1)),
                          ("rt/slam_info", String_, info("info")), ("rt/slam_key_info", String_, info("key"))):
        s = ChannelSubscriber(top, tipo)
        s.Init(cb, 10)
        subs.append(s)
    print(f"🗺  ponte do SLAM da Unitree em tcp://*:{args.porta} (odom, pontos, mapa, info)", flush=True)

    def comandos():   # 09/11: o Studio manda {"acao": mapear|salvar|localizar|desligar, "caminho", "pose"} em :porta+1
        rep = zmq.Context.instance().socket(zmq.REP)
        rep.bind(f"tcp://*:{args.porta + 1}")
        while True:
            d = json.loads(rep.recv())
            try:
                if d.get("acao") not in API:
                    raise ValueError(f"ação {d.get('acao')!r}")
                a = argparse.Namespace(caminho=d.get("caminho"), pose=d.get("pose"))
                cod = comando(d["acao"], a)
                rep.send_string(json.dumps({"ok": cod == 0, "erro": None if cod == 0 else f"código {cod}: {ULTIMA.get('resp')}"}))
            except Exception as e:  # noqa: BLE001
                rep.send_string(json.dumps({"ok": False, "erro": str(e)}))
    threading.Thread(target=comandos, daemon=True).start()
    while True:
        time.sleep(10)
        if ultimo_mapa[0] is not None:
            cab, b = ultimo_mapa[0]
            manda(dict(cab, t=time.time(), repetido=True), b)
        print(f"   {cont}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("acao", choices=list(API) + ["ponte"])
    ap.add_argument("caminho", nargs="?", default=None, help="arquivo .pcd do mapa (salvar/localizar)")
    ap.add_argument("pose", nargs="*", help="pose inicial para localizar: x y z qx qy qz qw")
    ap.add_argument("--interface", default="eth0")
    ap.add_argument("--porta", type=int, default=5572)
    ap.add_argument("--passo", type=int, default=2, help="ponte: 1 a cada N pontos da nuvem em tempo real")
    a = ap.parse_args()
    inicia_dds(a.interface)
    if a.acao == "ponte":
        ponte(a)
    else:
        sys.exit(0 if comando(a.acao, a) == 0 else 1)


if __name__ == "__main__":
    main()
