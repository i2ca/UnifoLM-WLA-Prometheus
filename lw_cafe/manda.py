"""Fala com a ponte_isaac: python3 manda.py [--host IP] sorteia caneca|chaleira|pote · marca · nota "pegar a caneca" · poses · panico · rearma"""
import json, sys, zmq
v = sys.argv[1:]; h = "127.0.0.1"
if v[:1] == ["--host"]: h = v[1]; v = v[2:]
c = zmq.Context()
if v[0] in ("panico", "rearma"):
    s = c.socket(zmq.PUSH); s.connect(f"tcp://{h}:6006"); s.send_json({"panico": True} if v[0] == "panico" else {"rearmar": True}); s.close(); c.term()
else:
    s = c.socket(zmq.REQ); s.setsockopt(zmq.RCVTIMEO, 25000); s.connect(f"tcp://{h}:6010"); s.send_json({"cmd": v[0], **({"corrente": v[1]} if v[0] == "sorteia" else {"tarefa": v[1]} if v[0] == "nota" else {})}); print(json.dumps(s.recv_json(), ensure_ascii=False))
