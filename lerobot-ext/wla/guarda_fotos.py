#!/usr/bin/env python
"""FOTOS TEMPORÁRIAS das câmeras do robô (11/11): 1 foto por segundo de cada câmera, com as CORES DE VERDADE, numa pasta
temporária; apaga sozinho o que tem mais de --guarda-min. Serve para testar o ER-1 depois com o que ele estava vendo
numa hora (er1_pergunta: &img=<arquivo>), sem depender de alguém repetir a cena.
    python guarda_fotos.py            # /tmp/prometheus_fotos/<camera>/HHMMSS.jpg (últimos 20 min)"""
import argparse, base64, json, time
from pathlib import Path
import cv2
import numpy as np
import zmq

ap = argparse.ArgumentParser()
ap.add_argument("--robo", default="192.168.123.164")
ap.add_argument("--pasta", default="/tmp/prometheus_fotos")
ap.add_argument("--cameras", nargs="+", default=["head_stereo_left", "head_panoramica"])
ap.add_argument("--cada-s", type=float, default=1.0)
ap.add_argument("--guarda-min", type=float, default=20.0)
a = ap.parse_args()
s = zmq.Context.instance().socket(zmq.SUB)
s.setsockopt_string(zmq.SUBSCRIBE, "")
s.setsockopt(zmq.RCVHWM, 2)
s.setsockopt(zmq.RCVTIMEO, 2000)
s.connect(f"tcp://{a.robo}:5555")
print(f"📸 guardando {a.cameras} a cada {a.cada_s} s em {a.pasta} (últimos {a.guarda_min:.0f} min)", flush=True)
ult, limpa = 0.0, 0.0
while True:
    try:
        d = json.loads(s.recv_multipart()[0])
    except Exception:  # noqa: BLE001
        continue
    agora = time.time()
    if agora - ult < a.cada_s:
        continue
    ult = agora
    for c in a.cameras:
        b64 = (d.get("images") or {}).get(c)
        if not b64:
            continue
        im = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        p = Path(a.pasta) / c
        p.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p / (time.strftime("%H%M%S") + ".jpg")), im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])  # o servidor manda RGB
    if agora - limpa > 30:
        limpa = agora
        for f in Path(a.pasta).glob("*/*.jpg"):
            if agora - f.stat().st_mtime > a.guarda_min * 60:
                f.unlink(missing_ok=True)
