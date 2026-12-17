#!/usr/bin/env python
"""PROFUNDIDADE DAS GRAVAÇÕES DO ÓCULOS (13/11/2026): video_30fps.mp4 (processa_gravacao_ar.py) -> head_depth_30fps.mp4
com a MESMA codificação da cabeça do robô (cameras_wla_server.colore_prof: TURBO de 1/Z em 0,3-1,2 m, sem medida = preto),
para o WLA receber a profundidade da demonstração humana no mesmo formato da do robô.

Modelo: Depth Anything V2 Metric Indoor (Small) -> metros direto (o Quest não dá a profundidade da câmera ao navegador).
Rodar numa GPU (Athena GPU 2):
    CUDA_VISIBLE_DEVICES=2 python profundidade_gravacao.py <pasta da sessão> [<outra> ...]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

MODELO = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


def colore_prof(Z, faixa=(0.3, 1.2)):   # cópia de robo_g1/cameras_wla_server.colore_prof
    perto, longe = faixa
    ok = np.isfinite(Z) & (Z > 0)
    v = (1.0 / np.where(ok, Z, np.inf) - 1.0 / longe) / (1.0 / perto - 1.0 / longe)
    u8 = (np.clip(v, 0, 1) * 255).astype(np.uint8)
    rgb = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)[:, :, ::-1]
    rgb[~ok] = 0
    return np.ascontiguousarray(rgb)


def main():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(MODELO)
    m = AutoModelForDepthEstimation.from_pretrained(MODELO).cuda().eval().half()
    for pasta in map(Path, sys.argv[1:]):
        cap = cv2.VideoCapture(str(pasta / "video_30fps.mp4"))
        n, w, h = int(cap.get(7)), int(cap.get(3)), int(cap.get(4))
        out = cv2.VideoWriter(str(pasta / "head_depth_30fps.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        lote, medianas = [], []

        def roda(lote):
            ins = proc(images=[cv2.cvtColor(q, cv2.COLOR_BGR2RGB) for q in lote], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                d = m(pixel_values=ins["pixel_values"].half()).predicted_depth.float()
            d = torch.nn.functional.interpolate(d[:, None], size=(h, w), mode="bilinear")[:, 0].cpu().numpy()
            for Z in d:
                medianas.append(float(np.median(Z)))
                out.write(colore_prof(Z)[:, :, ::-1])
        while True:
            ok, q = cap.read()
            if not ok:
                break
            lote.append(q)
            if len(lote) == 16:
                roda(lote)
                lote = []
        if lote:
            roda(lote)
        out.release()
        print(f"🌊 {pasta.name}: {n} quadros -> head_depth_30fps.mp4 | distância mediana {np.median(medianas):.2f} m", flush=True)


if __name__ == "__main__":
    main()
