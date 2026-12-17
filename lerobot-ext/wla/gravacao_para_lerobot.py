#!/usr/bin/env python
"""GRAVAÇÕES DO ÓCULOS -> DATASET LeRobot NO FORMATO DAS GRAVAÇÕES DO ROBÔ (13/11/2026), para treinar o WLA com a
DEMONSTRAÇÃO HUMANA (o mesmo converte_dataset_dex3_wla.py e o mesmo treino dos cafe2).

Por sessão (já processada: robo.npz + video_30fps.mp4 [+ head_depth_30fps.mp4, rotulos_er1.jsonl]):
  - só os quadros com as mãos rastreadas; trechos contínuos de >= 2 s, cortados nos troca-passo e em <= 15 s;
  - a TAREFA de cada episódio = o passo do café que o ER-1 rotulou (suavizado ~5 s; frase EN dos cafe2), ou
    "Make coffee at the coffee table." sem passo;
  - action/state (33/43, os nomes dos cafe2): braços (IK), cintura (giro do corpo), Dex3 (5->3 dedos), base parada,
    pernas/cintura roll-pitch na mediana do robô em pé; state = action do mesmo quadro (a ação do WLA é relativa);
  - imagens: head_stereo_left = vídeo do óculos, head_depth = profundidade (mesma cor do robô); punhos e panorâmica
    PRETOS (não existem na demonstração humana); pressão = zeros.

    ~/miniconda3/envs/prometheus-vla/bin/python gravacao_para_lerobot.py <saída> <sessão> [<sessão> ...]
"""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI / "er1" / "v3"))
from comum_v3 import PASSOS  # noqa: E402

BASE = [0.0, 0.0, 0.0, 0.74]
PERNAS_CINTURA = [-0.318, -0.002, 0.0, 0.489, -0.217, 0.014, -0.307, 0.008, -0.004, 0.476, -0.192, -0.02, -0.015, -0.006]
SEM_PASSO = "Make coffee at the coffee table."


def features(ref):
    info = json.loads((ref / "meta" / "info.json").read_text())
    fs = {k: v for k, v in info["features"].items() if k not in ("timestamp", "frame_index", "episode_index", "index", "task_index")}
    for v in fs.values():
        v.pop("info", None)
    return fs


def trechos(valido, passos, minimo=60, maximo=450):
    out, i, n = [], 0, len(valido)
    while i < n:
        if not valido[i]:
            i += 1
            continue
        j = i
        while j < n and valido[j] and passos[j] == passos[i]:
            j += 1
        for a in range(i, j, maximo):
            b = min(j, a + maximo)
            if b - a >= minimo:
                out.append((a, b, passos[i]))
        i = j
    return out


def main():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    saida, sessoes = Path(sys.argv[1]).expanduser(), [Path(s).expanduser() for s in sys.argv[2:]]
    ref = AQUI.parent / "meu_dataset" / "cafe2_03_caneca_no_x"
    if saida.exists():
        shutil.rmtree(saida)
    ds = LeRobotDataset.create(repo_id=f"local/{saida.name}", fps=30, features=features(ref), root=saida,
                               robot_type="unitree_g1", use_videos=True)
    preto, preto_pan = np.zeros((480, 640, 3), np.uint8), np.zeros((360, 640, 3), np.uint8)
    zeros108 = np.zeros(108, np.float32)
    resumo = []
    for s in sessoes:
        with np.load(s / "robo.npz") as z:
            d = {k: z[k] for k in z.files}
        n = len(d["t"])
        passos = np.zeros(n, int)
        rot_arq = s / "rotulos_er1.jsonl"
        if rot_arq.exists():
            rot = [json.loads(l) for l in open(rot_arq)]
            ps = [r["passo"] for r in rot]
            suave = [Counter(ps[max(0, k - 2):k + 3]).most_common(1)[0][0] for k in range(len(ps))]
            for k, r in enumerate(rot):
                passos[max(0, r["quadro"] - 15):min(n, r["quadro"] + 15)] = suave[k]
        cap = cv2.VideoCapture(str(s / "video_30fps.mp4"))
        prof = cv2.VideoCapture(str(s / "head_depth_30fps.mp4")) if (s / "head_depth_30fps.mp4").exists() else None
        quadros, profs = [], []
        for _ in range(n):
            ok, q = cap.read()
            quadros.append(cv2.cvtColor(cv2.resize(q, (640, 480)), cv2.COLOR_BGR2RGB) if ok else preto)
            if prof is not None:
                okp, qp = prof.read()
                profs.append(cv2.cvtColor(cv2.resize(qp, (640, 480)), cv2.COLOR_BGR2RGB) if okp else preto)
        cint = d.get("cintura_yaw", np.zeros(n))
        for a, b, p in trechos(d["valido"].astype(bool), passos):
            tarefa = PASSOS[p][1] if p in PASSOS else SEM_PASSO
            for k in range(a, b):
                v = np.concatenate([d["q_bracos"][k], [cint[k]], d["q_mao_esq"][k], d["q_mao_dir"][k]]).astype(np.float32)
                ds.add_frame({
                    "action": np.concatenate([v, BASE]).astype(np.float32),
                    "observation.state": np.concatenate([v, PERNAS_CINTURA]).astype(np.float32),
                    "observation.images.head_stereo_left": quadros[k],
                    "observation.images.head_depth": profs[k] if profs else preto,
                    "observation.images.wrist_left": preto, "observation.images.wrist_right": preto,
                    "observation.images.head_panoramica": preto_pan,
                    "observation.left_hand_pressure": zeros108, "observation.right_hand_pressure": zeros108,
                    "task": tarefa})
            ds.save_episode()
            resumo.append((s.name, round((b - a) / 30, 1), tarefa))
            print(f"   episódio {len(resumo) - 1}: {s.name} {a / 30:.1f}-{b / 30:.1f} s ({(b - a) / 30:.1f} s) · {tarefa}", flush=True)
    ds.finalize()
    (saida / "meta" / "origem_humana.json").write_text(json.dumps(
        {"sessoes": [x.name for x in sessoes], "episodios": resumo}, ensure_ascii=False, indent=1))
    print(f"✅ {saida}: {len(resumo)} episódios", flush=True)


if __name__ == "__main__":
    main()
