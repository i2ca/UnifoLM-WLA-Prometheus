#!/usr/bin/env python
"""
EPISÓDIOS SIMULADOS -> DOIS DATASETS LeRobot v3 no formato do treino (26/11/2026)
================================================================================
Lê os ep_*.pkl do gera_dataset_v2.py e escreve, com as MESMAS colunas do Prometheus_G1_Dex3_Cafe2 (as do
converte_dataset_dex3_wla.py, convenção "--acao medida"):
  G1_Dex3_Sim_Pegar_Caneca   do começo até o fim do "segura" (caneca levantada)  "Pick up the white mug."
  G1_Dex3_Sim_Caneca_Coador  dali até o fim (leva, pousa embaixo do funil, solta, volta)
                                                                 "Place the white mug under the coffee dripper."
Colunas: pose da mão (FK das juntas MEDIDAS, ação = estado), fig6d (ação = COMANDO, estado = medido), cintura e
pernas medidas, base (0,0,0,0,74), pressão ZERO (sem tato no simulador). Vídeos: cabeça e profundidade da D435;
punhos PRETOS (o simulador não tem câmera de punho: o modelo já treina com punhos pretos em 10-15% das amostras).

    ~/miniforge3/envs/wla/bin/python grava_lerobot_v2.py ~/sim_dataset_v2/episodios ~/sim_dataset_v2/lerobot
"""
import argparse
import pickle
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI / "treino"))
from converte_dataset_dex3_wla import fig6d, pose6  # noqa: E402
from fk_g1 import FK  # noqa: E402

TAREFAS = {"G1_Dex3_Sim_Pegar_Caneca": "Pick up the white mug.",
           "G1_Dex3_Sim_Caneca_Coador": "Place the white mug under the coffee dripper."}
ALTURA_BASE = 0.74
VID = {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}
F6 = ["polegar1", "polegar2", "indicador0", "indicador1", "medio0", "medio1"]
POSE = ["x", "y", "z", "roll", "pitch", "yaw"]
PERNA = {l: [f"{l}_{n}" for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
         for l in ("left", "right")}


def features():
    f = {f"observation.images.{k}": dict(VID) for k in ("head_stereo_left", "head_depth", "wrist_left", "wrist_right")}
    for pref in ("action", "observation.state"):
        for l in ("left", "right"):
            f[f"{pref}.{l}_ee_pose_gripper_base"] = {"dtype": "float32", "shape": (6,), "names": POSE}
            f[f"{pref}.{l}_fig6d"] = {"dtype": "float32", "shape": (6,), "names": F6}
            f[f"{pref}.{l}_leg"] = {"dtype": "float32", "shape": (6,), "names": PERNA[l]}
    f["action.waist_action_joint"] = {"dtype": "float32", "shape": (3,), "names": ["yaw", "roll", "pitch"]}
    f["observation.state.waist_state_joint"] = {"dtype": "float32", "shape": (3,), "names": ["yaw", "roll", "pitch"]}
    f["action.base_command"] = {"dtype": "float32", "shape": (4,), "names": ["vx", "vy", "angle_z", "height"]}
    for l in ("left", "right"):
        f[f"observation.state.{l}_pressure"] = {"dtype": "float32", "shape": (9,), "names": [f"almofada{i + 1}" for i in range(9)]}
    return f


def quadros_lerobot(qs, fk, tarefa):
    """Lista de quadros (dicts do gera_dataset_v2) -> dicts do add_frame."""
    q29 = np.stack([q["q29"] for q in qs]).astype(np.float64)
    med = {l: np.stack([q["mao_med"][l] for q in qs]) for l in ("left", "right")}
    cmd = {l: np.stack([q["mao_cmd"][l] for q in qs]) for l in ("left", "right")}
    f6s = {l: fig6d(med[l], l) for l in ("left", "right")}
    f6a = {l: fig6d(cmd[l], l) for l in ("left", "right")}
    preto = np.zeros((480, 640, 3), np.uint8)
    zero9 = np.zeros(9, np.float32)
    base = np.array([0, 0, 0, ALTURA_BASE], np.float32)
    for t, q in enumerate(qs):
        fr = {"task": tarefa,
              "observation.images.head_stereo_left": cv2.cvtColor(cv2.imdecode(np.frombuffer(q["cabeca"], np.uint8), 1), cv2.COLOR_BGR2RGB),
              "observation.images.head_depth": cv2.cvtColor(cv2.imdecode(np.frombuffer(q["prof"], np.uint8), 1), cv2.COLOR_BGR2RGB),
              "observation.images.wrist_left": preto, "observation.images.wrist_right": preto,
              "action.waist_action_joint": q29[t, 12:15].astype(np.float32),
              "observation.state.waist_state_joint": q29[t, 12:15].astype(np.float32),
              "action.base_command": base}
        for l in ("left", "right"):
            p = pose6(fk, q29[t], l)
            fr[f"action.{l}_ee_pose_gripper_base"] = p
            fr[f"observation.state.{l}_ee_pose_gripper_base"] = p
            fr[f"action.{l}_fig6d"] = f6a[l][t]
            fr[f"observation.state.{l}_fig6d"] = f6s[l][t]
            perna = q29[t, 0:6] if l == "left" else q29[t, 6:12]
            fr[f"action.{l}_leg"] = fr[f"observation.state.{l}_leg"] = perna.astype(np.float32)
            fr[f"observation.state.{l}_pressure"] = zero9
        yield fr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodios")
    ap.add_argument("destino")
    ap.add_argument("--max", type=int, default=0, help="0 = todos")
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    eps = sorted(Path(a.episodios).rglob("ep_*.pkl"))   # w0..w3/ (geradores em paralelo)
    if a.max:
        eps = eps[:a.max]
    dst = Path(a.destino)
    fk = FK()
    ds = {}
    for nome in TAREFAS:
        if (dst / nome).exists():
            shutil.rmtree(dst / nome)
        ds[nome] = LeRobotDataset.create(repo_id=f"prometheus/{nome}", fps=30, features=features(),
                                         robot_type="unitree_g1_dex3", root=dst / nome, use_videos=True, vcodec="h264")
    for i, arq in enumerate(eps):
        reg = pickle.load(open(arq, "rb"))
        qs, k = reg["quadros"], reg["fim_pegar"]
        for nome, parte in (("G1_Dex3_Sim_Pegar_Caneca", qs[:k]), ("G1_Dex3_Sim_Caneca_Coador", qs[k:])):
            for fr in quadros_lerobot(parte, fk, TAREFAS[nome]):
                ds[nome].add_frame(fr)
            ds[nome].save_episode()
        print(f"[{i + 1}/{len(eps)}] {arq.name}: pegar {k} quadros, colocar {len(qs) - k}", flush=True)
    for d in ds.values():
        d.finalize()
    print("FIM:", {n: str(dst / n) for n in TAREFAS})


if __name__ == "__main__":
    main()
