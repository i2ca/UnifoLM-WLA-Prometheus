#!/usr/bin/env python
"""
GERA EPISÓDIOS para os datasets simulados (26/11/2026): pegar a caneca + colocar no coador
==========================================================================================
Roda o demo_caneca_v2 (pega lateral, mão em pé) com DOMÍNIO ALEATÓRIO por episódio — altura do tampo (0,765-0,805 m),
textura/cor da mesa (lisa, madeira, xadrez discreto, salpicada) e luz — e guarda SÓ os episódios válidos (caneca em
pé a < 4 cm do coador e na câmera da cabeça >= 80% do tempo), a 30 quadros/s:
  cabeça (640x480, enquadramento "largo" da D435) e profundidade (TURBO 1/Z 0,3-1,2 m) em JPEG;
  juntas medidas (29), mãos Dex3 medidas e COMANDADAS (7+7), a fase de cada quadro e onde termina o "pegar".
O grava_lerobot_v2.py (env wla, LeRobot 0.5) transforma isso nos dois datasets do treino.

    MUJOCO_GL=egl ~/groot_robocasa_env/bin/python gera_dataset_v2.py --validos 200 --saida ~/sim_dataset_v2/episodios
"""
import argparse
import contextlib
import io
import json
import os
import pickle
import time
from pathlib import Path

import cv2
import numpy as np

import demo_caneca_v2 as D
import sim_cafe_v2 as S

FASES_PEGAR = ("aproxima", "desce", "encaixa", "fecha", "levanta", "segura")


class Gravador:
    def __init__(self):
        self.q = []

    def __call__(self, fase, d, robo, imgs):
        q29 = np.concatenate([S.Q_PERNAS, d.qpos[robo.qadr]]).astype(np.float32)
        with robo.lock:
            cmd = {l: np.asarray(robo.mao_alvo_cmd[l], np.float32).copy() for l in ("left", "right")}
        med = {l: d.qpos[robo.mao_q[l]].astype(np.float32).copy() for l in ("left", "right")}
        self.q.append({
            "fase": fase, "q29": q29, "mao_med": med, "mao_cmd": cmd,
            "cabeca": cv2.imencode(".jpg", imgs["head_stereo_left"], [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes(),
            "prof": cv2.imencode(".jpg", imgs["head_depth"], [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes(),
        })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validos", type=int, default=200)
    ap.add_argument("--max-tentativas", type=int, default=0, help="0 = 2,5x os válidos")
    ap.add_argument("--semente", type=int, default=1000)
    ap.add_argument("--saida", default=os.path.expanduser("~/sim_dataset_v2/episodios"))
    a = ap.parse_args()
    out = Path(a.saida)
    out.mkdir(parents=True, exist_ok=True)
    feitos = len(list(out.glob("ep_*.pkl")))

    class A:
        vel = 1.2; espera = 1.5; kp_demo = 150.0; fps = 30.0; cabeca_pitch_graus = 10.0; contatos = 0
        visivel_min = 0.8; kp_braco = 40.0; kp_punho = 20.0; vel_mao = 5.0; comp_gravidade = 1.0
        punho_dir_girado = 0; gravador = None

    rng = np.random.default_rng(a.semente + feitos * 7919)     # retomável: semente diferente a cada retomada
    tent, t0 = 0, time.time()
    max_t = a.max_tentativas or int(2.5 * a.validos)
    while feitos < a.validos and tent < max_t:
        tent += 1
        apar = S.sorteia_aparencia(rng)
        A.gravador = g = Gravador()
        with contextlib.redirect_stdout(io.StringIO()):
            log, dist, incl = D.roda_episodio(A, 0, rng, None)
        sobe = max(z for n, e, z in log if n in ("levanta", "segura"))
        ok = sobe > 5 and dist < 0.04 and incl < 15 and A.ultima_visibilidade >= A.visivel_min
        fim_pegar = max(i for i, q in enumerate(g.q) if q["fase"] in FASES_PEGAR) + 1
        print(f"[{tent}] {'OK ' if ok else '-- '} válidos {feitos + ok}/{a.validos} | tampo {apar['tampo']:.3f} "
              f"mesa {apar['mesa']['tipo']} | dist {dist * 100:.1f} cm incl {incl:.0f}° vis "
              f"{A.ultima_visibilidade * 100:.0f}% | {len(g.q)} quadros (pegar {fim_pegar}) | "
              f"{(time.time() - t0) / tent:.0f} s/tentativa", flush=True)
        if not ok:
            continue
        caneca, coador = A.ultimas_posicoes
        reg = {"quadros": g.q, "fim_pegar": fim_pegar, "fps": 30,
               "meta": {"caneca": caneca, "coador": coador, "aparencia": apar, "dist_cm": dist * 100,
                        "inclinacao": incl, "visivel": A.ultima_visibilidade, "semente": a.semente}}
        with open(out / f"ep_{feitos:05d}.pkl.tmp", "wb") as f:
            pickle.dump(reg, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(out / f"ep_{feitos:05d}.pkl.tmp", out / f"ep_{feitos:05d}.pkl")
        feitos += 1
    json.dump({"validos": feitos, "tentativas": tent, "s": time.time() - t0}, open(out / "resumo.json", "w"))
    print(f"FIM: {feitos} válidos em {tent} tentativas ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
