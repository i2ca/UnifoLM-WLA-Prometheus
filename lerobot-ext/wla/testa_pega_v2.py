#!/usr/bin/env python
"""TESTE DA PEGA (25/11/2026): varre onde a palma encosta, a altura da pega e quanto os dedos/polegar fecham, com a
caneca em posições FIXAS, rodando só aproxima -> fecha -> levanta -> segura (sem vídeo). Acerto = a caneca sobe
>= 9 cm e fica em pé (< 20°) em TODAS as posições.

    MUJOCO_GL=egl ~/groot_robocasa_env/bin/python testa_pega_v2.py --processos 6 > ~/testa_pega.log
"""
import argparse
import itertools
import json
import os
from multiprocessing import Pool

import numpy as np

POSICOES = [([0.34, -0.14], [0.46, 0.08]), ([0.40, -0.10], [0.47, 0.06]), ([0.33, -0.20], [0.45, 0.05])]


def um(params):
    import io, contextlib
    import demo_caneca_v2 as D
    dy, dz, alt, (f0, f1), (t1, t2) = params
    D.CANECA_NO_EEF = np.array([0.0, dy, dz])
    D.ALTURA_PEGA = alt
    D.FECHADA = {"thumb_0": 0.0, "thumb_1": t1, "thumb_2": t2, "index_0": f0, "index_1": f1, "middle_0": f0, "middle_1": f1}

    class A:
        vel = 1.2; espera = 1.5; kp_demo = 150.0; visivel_min = 0.8; fps = 15.0; cabeca_pitch_graus = 10.0; contatos = 0
        kp_braco = 40.0; kp_punho = 20.0; vel_mao = 5.0; comp_gravidade = 1.0; punho_dir_girado = 0
    res = []
    for pos in POSICOES:
        with contextlib.redirect_stdout(io.StringIO()):
            log, _, incl = D.roda_episodio(A, 0, np.random.default_rng(0), None, posicoes=pos, ate="segura")
        sobe = max(z for n, e, z in log if n in ("levanta", "segura"))
        fim = log[-1][2]
        res.append((round(fim, 1), round(incl)))
    ok = all(z >= 9 and i < 20 for z, i in res)
    return {"dy": dy, "dz": dz, "alt": alt, "dedos": [f0, f1], "polegar": [t1, t2], "res": res, "ok": ok,
            "min_sobe": min(z for z, _ in res)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processos", type=int, default=6)
    ap.add_argument("--saida", default=os.path.expanduser("~/testa_pega.json"))
    a = ap.parse_args()
    grade = list(itertools.product([-0.09, -0.105, -0.12, -0.135], [0.05, 0.058, 0.066], [0.0, 0.015],
                                   [(0.9, 0.9), (1.3, 1.2), (1.57, 1.6)], [(-0.4, -0.5), (-0.8, -0.5), (-0.8, -1.2)]))
    print(f"{len(grade)} combinações x {len(POSICOES)} posições", flush=True)
    out = []
    with Pool(a.processos) as pool:
        for i, r in enumerate(pool.imap_unordered(um, grade)):
            out.append(r)
            print(f"[{i + 1}/{len(grade)}] {'OK ' if r['ok'] else '   '} {r}", flush=True)
            json.dump(out, open(a.saida, "w"), indent=1)
    boas = sorted(out, key=lambda r: (-r["ok"], -r["min_sobe"]))
    print("\nMELHORES:")
    for r in boas[:8]:
        print(r)


if __name__ == "__main__":
    main()
