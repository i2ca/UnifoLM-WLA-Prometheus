"""Resumo do replay_ordens_er1.py (16/11/2026): por execução, o que o ER-1 pediu e como o WLA respondeu a cada instrução.
    python resume_replay_er1.py /data/mrwlker/replay_robo/replay_ordens_er1.jsonl
"""
import json
import sys
from collections import Counter

import numpy as np

L = [json.loads(l) for l in open(sys.argv[1])]
CONDS = ("gravado", "frase", "ordem_er1", "fechar")
for run in sorted({l["run"] for l in L}):
    R = [l for l in L if l["run"] == run]
    print(f"\n=== {run}: {len(R)} consultas ===")
    tipos = Counter(l["er1"]["ordem"].split(" toward")[0].split(" to grasp")[0] for l in R)
    print("ordens do ER-1:", dict(tipos.most_common(8)))
    print("alvos do ER-1:", dict(Counter(l["er1"]["alvo"] for l in R).most_common(6)))
    print(f"ER-1 ms: mediana {np.median([l['er1']['ms'] for l in R]):.0f}")
    print(f"{'cond':10s} {'|Δmão| cm':>9s} {'Δx':>6s} {'Δy':>6s} {'Δz':>6s} {'yaw fim':>8s} {'dedos fecham (>0.5 no fim)':>28s}")
    for c in CONDS:
        d = np.array([l[c]["delta_cm"] for l in R])
        yaw = np.array([l[c]["yaw_fim"] for l in R], float)
        ded = np.array([(l[c]["dedos_agora_fim"] or [0, 0])[1] for l in R])
        print(f"{c:10s} {np.linalg.norm(d, axis=1).mean():9.1f} {d[:, 0].mean():6.1f} {d[:, 1].mean():6.1f} "
              f"{d[:, 2].mean():6.1f} {np.nanmean(yaw):8.2f} {100 * (ded > 0.5).mean():25.0f}%")
    # replay reproduz o robô? fim da mão (frase do replay x ação gravada)
    e = np.array([np.linalg.norm(np.subtract(l["frase"]["fim_cm"], l["gravado"]["fim_cm"])) for l in R])
    print(f"replay(frase) x gravado: fim da mão difere {np.median(e):.1f} cm (mediana)")
    sim = [l for l in R if l["er1"]["fechar"].lower().startswith("yes")]
    if sim:
        print(f"ER-1 disse 'fechar' em {len(sim)}: WLA fecha com a ordem em "
              f"{100 * np.mean([l['ordem_er1']['dedos_agora_fim'][1] > 0.5 for l in sim]):.0f}%, com a frase em "
              f"{100 * np.mean([l['frase']['dedos_agora_fim'][1] > 0.5 for l in sim]):.0f}%")
