"""17/11: RUÍDO e TAREFA de um checkpoint no replay das execuções do robô (saídas do replay_ordens_er1.py).
Para cada modelo: (1) ruído de amostragem = diferença do fim da mão entre duas sementes na MESMA consulta;
(2) tremido = salto do fim planejado entre consultas seguidas; (3) ordem do ER-1 v4 obedecida (fecha quando manda
fechar / não fecha quando não manda); (4) replay x ação gravada no robô.
    python compara_ruido.py rotulo:arqA.jsonl:arqB.jsonl ...
"""
import json
import sys
import numpy as np

for arg in sys.argv[1:]:
    rot, fa, fb = arg.split(":")
    A = {(l["run"], l["n"]): l for l in map(json.loads, open(fa))}
    B = {(l["run"], l["n"]): l for l in map(json.loads, open(fb))}
    ks = sorted(set(A) & set(B))
    print(f"\n== {rot} ({len(ks)} consultas)")
    for c in ("frase", "ordem_er1"):
        ruido = [np.linalg.norm(np.subtract(A[k][c]["fim_cm"], B[k][c]["fim_cm"])) for k in ks]
        trem = [np.linalg.norm(np.subtract(A[k][c]["fim_cm"], A[k2][c]["fim_cm"])) for k, k2 in zip(ks, ks[1:]) if k[0] == k2[0]]
        ded = [abs(A[k][c]["dedos_agora_fim"][1] - B[k][c]["dedos_agora_fim"][1]) for k in ks]
        print(f"  {c:9s} ruído entre sementes {np.median(ruido):4.1f} cm (p90 {np.percentile(ruido, 90):4.1f}) | dedos mudam {100*np.mean(np.array(ded) > 0.5):3.0f}% | "
              f"salto entre consultas {np.median(trem):4.1f} cm | |Δ| pedido {np.median([A[k][c]['dist_cm'] for k in ks]):4.1f} cm")
    fe = [k for k in ks if A[k]["er1"]["ordem"].startswith("Close")]
    nf = [k for k in ks if not A[k]["er1"]["ordem"].startswith("Close") and not A[k]["er1"].get("segura")]
    if fe:
        print(f"  ER-1 manda fechar ({len(fe)}): fecha {100*np.mean([A[k]['ordem_er1']['dedos_agora_fim'][1] > 0.5 for k in fe]):.0f}%")
    print(f"  ER-1 não manda fechar, mão vazia ({len(nf)}): fecha mesmo assim {100*np.mean([A[k]['ordem_er1']['dedos_agora_fim'][1] > 0.5 for k in nf]):.0f}%"
          f" | com a frase {100*np.mean([A[k]['frase']['dedos_agora_fim'][1] > 0.5 for k in nf]):.0f}%")
    g = [np.linalg.norm(np.subtract(A[k]["frase"]["fim_cm"], A[k]["gravado"]["fim_cm"])) for k in ks]
    print(f"  replay(frase) x gravado no robô: {np.median(g):.1f} cm")
