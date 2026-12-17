"""Resumo do placar_caneca.csv: por modelo e por posição.  python resume_placar.py [placar_caneca.csv]"""
import csv, sys
from collections import defaultdict
linhas = [l for l in csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "placar_caneca.csv")) if l["levantou"].strip()]
col = ["chegou", "fechou_na_caneca", "levantou", "fechou_no_vazio", "derrubou", "panico"]
por = defaultdict(list)
for l in linhas:
    por[l["modelo"]].append(l)
for m, ls in sorted(por.items()):
    tot = {c: sum(int(l[c] or 0) for l in ls) for c in col}
    ts = [float(l["tempo_s"]) for l in ls if l["tempo_s"].strip()]
    print(f"{m}: {len(ls)} tentativas | " + " | ".join(f"{c} {tot[c]}" for c in col) +
          (f" | tempo médio {sum(ts)/len(ts):.0f} s" if ts else ""))
    pos = defaultdict(lambda: [0, 0])
    for l in ls:
        pos[l["posicao"]][0] += int(l["levantou"] or 0); pos[l["posicao"]][1] += 1
    print("   por posição (levantou/tentativas): " + "  ".join(f"{p} {a}/{n}" for p, (a, n) in sorted(pos.items())))
