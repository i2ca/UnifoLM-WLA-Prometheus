#!/usr/bin/env python
"""ER-1 v3 (13/11/2026) — junta o dataset de treino: destilação com dica (~45%), ferramentas, um pouco da EPIC v2
(perguntas visuais curtas e "como eu faria"), retenção geral da v2 e as CORREÇÕES feitas na cabine.
Saída: ~/er1_v3/dados/treino.jsonl"""
import glob
import json
import random
import sqlite3
from pathlib import Path

H = Path.home()
rnd = random.Random(5)
T = []
for f in sorted(glob.glob(str(H / "er1_v3/destila/parte*.jsonl"))):
    T += [json.loads(l) for l in open(f)]
T += [json.loads(l) for l in open(H / "er1_v3/ferramentas/treino.jsonl")]
epic = [json.loads(l) for l in open(H / "epic/er1_dados/treino.jsonl")]
T += rnd.sample(epic, min(5000, len(epic)))
T += [json.loads(l) for l in open(H / "er1_v2/geral/geral_treino.jsonl")]
db = Path("/data/mrwlker/er1_conversa/memoria.db")
if db.exists():
    for q, c in sqlite3.connect(db).execute("select pergunta, correcao from conversa where correcao is not null and correcao != ''"):
        for _ in range(3):                       # correção da equipe pesa mais
            T.append({"imagens": [], "pergunta": q, "resposta": c, "tipo": "correcao", "dataset": "cabine"})
for t in T:
    t.pop("alvo", None)
    t.pop("id", None)
    t.setdefault("dataset", "?")
rnd.shuffle(T)
out = H / "er1_v3/dados"
out.mkdir(parents=True, exist_ok=True)
with open(out / "treino.jsonl", "w") as f:
    for t in T:
        f.write(json.dumps(t, ensure_ascii=False) + "\n")
cont = {}
for t in T:
    k = t["tipo"].split("_")[0] + ("_" + t["tipo"].split("_")[1] if t["tipo"].startswith(("d_", "ferr_")) else "")
    cont[k] = cont.get(k, 0) + 1
print(f"treino {len(T)}:", dict(sorted(cont.items())))
