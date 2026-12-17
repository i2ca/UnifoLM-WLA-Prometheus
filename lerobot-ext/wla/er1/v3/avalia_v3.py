#!/usr/bin/env python
"""ER-1 v3 (13/11/2026) — avaliação igual para o original, a v2 e a v3 (tudo fora do treino):
  retencao   300 sim/não gerais (concordância com o ER-1 original)          — não pode cair
  epic_sn    perguntas sim/não da EPIC (teste da v2)
  ferr_*     orquestração: JSON válido, ferramenta certa, ação certa (ferramenta + passo/lugar), com frases novas
  acao       3 quadros da EPIC fora do treino: a resposta cita o OBJETO / o VERBO da ação anotada
  quem       perguntas sobre ele mesmo com palavras-chave obrigatórias
    CUDA_VISIBLE_DEVICES=0 python avalia_v3.py --adaptador /data/mrwlker/er1_lora/er1_v3/ep2/adaptador --rotulo v3_ep2
    (sem --adaptador = ER-1 original)
"""
import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import treina_lora_er1 as T  # noqa: E402
from comum_v3 import le_acao  # noqa: E402

H = Path.home()
QUEM = [("Quem é você?", ["prometheus"]), ("Who are you?", ["prometheus"]), ("Onde você foi feito?", ["lcad", "ufes"]),
        ("Em que cidade você está?", ["vitória", "vitoria"]), ("Qual mão você usa para fazer café?", ["direita"]),
        ("Você consegue lavar a caneca?", ["não", "nao"]), ("Você pode usar uma faca?", ["não", "nao"]),
        ("Como eu faço você parar?", ["parar", "pânico", "panico"]), ("Quais os dois modelos que você usa para pensar e se mexer?", ["er-1", "wla"]),
        ("Você sabe colocar o pó de café com a colher?", ["ajuda", "não", "nao"]), ("Quantas câmeras você tem na cabeça?", ["duas", "2"]),
        ("Você consegue andar sozinho até a mesa do café?", ["mapa", "sim"]), ("Que computador roda o seu cérebro?", ["pgx", "spark"]),
        ("O que você faz se não enxergar a caneca?", ["olh", "procur", "gir"])]


def gera(m, proc, imagens, q, mx):
    return T.responde(m, proc, imagens, q, max_tokens=mx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adaptador", default="")
    ap.add_argument("--rotulo", default="original")
    ap.add_argument("--saida", default=str(H / "er1_v3/avaliacao"))
    ap.add_argument("--n-epic", type=int, default=500)
    ap.add_argument("--max-cada", type=int, default=0, help="teste rápido do script: N por bloco")
    a = ap.parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(T.ER1)
    m = AutoModelForImageTextToText.from_pretrained(T.ER1, dtype=torch.bfloat16, device_map="cuda").eval()
    if a.adaptador:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, a.adaptador).eval()
    R, amostras, t0 = {}, defaultdict(list), time.time()

    corta = (lambda L: L[:a.max_cada]) if a.max_cada else (lambda L: L)
    g = corta([json.loads(l) for l in open(H / "er1_v2/geral/geral_teste.jsonl")])
    R["retencao"] = sum(T.sim_nao(gera(m, proc, x["imagens"], x["pergunta"], 8)) == x["resposta"] for x in g) / len(g)

    e = [json.loads(l) for l in open(H / "epic/er1_dados/teste.jsonl")]
    e = [x for x in e if x["resposta"] in ("yes", "no")]
    e = corta(random.Random(0).sample(e, min(a.n_epic, len(e))))
    R["epic_sn"] = sum(T.sim_nao(gera(m, proc, x["imagens"], x["pergunta"], 8)) == x["resposta"] for x in e) / len(e)

    f = corta([json.loads(l) for l in open(H / "er1_v3/ferramentas/teste.jsonl")])
    por = defaultdict(lambda: [0, 0, 0, 0])
    for x in f:
        r = gera(m, proc, x["imagens"], x["pergunta"], 120)
        d, alvo = le_acao(r), x["alvo"]
        ok_f = bool(d) and d.get("ferramenta") == alvo["ferramenta"]
        chave = {"passo": "n", "ir_ate": "lugar"}.get(alvo["ferramenta"])
        ok_a = ok_f and (chave is None or (d.get("args") or {}).get(chave) == alvo["args"].get(chave))
        for k in ("ferr_total", x["tipo"]):
            por[k][0] += bool(d)
            por[k][1] += ok_f
            por[k][2] += ok_a
            por[k][3] += 1
        if len(amostras["ferr"]) < 12:
            amostras["ferr"].append({"estado": x["pergunta"].split("\n")[-2:], "resposta": r, "alvo": alvo})
    for k, (v, fo, ac, n) in sorted(por.items()):
        R[k] = {"json": round(v / n, 3), "ferramenta": round(fo / n, 3), "acao": round(ac / n, 3), "n": n}

    acao = corta([json.loads(l) for l in open(H / "er1_v3/destila/teste_acao.jsonl")])
    obj = verbo = 0
    for x in acao:
        r = gera(m, proc, x["imagens"], "What is the person doing? Answer in one sentence.", 48).lower()
        o = x["objeto"].split(":")[0].lower()
        v = x["verbo"].split("-")[0].lower()
        obj += o in r
        verbo += v[:4] in r
        if len(amostras["acao"]) < 15:
            amostras["acao"].append({"anotado": x["narracao"], "resposta": r})
    R["acao_objeto"], R["acao_verbo"] = obj / len(acao), verbo / len(acao)

    ok = 0
    for q, chaves in corta(QUEM):
        r = gera(m, proc, [], q, 100)
        ok += any(c in r.lower() for c in chaves)
        amostras["quem"].append({"pergunta": q, "resposta": r})
    R["quem"] = ok / len(corta(QUEM))
    R = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R.items()}
    R["segundos"] = round(time.time() - t0)
    out = Path(a.saida)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.rotulo}.json").write_text(json.dumps({"resultado": R, "amostras": amostras}, ensure_ascii=False, indent=1))
    print(f"[{a.rotulo}] " + json.dumps(R, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
