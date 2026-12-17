#!/usr/bin/env python
"""ER-1 v3 (13/11/2026) — DESTILAÇÃO COM DICA: o ER-1 ORIGINAL escreve as respostas, em frase natural, sabendo a
resposta certa (a anotação da EPIC, o texto da base de conhecimento); o aluno (v3) treina SEM a dica. Assim a v3
aprende o conteúdo certo sem perder o jeito de falar do original (a v2 decorou frases prontas e o formato da EPIC).

Tipos (um arquivo por GPU, retoma de onde parou):
  acao      3 quadros seguidos da EPIC -> "o que a pessoa está fazendo?" (PT/EN)  [o que faltou na jarra servindo]
  proxima   3 quadros -> "o que ela vai fazer em seguida?"
  robo      quadros da cabeça do G1 -> perguntas abertas em PT, sem dica (só retenção do original)
  saber     seção da base de conhecimento (conhecimento/*.md + memória da cabine) -> pergunta -> resposta em 1ª pessoa
  quem      identidade/corpo/limites -> perguntas sobre ele mesmo (PT/EN), 3 amostras cada
Saída: ~/er1_v3/destila/parte{K}.jsonl e ~/er1_v3/destila/teste_acao.jsonl (EPIC fora do treino, para a avaliação)
    CUDA_VISIBLE_DEVICES=0 python destila_v3.py --parte 0 --partes 2
"""
import argparse
import glob
import json
import random
import re
import sqlite3
import sys
import time
import zlib
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comum_v3 import ER1  # noqa: E402

H = Path.home()
CON = Path(__file__).resolve().parent.parent / "conhecimento"
Q_ACAO = {"pt": ["O que a pessoa está fazendo?", "Descreva a ação nessas imagens.", "O que aconteceu nesses últimos segundos?",
                 "Que ação você vê aqui?", "O que essa pessoa está fazendo com as mãos?", "Me diga o que está acontecendo."],
          "en": ["What is the person doing?", "Describe the action in these frames.", "What happened in the last few seconds?",
                 "What action do you see here?", "What are this person's hands doing?"]}
Q_PROX = {"pt": ["O que a pessoa provavelmente vai fazer em seguida?", "Qual deve ser o próximo passo dela?"],
          "en": ["What will the person probably do next?", "What is the likely next step?"]}
Q_ROBO = ["Descreva o que você vê.", "O que tem na mesa?", "O que dá para pegar aqui?", "Onde estão as minhas mãos?",
          "Que objetos você reconhece nessa imagem?", "Essa cena parece uma cozinha ou um laboratório?",
          "Tem algum objeto perto da borda da mesa?", "Quantas mãos de robô aparecem?"]
Q_SABER = ["O que você sabe sobre {t}?", "Me fala de {t}.", "Pode me explicar {t}?", "Tell me about {t}.",
           "Resume pra mim: {t}.", "Uma pergunta: {t}, o que é?"]
Q_QUEM = ["Quem é você?", "Qual é o seu nome?", "Who are you?", "Onde você foi feito?", "Quem te programou?",
          "O que você sabe fazer?", "What can you do?", "Você sabe fazer café?", "Como você faz café?",
          "Quantos dedos você tem?", "Você consegue lavar a louça?", "Você pode cortar o pão pra mim?",
          "Como você enxerga?", "Quantas câmeras você tem?", "Você consegue andar sozinho?", "Como você sabe onde fica a mesa?",
          "Como você pensa?", "O que é o ER-1?", "O que é o WLA?", "Você aprende coisas novas?", "Como eu te ensino uma tarefa?",
          "E se você errar um passo?", "Como eu faço você parar?", "Você é perigoso?", "Do you speak English?",
          "Você está ligado agora?", "Onde fica o LCAD?", "O que é a UFES?", "Qual mão você usa para fazer café?",
          "Você consegue colocar o pó de café?", "O que você faz quando não vê um objeto?", "Você pode mexer na água quente?",
          "Quem é a sua equipe?", "Para que você serve?", "Você tem sentimentos?", "Qual a sua cidade?",
          "Você consegue segurar uma caneca cheia?", "Como funciona a sua mão?", "Você sabe onde está agora?",
          "What is your body like?"]
PROIBIDO = re.compile(r"anota|annotat|label|rótulo|dica|hint|texto fornecido|provided text|according to the|de acordo com o texto|próxima ação|next action|ação atual|current action",
                      re.I)


def msgs(imagens, texto):
    return [{"role": "user", "content": [{"type": "image", "image": Image.open(p).convert("RGB")} for p in imagens]
             + [{"type": "text", "text": texto}]}]


@torch.inference_mode()
def gera_lote(m, proc, lote, max_tokens):
    ent = proc.apply_chat_template([msgs(x["imagens_prof"], x["dica"]) for x in lote], tokenize=True,
                                   add_generation_prompt=True, return_dict=True, return_tensors="pt",
                                   padding=True).to(m.device)
    out = m.generate(**ent, max_new_tokens=max_tokens, do_sample=True, temperature=0.7, top_p=0.9,
                     repetition_penalty=1.05)
    n = ent["input_ids"].shape[1]
    return [proc.decode(o[n:], skip_special_tokens=True).strip() for o in out]


TROCA = {"eu": "você", "meu": "seu", "minha": "sua", "meus": "seus", "minhas": "suas", "sou": "é", "penso": "pensa",
         "sei": "sabe", "me": "se", "movo": "move", "oriento": "orienta", "respondo": "responde", "estou": "está",
         "faço": "faz", "comigo": "com você"}


def voce(t):
    """Título em 1ª pessoa ("meu corpo", "como eu penso") -> como a PESSOA pergunta ("seu corpo", "como você pensa")."""
    return " ".join(TROCA.get(w, w) for w in t.split())


def limpa(r, tipo, pergunta):
    r = re.sub(r"^(Olá|Oi)[!,.]?\s*", "", r).strip() if not re.match(r"(?i)(oi|olá|bom dia|boa)", pergunta) else r
    if tipo in ("acao", "proxima") and not re.match(r"(A pessoa|Ela|The person|They)\b", r):
        return ""                                  # rótulo seco ("cozinhar ovo") em vez de frase: fora
    w = re.findall(r"\w+", r.lower())
    tri = [" ".join(w[i:i + 3]) for i in range(len(w) - 2)]
    if tri and max(tri.count(t) for t in set(tri)) >= 3:
        return ""                                  # entrou em loop ("um copo de vidro, um copo de vidro...")
    return r


def secoes():
    S = []
    for f in sorted(CON.glob("*.md")):
        for bloco in re.split(r"\n(?=# )", f.read_text()):
            lin = bloco.strip().split("\n", 1)
            if len(lin) == 2 and lin[0].startswith("#") and len(lin[1].strip()) > 40:
                S.append((lin[0].lstrip("# ").strip(), lin[1].strip()[:1500]))
    db = Path("/data/mrwlker/er1_conversa/memoria.db")
    if db.exists():
        c = sqlite3.connect(db)
        for t, x in c.execute("select titulo, texto from conhecimento where ativo=1"):
            if t and x and len(x) > 40 and not any(t == s[0] for s in S):
                S.append((t, x[:1500]))
    return S


def itens(rnd):
    """Todos os pedidos de destilação, na mesma ordem em todas as GPUs (cada uma pega a sua fatia)."""
    acoes = [json.loads(l) for f in sorted(glob.glob(str(H / "epic/acoes_*.jsonl"))) for l in open(f)]
    acoes = [a for a in acoes if all(Path(p).exists() for p in a["imgs"])]
    rnd.shuffle(acoes)
    teste, acoes = acoes[:300], acoes[300:]
    I = []
    for k, a in enumerate(acoes[:6000]):
        lg = "pt" if k % 2 == 0 else "en"
        obj = ", ".join(re.findall(r"'([^']+)'", a["objetos"])) or a["objeto"]
        dica = (f"Estas 3 imagens são quadros seguidos dos últimos segundos, vistos pelos olhos de uma pessoa. A ação "
                f"anotada é \"{a['narracao']}\" (objetos: {obj}). Sem falar de anotação, escreva uma ou duas frases completas "
                "em português do Brasil dizendo o que a pessoa está fazendo e com quais objetos. Comece com \"A pessoa está\".") if lg == "pt" else (
                f"These 3 images are consecutive frames from the last few seconds, seen through a person's eyes. The annotated "
                f"action is \"{a['narracao']}\" (objects: {obj}). Without mentioning annotations, write one or two full sentences "
                "saying what the person is doing and with which objects. Start with \"The person is\".")
        I.append({"id": f"acao_{a['id']}", "tipo": "acao", "imagens": a["imgs"], "imagens_prof": a["imgs"], "dica": dica,
                  "pergunta": rnd.choice(Q_ACAO[lg]), "max": 80})
    for k, a in enumerate([a for a in acoes[6000:] if a.get("proxima")][:1500]):
        lg = "pt" if k % 2 == 0 else "en"
        dica = (f"Estas 3 imagens mostram uma pessoa fazendo \"{a['narracao']}\". A próxima ação anotada é \"{a['proxima']}\". "
                "Sem falar de anotação, escreva uma frase completa em português do Brasil sobre o que ela provavelmente vai fazer "
                "em seguida e por quê. Comece com \"Ela provavelmente vai\".") \
            if lg == "pt" else (f"These 3 images show a person doing \"{a['narracao']}\". The next annotated action is "
                                f"\"{a['proxima']}\". Without mentioning annotations, write one full sentence about what they will probably do "
                                "next and why. Start with \"They will probably\".")
        I.append({"id": f"prox_{a['id']}", "tipo": "proxima", "imagens": a["imgs"], "imagens_prof": a["imgs"], "dica": dica,
                  "pergunta": rnd.choice(Q_PROX[lg]), "max": 60})
    for p in sorted(glob.glob(str(H / "epic/quadros_g1/*.jpg"))):
        q = rnd.choice(Q_ROBO)
        I.append({"id": f"robo_{Path(p).stem}", "tipo": "robo", "imagens": [p], "imagens_prof": [p],
                  "dica": "Você é o Prometheus, um robô humanoide G1 com dois braços e duas mãos robóticas de três dedos; "
                          "esta é a câmera da sua cabeça e as mãos robóticas que aparecem são as suas. " + q +
                          " Responda direto, sem cumprimentar, em uma ou duas frases em português do Brasil, só com o que "
                          "dá para ver na imagem.",
                  "pergunta": q, "max": 72})
    for t, x in secoes():
        tv = voce(t.lower())
        for q in rnd.sample(Q_SABER, 3):
            q = q.format(t=tv)
            I.append({"id": f"saber_{zlib.crc32((t + q).encode())}", "tipo": "saber", "imagens": [], "imagens_prof": [],
                      "dica": f"Você é o Prometheus, robô humanoide do LCAD/UFES. Use este texto que você sabe:\n\n{x}\n\n"
                              f"Pergunta: {q}\nResponda em primeira pessoa, de forma natural e curta (2 a 4 frases), no idioma "
                              "da pergunta, sem dizer que leu um texto.", "pergunta": q, "max": 160})
    quem = "\n\n".join((CON / f).read_text() for f in ("identidade.md", "corpo.md", "mesa_do_cafe.md") if (CON / f).exists())
    for q in Q_QUEM:
        for r in range(3):
            I.append({"id": f"quem_{zlib.crc32(q.encode())}_{r}", "tipo": "quem", "imagens": [], "imagens_prof": [],
                      "dica": f"Você é o Prometheus. Isto é o que você sabe sobre si mesmo:\n\n{quem}\n\nPergunta: {q}\n"
                              "Responda em primeira pessoa, curto (1 a 3 frases), simpático, no idioma da pergunta, sem dizer "
                              "que leu um texto. Se não souber, diga que não sabe.", "pergunta": q, "max": 120})
    return I, teste


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parte", type=int, default=0)
    ap.add_argument("--partes", type=int, default=2)
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--max", type=int, default=0, help="teste rápido: só N itens")
    a = ap.parse_args()
    I, teste = itens(random.Random(13))
    out = H / "er1_v3/destila"
    out.mkdir(parents=True, exist_ok=True)
    if a.parte == 0:
        with open(out / "teste_acao.jsonl", "w") as f:
            for t in teste:
                f.write(json.dumps({"imagens": t["imgs"], "narracao": t["narracao"], "verbo": t["verbo"], "objeto": t["objeto"],
                                    "objetos": t["objetos"]}, ensure_ascii=False) + "\n")
    meus = I[a.parte::a.partes]
    if a.max:
        meus = meus[:a.max]
    arq = out / f"parte{a.parte}.jsonl"
    feitos = {json.loads(l)["id"] for l in open(arq)} if arq.exists() else set()
    meus = [x for x in meus if x["id"] not in feitos]
    meus.sort(key=lambda x: (x["tipo"], len(x["imagens"])))     # lotes parecidos (mesmo nº de imagens)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(ER1)
    proc.tokenizer.padding_side = "left"
    m = AutoModelForImageTextToText.from_pretrained(ER1, dtype=torch.bfloat16, device_map="cuda").eval()
    print(f"parte {a.parte}: {len(meus)} a gerar ({len(feitos)} já feitos)", flush=True)
    t0, n, ruins = time.time(), 0, 0
    with open(arq, "a") as f:
        i = 0
        while i < len(meus):
            lote = [meus[i]]
            while len(lote) < a.lote and i + len(lote) < len(meus) and meus[i + len(lote)]["tipo"] == lote[0]["tipo"]:
                lote.append(meus[i + len(lote)])
            i += len(lote)
            for x, r in zip(lote, gera_lote(m, proc, lote, max(y["max"] for y in lote))):
                r = limpa(r, x["tipo"], x["pergunta"])
                if len(r) < 8 or PROIBIDO.search(r):
                    ruins += 1
                    continue
                f.write(json.dumps({"id": x["id"], "imagens": x["imagens"], "pergunta": x["pergunta"], "resposta": r,
                                    "tipo": "d_" + x["tipo"], "dataset": "destila"}, ensure_ascii=False) + "\n")
                n += 1
            f.flush()
            if (i // a.lote) % 20 == 0:
                print(f"  {i}/{len(meus)} · {n} ok · {ruins} descartados · {time.time() - t0:.0f} s", flush=True)
    print(f"FIM parte {a.parte}: {n} ok, {ruins} descartados, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
