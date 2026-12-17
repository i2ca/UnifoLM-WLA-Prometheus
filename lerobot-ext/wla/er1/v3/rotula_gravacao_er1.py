#!/usr/bin/env python
"""ER-1 ROTULA AS GRAVAÇÕES DO ÓCULOS NA ATHENA (13/11/2026) — sem a PGX: um quadro a cada --passo s do video_30fps.mp4;
o ER-1 (v3 época 2, treinado a descrever ações "A pessoa está ...") descreve a ação e escolhe qual dos 10 passos do
café está acontecendo (0 = nenhum). Saída: rotulos_er1.jsonl na pasta da sessão.

    CUDA_VISIBLE_DEVICES=2 python rotula_gravacao_er1.py /data/mrwlker/gravacoes_ar/<sessão> [...] [--passo 1.0]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent))
import treina_lora_er1 as T  # noqa: E402
from comum_v3 import PASSOS  # noqa: E402

ADAPTADOR = "/data/mrwlker/er1_lora/er1_v3/ep2/adaptador"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pastas", nargs="+")
    ap.add_argument("--passo", type=float, default=1.0)
    ap.add_argument("--adaptador", default=ADAPTADOR)
    a = ap.parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(T.ER1)
    m = AutoModelForImageTextToText.from_pretrained(T.ER1, dtype=torch.bfloat16, device_map="cuda").eval()
    if a.adaptador:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, a.adaptador).eval()
    lista = "; ".join(f"{n} = {pt}" for n, (pt, _) in PASSOS.items())
    q_desc = ("Esta imagem é a visão em primeira pessoa de alguém na mesa do café usando as próprias mãos. "
              "Em UMA frase curta em português começando com \"A pessoa está\", diga o que ela está fazendo agora.")
    q_passo = (f"Visão em primeira pessoa de alguém na mesa do café. Qual destes passos está acontecendo agora: {lista}? "
               "Responda só com o número (0 se nenhum).")
    for pasta in map(Path, a.pastas):
        cap = cv2.VideoCapture(str(pasta / "video_30fps.mp4"))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        (pasta / "quadros_er1").mkdir(exist_ok=True)
        out, passo_q = [], max(1, int(round(a.passo * 30)))
        for i in range(passo_q // 2, n, passo_q):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, q = cap.read()
            if not ok:
                break
            arq = pasta / "quadros_er1" / f"{i:05d}.jpg"
            cv2.imwrite(str(arq), cv2.resize(q, (640, 480)))
            desc = T.responde(m, proc, [str(arq)], q_desc, max_tokens=48).strip()
            num = T.responde(m, proc, [str(arq)], q_passo, max_tokens=6)
            achou = re.search(r"\b(10|[0-9])\b", num)
            out.append({"quadro": i, "s": round(i / 30, 2), "descricao": desc, "passo": int(achou.group(1)) if achou else 0,
                        "passo_nome": PASSOS.get(int(achou.group(1)), ("nenhum",))[0] if achou and int(achou.group(1)) else "nenhum"})
            print(f"   {pasta.name} {i / 30:6.1f}s passo {out[-1]['passo']:2d} | {desc}", flush=True)
        with open(pasta / "rotulos_er1.jsonl", "w") as fh:
            for x in out:
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"🏷️ {pasta.name}: {len(out)} quadros rotulados -> rotulos_er1.jsonl", flush=True)


if __name__ == "__main__":
    main()
