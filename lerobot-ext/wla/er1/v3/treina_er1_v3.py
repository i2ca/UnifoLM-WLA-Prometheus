#!/usr/bin/env python
"""ER-1 v3 (13/11/2026) — LoRA nas camadas de LINGUAGEM do ER-1 ORIGINAL (visão intacta), do zero (não parte da v2),
em 2 GPUs (DDP, um exemplo por GPU por vez, acumulando). A perda é só na resposta.
    torchrun --nproc_per_node 2 treina_er1_v3.py --dados ~/er1_v3/dados/treino.jsonl --saida /data/mrwlker/er1_lora/er1_v3
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import treina_lora_er1 as T  # noqa: E402  (msgs, exemplo_treino)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--epocas", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--acumula", type=int, default=8, help="exemplos por GPU por passo (efetivo = x nº de GPUs)")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--inicia", default="", help="16/11 (v4): continua deste adaptador (ex.: o da v3) em vez de um LoRA novo")
    a = ap.parse_args()
    dist.init_process_group("nccl")
    rk, W, lr_ = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(lr_)
    todos = [json.loads(x) for x in open(Path(a.dados).expanduser())]
    if a.max:
        todos = todos[:a.max]
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(T.ER1)
    m = AutoModelForImageTextToText.from_pretrained(T.ER1, dtype=torch.bfloat16, device_map={"": lr_})
    if a.inicia:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, a.inicia, is_trainable=True)
    else:
      m = get_peft_model(m, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                     target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
    if rk == 0:
        m.print_trainable_parameters()
    ddp = DDP(m, device_ids=[lr_])
    dev = torch.device("cuda", lr_)
    por_gpu = len(todos) // W
    passos = math.ceil(por_gpu * a.epocas / a.acumula)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    aquece = max(1, passos // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / aquece) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / passos))))
    saida = Path(a.saida)
    if rk == 0:
        saida.mkdir(parents=True, exist_ok=True)
        print(f"treino {len(todos)} exemplos · {W} GPUs · {a.epocas} épocas · {passos} passos", flush=True)
    passo = 0
    for ep in range(1, a.epocas + 1):
        ddp.train()
        ordem = list(range(len(todos)))
        random.Random(ep).shuffle(ordem)
        meus = ordem[rk::W][:por_gpu]                 # mesmo nº em todas as GPUs (senão o DDP trava)
        t0, soma, n = time.time(), 0.0, 0
        for i, k in enumerate(meus):
            ex = T.exemplo_treino(proc, todos[k], dev)
            fim = (i + 1) % a.acumula == 0 or i + 1 == len(meus)
            if fim:
                perda = ddp(**ex).loss / a.acumula
                perda.backward()
            else:
                with ddp.no_sync():
                    perda = ddp(**ex).loss / a.acumula
                    perda.backward()
            soma += perda.item() * a.acumula
            n += 1
            if fim:
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                passo += 1
                if passo % 25 == 0 and rk == 0:
                    print(f"época {ep} passo {passo}/{passos} | perda {soma / n:.4f} | lr {sched.get_last_lr()[0]:.2e} | "
                          f"{(time.time() - t0) / (i + 1):.2f} s/exemplo/GPU", flush=True)
                    soma, n = 0.0, 0
        if rk == 0:
            m.save_pretrained(saida / f"ep{ep}" / "adaptador")
            print(f"✅ época {ep} salva em {saida / f'ep{ep}' / 'adaptador'}", flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
