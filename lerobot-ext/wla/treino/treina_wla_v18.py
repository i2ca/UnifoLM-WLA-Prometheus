#!/usr/bin/env python
"""WLA v18 (29/12/2026): v16 + LoRA no MODELO INTEIRO (visão, linguagem e DiT), base congelada, treino longo, todos os dados.
Tudo do treina_wla_v13.py, mudando só:
  - carrega o v16 (que já tem o LoRA da linguagem, que CONTINUA treinando), DEPOIS injeta LoRA novo na visão e no DiT
    (nasce em zero: passo 0 = v16); nada fora do LoRA treina. is_resume=true retoma o último checkpoint deste treino;
  - reforço dos dedos: em trainer.v2.fontes.<fonte>.dedos = N, os quadros em que a mão direita fecha/abre no próximo
    segundo entram N vezes a mais;
  - na validação (lotes reais do v16): para se caneca ou coador piorar mais que trainer.v18.piora em 2 validações SEGUIDAS."""
import os, runpy, sys
from pathlib import Path
os.environ["WLA_TATO"] = "1"
sys.path[:0] = [os.getcwd(), str(Path(__file__).resolve().parent)]
import numpy as np
import treina_wla_v9 as V9
import treina_cotreino_wla as C
import wla_v2
from omegaconf import OmegaConf
T = V9.T
_init, _met, _bal = T.VLATrainer.init_checkpoint_and_lora, wla_v2.metricas_validacao, wla_v2.instala_balanceamento
REF, LIM, RUIM = {}, [1.2], [0]


def init(self):
    t = self.config.trainer; vl, ac = t.lora.qwen_vl_interface, t.lora.action_model; tudo = vl.target_modules
    if not t.get("is_resume", False):
        vl.target_modules, ac.enabled = t.v18.alvo_linguagem, False      # o que o v16 já tem
        try:
            _init(self)
        finally:
            vl.target_modules, ac.enabled = tudo, True                   # a config salva descreve TUDO (o servidor lê dela)
        novo = OmegaConf.to_container(vl, resolve=True); novo["target_modules"] = t.v18.alvo_visao
        self.model = C.apply_lora_adapters(self.model, {"enabled": True, "qwen_vl_interface": novo, "action_model": OmegaConf.to_container(ac, resolve=True)})
    else:
        _init(self)
    g = {}
    for k, p in self.model.named_parameters():
        p.requires_grad = "lora_" in k
        q = "visão" if ".visual." in k else "linguagem" if k.startswith("qwen") else "DiT"
        g[q] = g.get(q, 0) + p.requires_grad * p.numel() / 1e6
    assert all(v > 0 for v in g.values()) and len(g) == 3, g
    REF.update(OmegaConf.to_container(t.v18.referencia)); LIM[0] = float(t.v18.piora)
    print("V18 treina (M) " + " | ".join(f"{k} {v:.1f}" for k, v in g.items()) + f" | congelados {sum(p.numel() for p in self.model.parameters() if not p.requires_grad) / 1e6:.0f}", flush=True)


def metricas(m, lotes, troca=True):
    r = _met(m, lotes, troca)
    print("V18 VAL " + " | ".join(f"{k} {v:.2f}" for k, v in sorted(r.items()) if "/" in k and ("erro_mao_dir_cm" in k or "dedos" in k or "fecha" in k)), flush=True)
    RUIM[0] = RUIM[0] + 1 if any(r[k] > LIM[0] * v for k, v in REF.items()) else 0
    if RUIM[0] >= 2:
        print(f"V18 PAROU: duas validações piores que {LIM[0]}x o v16 {REF}", flush=True); os._exit(3)
    return r


def dedos(b, n):
    """b: Balanceado. Índices do mapa cujos dedos direitos mudam bastante no próximo 1 s entram n vezes a mais."""
    bom = []
    for d in b.ds._datasets:
        t = d.hf_dataset.data; f = np.stack(t.column("action.right_fig6d").to_numpy()).astype(np.float32); ep = t.column("episode_index").to_numpy()
        j = np.minimum(np.arange(len(f)) + 30, len(f) - 1); m = np.abs(f[j] - f).mean(1) * (ep[j] == ep)
        bom.append(m > .3 * max(np.percentile(m, 99.5), 1e-3))
    bom = np.concatenate(bom)[b.mapa]; antes = len(b.mapa); b.mapa = np.concatenate([b.mapa] + [b.mapa[bom]] * n)
    print(f"V18 DEDOS {b.ds.config.name}: {100 * bom.mean():.0f}% dos quadros fecham/abrem a mão -> {100 * bom.sum() * (n + 1) / len(b.mapa):.0f}% das amostras ({antes} -> {len(b.mapa)})", flush=True)


def balanceia(*a, **k):
    from unifolm_wla.dataloader.multi_source_dataset import dataloader as DL
    _bal(*a, **k); cria = DL.create_single_source_dataset

    def cria2(*x, **y):
        b = cria(*x, **y); n = int(wla_v2.FONTES.get(b.ds.config.name, {}).get("dedos", 0))
        if n:
            dedos(b, n)
        return b
    DL.create_single_source_dataset = cria2


T.VLATrainer.init_checkpoint_and_lora, wla_v2.metricas_validacao, wla_v2.instala_balanceamento = init, metricas, balanceia
if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "treina_wla_v13.py"), run_name="__main__")
