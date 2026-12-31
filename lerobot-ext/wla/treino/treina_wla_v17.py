#!/usr/bin/env python
"""WLA v17 (29/12/2026): o v16 INTEIRO congelado + LoRA NOVO só na atenção do DiT (a receita do lora_prometheus_dex3:
r 16, alpha 32). Ajuste pequeno sobre o que o v16 já sabe. Tudo do treina_wla_v13.py, mudando só:
  - carrega o v16 (que já tem o LoRA do VLM), DEPOIS injeta o LoRA do DiT (nasce em zero: passo 0 = v16) e congela o resto;
  - na validação (só imagens reais, os lotes do v16): se a caneca ou o coador piorar mais que trainer.v17.piora, para."""
import os, runpy, sys
from pathlib import Path
os.environ["WLA_TATO"] = "1"
sys.path[:0] = [os.getcwd(), str(Path(__file__).resolve().parent)]
import treina_wla_v9 as V9
import treina_cotreino_wla as C
import wla_v2
T = V9.T
_init, _met = T.VLATrainer.init_checkpoint_and_lora, wla_v2.metricas_validacao
REF, LIM = {}, [1.2]


def init(self):
    ac = self.config.trainer.lora.action_model; ac.enabled = False
    try:
        _init(self)
    finally:
        ac.enabled = True      # a config salva precisa dizer que o DiT tem LoRA (o servidor lê dela)
    from omegaconf import OmegaConf
    self.model = C.apply_lora_adapters(self.model, {"enabled": True, "action_model": OmegaConf.to_container(ac, resolve=True)})
    for k, p in self.model.named_parameters():
        p.requires_grad = k.startswith("action_model.") and "lora_" in k
    for k, m in self.model.qwen_vl_interface.named_modules():
        if "lora_dropout" in k and hasattr(m, "p"):
            m.p = 0.0
    self.model.qwen_vl_interface.model.gradient_checkpointing_disable()   # congelado: não há o que recalcular
    LIM[0] = float(self.config.trainer.v17.piora)
    n = lambda f: sum(p.numel() for p in self.model.parameters() if f(p)) / 1e6
    print(f"V17 treina {n(lambda p: p.requires_grad):.1f} M | congelados {n(lambda p: not p.requires_grad):.0f} M", flush=True)


def metricas(m, lotes, troca=True):
    r = _met(m, lotes, troca); a = {k: v for k, v in r.items() if k in ("caneca/erro_mao_dir_cm", "coador/erro_mao_dir_cm")}
    print("V17 VAL " + " | ".join(f"{k} {v:.2f}" for k, v in sorted(r.items()) if "/" in k and ("erro_mao_dir_cm" in k or "dedos" in k or "fecha" in k)), flush=True)
    if not REF:
        assert len(a) == 2, f"validação sem caneca/coador: {list(r)}"
        REF.update(a)
    elif any(v > LIM[0] * REF[k] for k, v in a.items()):
        print(f"V17 PAROU: piorou nas imagens reais {a} contra o v16 {REF}", flush=True); os._exit(3)
    return r


T.VLATrainer.init_checkpoint_and_lora, wla_v2.metricas_validacao = init, metricas
if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "treina_wla_v13.py"), run_name="__main__")
