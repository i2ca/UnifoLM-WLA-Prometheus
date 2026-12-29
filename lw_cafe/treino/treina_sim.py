#!/usr/bin/env python
"""WLA no dataset simulado do café (29/12/2026): uma frase fixa por tarefa, sem perguntas do ER-1.
Por cima do treina_wla_v13/v9, muda só o passo:
  - frase errada (tabela fixa, frases_sim.ERRADA) em 1 de cada `trainer.sim.troca_cada` lotes, IGUAL nas duas GPUs,
    reaproveitando as imagens já codificadas (a visão é congelada);
  - o VLM só recalcula ativações nesses lotes (dois forwards não cabem em 80 GB); nos outros guarda (2,6x mais rápido).
CONFERE=1: compara os gradientes dos dois jeitos no mesmo lote e sai."""
import math, os, sys, time
from pathlib import Path
import torch
os.environ["WLA_TATO"] = "1"
sys.path[:0] = [os.getcwd(), str(Path(__file__).resolve().parent)]
import treina_wla_v9 as V9
import wla_v2
from omegaconf import OmegaConf
from frases_sim import ERRADA, NOME
T = V9.T
wla_v2.tarefa = lambda f: NOME.get(f, f)            # validação separada por tarefa
wla_v2.rivais = lambda fs: {f: ERRADA[f] for f in fs}
_metricas = wla_v2.metricas_validacao


def metricas(m, lotes, troca=True):
    """As métricas são da mão direita; o pote é com a esquerda: mede de novo com as fatias espelhadas e usa nas tarefas do pote."""
    from unifolm_wla.dataloader.multi_source_dataset import action_mapping as AM
    r, S = _metricas(m, lotes, troca), AM.SLICES; vira = lambda k: k.replace("right_", "#").replace("left_", "right_").replace("#", "left_")
    AM.SLICES = {vira(k): v for k, v in S.items()}
    try:
        e = _metricas(m, lotes, troca)
    finally:
        AM.SLICES = S
    r.update({k: v for k, v in e.items() if "pote" in k}); por = {k: v for k, v in r.items() if "/" in k}
    for n in ("erro_mao_dir_cm", "erro_mao_dir_fim_cm", "dedos_dir_acerto_%", "lingua_%", "fecha_no_tempo_%"):
        x = {k.split("/")[0]: v for k, v in por.items() if k.endswith("/" + n)}
        if x:
            print(f"VAL {n}: média {sum(x.values()) / len(x):.2f} | " + " | ".join(f"{k} {v:.1f}" for k, v in sorted(x.items())), flush=True)
    return r


wla_v2.metricas_validacao = metricas


def prepara(self):
    vlm = self.accelerator.unwrap_model(self.model).qwen_vl_interface.model; vis = vlm.model.visual; vf = vis.forward; self._cache = c = {"modo": None, "v": None}; self._micro = 0
    assert not any(p.requires_grad for p in vis.parameters()), "a visão está treinando: não dá para reaproveitar"

    def f(*a, **k):
        if c["modo"] == "usa":
            return c["v"][0](**c["v"][1])
        r = vf(*a, **k)
        if c["modo"] == "guarda":
            c["v"] = (type(r), dict(r.items()))
        return r
    vis.forward = f
    self._recalcula = lambda s: vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}) if s else vlm.gradient_checkpointing_disable()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True; torch.set_num_threads(16)


def confere(self, b):
    m = self.accelerator.unwrap_model(self.model); ps = [p for p in m.parameters() if p.requires_grad]; G = []
    for modo in (True, True, False):
        self._recalcula(modo); torch.manual_seed(5); torch.cuda.manual_seed_all(5)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l = m.forward(b)["action_loss"]
        g = torch.autograd.grad(l, ps, allow_unused=True); G.append((l.item(), torch.cat([x.float().flatten().cpu() for x in g if x is not None])))
    n = G[0][1].norm(); print("GRADIENTE perdas", [x[0] for x in G], "| repetindo igual:", float((G[1][1] - G[0][1]).norm() / n), "| guardando em vez de recalcular:", float((G[2][1] - G[0][1]).norm() / n), flush=True); os._exit(0)


def passo(self, b, batch_vlm=None):
    cfg, n = self.config, self.completed_steps; s = cfg.trainer.sim
    if not hasattr(self, "_cache"):
        prepara(self)
        if os.environ.get("CONFERE"):
            confere(self, b)
    curto = int(cfg.trainer.get("teste_curto", 0) or 0)
    if curto and n >= curto:
        print(f"TESTE CURTO ok: {n} passos, {(time.time() - self._t0) / (n - 5):.2f} s/passo, pico {torch.cuda.max_memory_allocated() / 2**30:.0f} GB", flush=True); self.accelerator.wait_for_everyone(); os._exit(0)
    if n == 5 and not hasattr(self, "_t0"):
        self._t0 = time.time()
    self._micro += 1; troca = self._micro % int(s.troca_cada) == 0; c = self._cache; r = {}; self._recalcula(troca); sem = int(torch.randint(2**31, (1,))); dev = self.accelerator.device
    with self.accelerator.accumulate(self.model):
        self.optimizer.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            c["modo"] = "guarda" if troca else None
            with torch.random.fork_rng(devices=[dev]):
                torch.manual_seed(sem); out = self.model.forward(b)
            total = perda = out["action_loss"]
            if troca:
                bt = dict(b); bt["task"] = [ERRADA[t] for t in b["task"]]; c["modo"] = "usa"
                with torch.random.fork_rng(devices=[dev]):
                    torch.manual_seed(sem); ruim = self.model.forward(bt)["action_loss"]
                l = torch.relu(float(s.margem) * perda.detach() + perda - ruim); total = total + l; r.update(lingua_loss=l.item(), lingua_razao_treino=(ruim / perda.clamp(min=1e-6)).item())
            c["modo"], c["v"] = None, None
        if not math.isfinite(total.item()):
            print(f"PERDA NÃO FINITA no passo {n}", flush=True); os._exit(1)
        self.accelerator.backward(total)
        if cfg.trainer.gradient_clipping is not None:
            self.accelerator.clip_grad_norm_(self.model.parameters(), cfg.trainer.gradient_clipping)
        self.optimizer.step()
        if self.accelerator.sync_gradients:
            self.lr_scheduler.step()
    r["action_dit_loss"] = perda.item(); self._med = .99 * getattr(self, "_med", r["action_dit_loss"]) + .01 * r["action_dit_loss"]
    if self._micro % 200 == 0 and self.accelerator.is_main_process:
        print(f"PERDA passo {n} média {self._med:.4f} frase_errada/certa {r.get('lingua_razao_treino', 0):.2f} {time.strftime('%H:%M:%S')}", flush=True)
    return r


T.VLATrainer._train_step = passo
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--config_yaml", required=True); a, resto = ap.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(a.config_yaml), OmegaConf.from_dotlist(T.normalize_dotlist_args(resto))); v2 = cfg.trainer.v2; cont = lambda x: OmegaConf.to_container(x, resolve=True) if x else None
    wla_v2.instala_split(v2.split, "treino"); wla_v2.instala_balanceamento(1.0, None, None, 0.0, None, cont(v2.aumento_imagem), None); wla_v2.instala_pesos_acao(cont(v2.pesos))
    cfg = T.apply_config_compat(cfg); cfg.config_yaml = a.config_yaml; T.main(cfg)
