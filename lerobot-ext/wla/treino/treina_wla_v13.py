#!/usr/bin/env python
"""WLA v13 (14/11/2026): do BASE DA UNITREE, só com os nossos dados, e a frase de cada segundo dada pelo ER-1.

  - parte do UnifoLM-WLA-1.0-Base (sem a linhagem v7..v12): treino completo (visão com lr muito baixo), o projetor
    de estado cresce para o TATO (tato_v9, estado 78) — tudo do treina_wla_v9.py;
  - frase: em trainer.v13.rotulos.prob das amostras, a ORDEM que o ER-1 deu para aquele segundo do episódio
    (rotula_wla_er1.py: "Carry it left and down toward the X mark."); no resto, a frase do passo (a tarefa do dataset,
    que é o que o ER-1 v3 manda com passo(n));
  - troca de frase (lingua_contraste): a rival de uma frase é uma frase de OUTRO dataset (sorteada a cada passo), e
    as rivais fixas da config (02 coador <-> 03 X, caneca <-> maçã);
  - v13n (WLA_NEUTRA=1): o controle — o WLA ouve sempre a frase neutra do v12n, sem rótulos e sem contraste.

    cd ~/DEV/unifolm-wla-lora && accelerate launch --num_processes 1 .../treina_wla_v13.py \\
        --config_yaml unifolm_wla/config/training/prometheus_v13.yaml
"""
import os
import random
import sys
from pathlib import Path

os.environ["WLA_TATO"] = "1"
sys.path.insert(0, os.getcwd())
sys.path.insert(0, str(Path(__file__).resolve().parent))

from omegaconf import OmegaConf  # noqa: E402

import treina_wla_v9 as V9  # noqa: E402  (tato + v8: rivais/projetor + v7: lr por módulo, passo, validação)
import treina_wla_v8 as V8  # noqa: E402
import wla_v2  # noqa: E402

T = V9.T
V7 = V8.V7
NEUTRA = "Follow the command of the high-level controller."
NEUTRO = os.environ.get("WLA_NEUTRA") == "1"

if NEUTRO:
    from unifolm_wla.model.modules.vlm.QWen3 import _QWen3_VL_Interface as Q
    _build = Q.build_qwenvl_inputs

    def _build_neutra(self, images, instructions, *a, **kw):
        return _build(self, images, [NEUTRA] * len(instructions), *a, **kw)

    Q.build_qwenvl_inputs = _build_neutra
    print(f"🔇 v13n: o WLA ouve só '{NEUTRA}'", flush=True)


class RivaisV13(V8.Rivais):
    """as rivais da config; para qualquer outra frase (ordem do ER-1 ou tarefa), uma frase de OUTRO dataset."""

    def __init__(self, base, pool):
        super().__init__(base)
        self.pool = pool                                    # dataset -> [frases]
        self.dono = {f: d for d, fs in pool.items() for f in fs}
        self.ds = list(pool)

    def get(self, k, padrao=None):
        v = super().get(k)
        if v is not None:
            return v
        d = self.dono.get(k)
        outros = [x for x in self.ds if x != d]
        if not outros:
            return padrao
        return random.choice(self.pool[random.choice(outros)])


ROTULOS = {}
_rivais_v8 = V7._rivais_da_config


def _rivais_da_config(cfg):
    base = _rivais_v8(cfg)
    pool = {}
    for d, eps in (ROTULOS.get("mapa") or {}).items():
        fs = sorted({o for lst in eps.values() for o in lst if o})
        pool[d] = fs
    tar = (cfg.trainer.get("v13", None) or {}).get("tarefas", None)
    tar = OmegaConf.to_container(tar, resolve=True) if OmegaConf.is_config(tar) else (tar or {})
    for d, t in tar.items():
        pool.setdefault(d, []).append(t)
    r = RivaisV13(base, pool)
    print(f"🔀 v13: rivais fixas {len(base)}; banco de frases de {len(pool)} datasets "
          f"({sum(len(v) for v in pool.values())} frases) para as outras", flush=True)
    return r


V7._rivais_da_config = _rivais_da_config


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_yaml", required=True)
    args, resto = ap.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config_yaml), OmegaConf.from_dotlist(T.normalize_dotlist_args(resto)))
    v2 = cfg.trainer.get("v2", {}) or {}
    v13 = cfg.trainer.get("v13", {}) or {}
    cont = (lambda x: OmegaConf.to_container(x, resolve=True) if x else None)   # noqa: E731
    wla_v2.FONTES.update(cont(v2.get("fontes", None)) or {})
    if v2.get("split"):
        wla_v2.instala_split(v2["split"], "treino")
    rot = cont(v13.get("rotulos", None))
    if rot and not NEUTRO:
        ROTULOS.update(wla_v2.carrega_rotulos_er1(rot["arquivos"], float(rot.get("prob", 0.7))))
        ROTULOS["neutra"] = float(rot.get("neutra", 0.0))   # 16/11 (v13a2): fração com a frase neutra
        if ROTULOS["neutra"]:
            print(f"🔇 frase NEUTRA em {ROTULOS['neutra']:.0%} das amostras (o resto: ordem do ER-1 / frase do passo)",
                  flush=True)
    wla_v2.instala_balanceamento(float(v2.get("balanceia", 1.0)), cont(v2.get("frases", None)), None,
                                 float(v2.get("texto_vazio", 0.0)), None,
                                 cont(v2.get("aumento_imagem", None)), cont(v2.get("desliga_camera", None)),
                                 ROTULOS or None)
    wla_v2.instala_pesos_acao(cont(v2.get("pesos", None)) or {})
    cfg = T.apply_config_compat(cfg)
    cfg.config_yaml = args.config_yaml
    T.main(cfg)
