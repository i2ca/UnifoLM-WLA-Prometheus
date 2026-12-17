#!/usr/bin/env python
"""WLA v9 (04/11): o TATO da Dex3 no estado. Tudo do v8 (LoRA r64 na linguagem do VLM a partir do v7 passo 20000,
DiT inteiro, projetor de estado treinando, aumento de imagem, troca de frase), mais:

  - estado 60 -> 78: as 9 almofadas de pressão de cada mão (tato_v9.py; o conversor já gera
    observation.state.{left,right}_pressure). O v7 é carregado com o projetor de 120 entradas e logo depois a 1ª
    camada vira 156 (tato_v9.expande_projetor): as colunas antigas no lugar delas, as da pressão aleatórias com o
    DOBRO do desvio das antigas;
  - o projetor treina com lr ALTO (prometheus_v9.yaml) -- a pressão é entrada nova, aprende quase do zero;
  - dados: só os dois datasets COM tato (pegar o copo, 32 eps; ligar a chaleira sem tomada, 25 eps).

    cd ~/DEV/unifolm-wla-lora && WLA_TATO=1 accelerate launch ... treina_wla_v9.py \\
        --config_yaml unifolm_wla/config/training/prometheus_v9.yaml
"""
import os
import sys
from pathlib import Path

os.environ["WLA_TATO"] = "1"   # herdado pelos leitores do DataLoader (spawn): o wla_v2 instala o tato neles
sys.path.insert(0, os.getcwd())
sys.path.insert(0, str(Path(__file__).resolve().parent))

from omegaconf import OmegaConf  # noqa: E402

import tato_v9  # noqa: E402,F401  (instala o estado de 78 ao importar)
import treina_wla_v8 as V8  # noqa: E402  (v8: rivais, projetor descongelado; v7: lr por módulo, passo, validação)
import wla_v2  # noqa: E402

T = V8.T
_init_v8 = T.VLATrainer.init_checkpoint_and_lora

# RETOMAR um checkpoint do PRÓPRIO v9 (05/11: caiu a energia no passo 1984): ele já tem o projetor de 156 entradas,
# então o modelo (montado com 120) tem que crescer ANTES de carregar -- o load_state_dict erra com tamanho diferente
# mesmo com strict=False. Depois o init abaixo vê 156 e não mexe.
_CHAVE_PROJ = "qwen_vl_interface.model.robot_state_projector.net.0.weight"
_carrega_orig = T.VLATrainer.load_pretrained_backbones


def _carrega(model, checkpoint_path=None, reload_modules=None, remove_modules=None):
    if checkpoint_path and str(checkpoint_path).endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(checkpoint_path, "pt") as f:
            if _CHAVE_PROJ in f.keys() and f.get_slice(_CHAVE_PROJ).get_shape()[1] == 2 * tato_v9.DIM_NOVO:
                tato_v9.expande_projetor(model, 1.0)   # aleatório por enquanto: o checkpoint sobrescreve
    return _carrega_orig(model, checkpoint_path, reload_modules, remove_modules)


T.VLATrainer.load_pretrained_backbones = staticmethod(_carrega)


def init_checkpoint_and_lora(self):
    _init_v8(self)   # carrega o v7 (projetor de 120) + LoRA + projetor descongelado
    m = self.accelerator.unwrap_model(self.model) if hasattr(self, "accelerator") else self.model
    tato_v9.expande_projetor(m, float(self.config.trainer.get("v9", {}).get("ganho_pressao", 2.0)))
    try:   # a config salva com o checkpoint (servidor/validação montam o projetor com ela)
        self.config.framework.robot_state_projector.input_dim = 2 * tato_v9.DIM_NOVO
    except Exception as e:  # noqa: BLE001
        print(f"⚠️  não consegui gravar input_dim={2 * tato_v9.DIM_NOVO} na config: {e}", flush=True)


T.VLATrainer.init_checkpoint_and_lora = init_checkpoint_and_lora


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_yaml", required=True)
    args, resto = ap.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config_yaml), OmegaConf.from_dotlist(T.normalize_dotlist_args(resto)))
    v2 = cfg.trainer.get("v2", {}) or {}
    cont = (lambda x: OmegaConf.to_container(x, resolve=True) if x else None)   # noqa: E731
    wla_v2.FONTES.update(cont(v2.get("fontes", None)) or {})
    if v2.get("split"):
        wla_v2.instala_split(v2["split"], "treino")
    wla_v2.instala_balanceamento(float(v2.get("balanceia", 1.0)), cont(v2.get("frases", None)), None,
                                 float(v2.get("texto_vazio", 0.0)), None,
                                 cont(v2.get("aumento_imagem", None)), cont(v2.get("desliga_camera", None)))
    wla_v2.instala_pesos_acao(cont(v2.get("pesos", None)) or {})
    cfg = T.apply_config_compat(cfg)
    cfg.config_yaml = args.config_yaml
    T.main(cfg)
