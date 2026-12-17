"""v9 (04/11): o TATO da Dex3 entra no ESTADO do WLA, por cima do código da Unitree sem editá-lo (monkeypatch).

O estado unificado da Unitree tem 60 posições (+ 60 de máscara = 120 na entrada do robot_state_projector, que vira o
token <|robot_state|> do VLM; o DiT do v7/v8 não usa estado). Aqui ele vira 78:

    [0:60]   o de sempre
    [60:69]  left_pressure   (9 almofadas, observation.state.left_pressure do converte_dataset_dex3_wla.py)
    [69:78]  right_pressure

A pressão chega do conversor em "milhares de unidades acima do repouso" por almofada (0 a ~8 numa pegada firme; batidas
passam de 30). Não há estatística da Unitree para ela, então a escala é fixa: p / ESCALA, cortada em [0, TETO].

Os processos leitores do DataLoader nascem com spawn e NÃO herdam monkeypatch de classe; por isso este módulo é
importado pelo wla_v2 (que eles importam ao desempacotar o Balanceado) quando WLA_TATO=1 está no ambiente.
"""
import os

import numpy as np

ESCALA = 3.0      # ~1 numa pegada típica (6-8 mil -> 2-2,7)
TETO = 3.0        # as batidas de 30-50 mil no instante do contato não dominam
N_ALMOFADAS = 9
DIM_ANTIGO = 60
DIM_NOVO = DIM_ANTIGO + 2 * N_ALMOFADAS
_instalado = False


def instala():
    global _instalado
    if _instalado:
        return
    _instalado = True
    from dataclasses import dataclass, make_dataclass, field
    from typing import Optional

    from unifolm_wla.dataloader.multi_source_dataset import action_mapping as AM
    from unifolm_wla.dataloader.multi_source_dataset import config as C
    from unifolm_wla.dataloader.multi_source_dataset import single_source_dataset as SSD

    # 1) layout: 60 -> 78 (map_state e _build_state_norm_vectors leem STATE_DIM/STATE_SLICES do módulo na hora)
    AM.STATE_DIM = DIM_NOVO
    AM.STATE_SLICES = dict(AM.STATE_SLICES)
    AM.STATE_SLICES["left_pressure"] = slice(DIM_ANTIGO, DIM_ANTIGO + N_ALMOFADAS)
    AM.STATE_SLICES["right_pressure"] = slice(DIM_ANTIGO + N_ALMOFADAS, DIM_NOVO)

    # 2) as chaves novas no state_keys do yaml (o _from_dict passa tudo como argumento do dataclass)
    if "left_pressure" not in C.StateKeysConfig.__dataclass_fields__:
        Novo = make_dataclass("StateKeysConfig", [("left_pressure", Optional[str], field(default=None)),
                                                  ("right_pressure", Optional[str], field(default=None))],
                              bases=(C.StateKeysConfig,))
        Novo.__module__ = C.__name__
        C.StateKeysConfig = Novo

    # 3) map_state: o original já cria o vetor com 78 (lê AM.STATE_DIM); aqui só se preenche a pressão
    _orig = AM.map_state

    def map_state(config, state_dict):
        unified, mask = _orig(config, state_dict)
        for lado in ("left", "right"):
            v = state_dict.get(f"{lado}_pressure")
            if v is None:
                continue
            v = np.clip(np.asarray(v, np.float32).reshape(-1)[:N_ALMOFADAS] / ESCALA, 0.0, TETO)
            sl = AM.STATE_SLICES[f"{lado}_pressure"]
            unified[sl.start:sl.start + len(v)] = v
            mask[sl] = True
        return unified, mask

    AM.map_state = map_state
    SSD.map_state = map_state   # o single_source_dataset importou o nome direto
    print(f"🖐️  tato_v9: estado {DIM_ANTIGO} -> {DIM_NOVO} (pressão /{ESCALA}, teto {TETO})", flush=True)


def expande_projetor(model, ganho=2.0):
    """robot_state_projector.net[0]: Linear(120, H) -> Linear(156, H). A entrada é [estado(78) ⊕ máscara(78)]:
    as colunas antigas vão para o lugar delas (estado 0:60, máscara 78:138) e as da pressão (60:78 e 138:156)
    nascem aleatórias com `ganho` x o desvio das colunas antigas -- é por onde a pressão "grita" mais no começo."""
    import torch
    proj = model.qwen_vl_interface.model.robot_state_projector
    velho = proj.net[0]
    if velho.in_features == 2 * DIM_NOVO:
        return proj
    assert velho.in_features == 2 * DIM_ANTIGO, velho.in_features
    novo = torch.nn.Linear(2 * DIM_NOVO, velho.out_features, bias=velho.bias is not None,
                           device=velho.weight.device, dtype=velho.weight.dtype)
    with torch.no_grad():
        W = velho.weight
        std = float(W.float().std()) * ganho
        novo.weight.normal_(0.0, std)
        novo.weight[:, 0:DIM_ANTIGO] = W[:, 0:DIM_ANTIGO]
        novo.weight[:, DIM_NOVO:DIM_NOVO + DIM_ANTIGO] = W[:, DIM_ANTIGO:2 * DIM_ANTIGO]
        if velho.bias is not None:
            novo.bias.copy_(velho.bias)
    novo.weight.requires_grad = True
    if novo.bias is not None:
        novo.bias.requires_grad = True
    proj.net[0] = novo
    try:
        model.qwen_vl_interface.model.config.robot_state_dim = 2 * DIM_NOVO
    except Exception:  # noqa: BLE001
        pass
    print(f"🖐️  tato_v9: projetor {2 * DIM_ANTIGO} -> {2 * DIM_NOVO} entradas (colunas da pressão: desvio {std:.4f})",
          flush=True)
    return proj


if os.environ.get("WLA_TATO") == "1":
    instala()
