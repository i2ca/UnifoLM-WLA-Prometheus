"""Monta os lotes fixos de validação ANTES do treino (um processo só). Dentro do treino só a GPU 0 os montaria, com barreiras
que a GPU 1 nunca alcança: trava até o NCCL derrubar (29/12).    python prepara_val.py CONFIG.yaml"""
import os, sys, time
from collections import Counter
from pathlib import Path
os.environ["WLA_TATO"] = "1"; sys.path[:0] = [os.getcwd(), str(Path(__file__).resolve().parent)]


def main():
    import treina_wla_v9, wla_v2      # noqa: F401 (instala o estado de 78)
    from omegaconf import OmegaConf
    v = OmegaConf.load(sys.argv[1]); d, v = v.datasets.vla_data.data_config_path, v.trainer.v2; t = time.time()
    wla_v2.instala_split(v.split, "treino"); wla_v2.instala_balanceamento(1.0, None, None, 0.0, None, None, None)
    L = wla_v2.lotes_validacao(d, int(v.val_lotes), int(v.val_lote), None, v.val_cache, leitores=16)
    print(f"VAL PRONTA {len(L)} lotes em {time.time() - t:.0f} s", dict(Counter(x for b in L for x in b["task"])), {k: tuple(x.shape) for k, x in L[0]["images"].items()}, flush=True)


if __name__ == "__main__":
    main()
