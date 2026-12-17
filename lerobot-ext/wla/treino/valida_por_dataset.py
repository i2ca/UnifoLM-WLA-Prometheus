"""Erro da mão por DATASET (16/11/2026): mesa nova (cafe2) x mesas antigas, nos episódios de VALIDAÇÃO de cada um.
Para cada quadro (9 por episódio, 5-85%): o plano de 1 s da mão direita x a demonstração (cm, média dos 30 passos e
no fim), e a referência "ficar parado" (a mão onde está). Bootstrap por episódio para o IC.

    cd ~/DEV/unifolm-wla-lora && CUDA_VISIBLE_DEVICES=0 WLA_TATO=1 python .../valida_por_dataset.py \\
        --modelos playground/Checkpoints/prometheus_v13a:15000 playground/Checkpoints/prometheus_v13n:15000
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import testes_v12 as T  # noqa: E402

AQUI = Path(__file__).resolve().parent
RNG = np.random.default_rng(0)


def ic(v, ep, B=4000):
    eps = np.unique(ep)
    g = [v[ep == e] for e in eps]
    m = [np.concatenate([g[k] for k in RNG.integers(0, len(eps), len(eps))]).mean() for _ in range(B)]
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", required=True)
    ap.add_argument("--dados", default=str(AQUI / "dados_prometheus_v13.yaml"))
    ap.add_argument("--split", default="/data/mrwlker/wla_v13/split.json")
    ap.add_argument("--base", default="playground/Pretrained_models/UnifoLM-WLA-1.0-Base/checkpoints/model.safetensors")
    ap.add_argument("--saida", default="/data/mrwlker/testes_v13/por_dataset.json")
    a = ap.parse_args()
    import wla_v2
    from unifolm_wla.dataloader.multi_source_dataset.dataloader import create_training_dataloader
    from valida_wla import carrega
    split = json.load(open(a.split))
    _, ds = create_training_dataloader(a.dados, batch_size=1, num_workers=0, pin_memory=False, shuffle=False)
    # vários grupos (Cafe2, V9, V7, Medido) = ConcatDataset: amostra cada grupo e soma o deslocamento do índice
    grupos = list(ds.datasets) if hasattr(ds, "datasets") else [ds]
    desloc = [0] + list(ds.cumulative_sizes[:-1]) if hasattr(ds, "cumulative_sizes") else [0]
    S = []
    for g, off in zip(grupos, desloc):
        nomes = [Path(td).name for td in g._task_dirs]
        Sg, _ = T.amostras(g, set(nomes) & set(split), split, np.linspace(0.05, 0.85, 9))
        S += [(s[0] + off,) + tuple(s[1:]) for s in Sg]
    I = [ds[int(s[0])] for s in S]
    print(f"{len(S)} quadros de {len({(s[2], s[3]) for s in S})} episódios em {len({s[2] for s in S})} datasets", flush=True)
    res = json.load(open(a.saida)) if Path(a.saida).exists() else {}
    for mod in a.modelos:
        run, passo = mod.rsplit(":", 1)
        nome = f"{Path(run).name}@{passo}"
        m = carrega(a.base, Path(run), passo)
        frases = wla_v2.frases_do_run(Path(run))
        neutro = Path(run).name.endswith(("v12n", "v13n"))
        F = (lambda t: T.NEUTRA) if neutro else (lambda t: frases.get(t, t))  # noqa: E731
        P = T.prediz(m, T.com_tarefa(I, [F(it["task"]) for it in I]), 8, 3000)
        H = P.shape[1]
        X = np.stack([T.caminho(P[i], I[i], S[i][1]) for i in range(len(S))])
        D = np.stack([T.caminho(T.arr(it["action"])[-H:], it, s[1]) for it, s in zip(I, S)])
        e_mean = np.linalg.norm(X - D, axis=-1).mean(-1) * 100
        e_fim = np.linalg.norm(X[:, -1] - D[:, -1], axis=-1) * 100
        p0 = np.array([s[1][:3] for s in S])
        e_parado = np.linalg.norm(D - p0[:, None], axis=-1).mean(-1) * 100
        r = res.setdefault(nome, {})
        print(f"\n=== {nome} ===\n{'dataset':42s} {'erro (cm)':>18s} {'fim (cm)':>9s} {'parado':>7s}", flush=True)
        for d in sorted({s[2] for s in S}):
            k = np.array([s[2] == d for s in S])
            ep = np.array([s[3] for s, kk in zip(S, k) if kk])
            em = ic(e_mean[k], ep)
            r[d] = {"erro_cm": em, "fim_cm": float(e_fim[k].mean()), "parado_cm": float(e_parado[k].mean()), "n": int(k.sum())}
            print(f"{d[:42]:42s} {em[0]:5.2f} [{em[1]:.2f}, {em[2]:.2f}] {e_fim[k].mean():9.2f} {e_parado[k].mean():7.2f}", flush=True)
        json.dump(res, open(a.saida, "w"), indent=1)
        del m
    print("✅", a.saida)


if __name__ == "__main__":
    main()
