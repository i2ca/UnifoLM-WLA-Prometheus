"""Estatística dos testes do v13 para o artigo (16/11/2026): intervalos de confiança por BOOTSTRAP POR EPISÓDIO
(os 17 quadros de um episódio não são independentes) e testes PAREADOS por troca de sinal no nível do episódio
(exatos: 2^10 combinações para 10 episódios). Lê os .npz de testes_v12.py (planos de 1 s por quadro) e refaz as
amostras com a MESMA função do teste (posição inicial da mão, alvos, episódio de cada quadro).

    cd ~/DEV/unifolm-wla-lora && python ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino/estatisticas_v13.py \\
        --dados .../dados_prometheus_cafe2.yaml --modelos prometheus_v13a@15000 prometheus_v13n@15000 ...
Saída: /data/mrwlker/testes_v13/estatisticas.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
B = 10000
RNG = np.random.default_rng(0)


def amostras_do_teste(dados, split_arq, fracs_ini, n_fracs):
    import testes_v12 as T
    from unifolm_wla.dataloader.multi_source_dataset.dataloader import create_training_dataloader
    split = json.load(open(split_arq))
    _, ds = create_training_dataloader(dados, batch_size=1, num_workers=0, pin_memory=False, shuffle=False)
    nomes = sorted(split)
    d02 = next(n for n in nomes if "_02_" in n)
    d03 = next(n for n in nomes if "_03_" in n)
    S, alvos = T.amostras(ds, {d02, d03}, split, np.linspace(fracs_ini, 0.85, n_fracs))
    return S, alvos, d02, d03


def por_quadro(X, S, alvos, d02, d03):
    """-> (vai_certo, vai_rival) por quadro, a regra do testes_v12.py (qual alvo o fim do plano aproxima mais)."""
    certo, rival = [], []
    for i, s in enumerate(S):
        At, Ar = alvos[s[2]], alvos[d03 if s[2] == d02 else d02]
        p0, e = s[1][:3], X[i, -1]
        gt = np.linalg.norm(p0 - At) - np.linalg.norm(e - At)
        gr = np.linalg.norm(p0 - Ar) - np.linalg.norm(e - Ar)
        certo.append(gt > gr)
        rival.append(gr > gt)
    return np.array(certo, float), np.array(rival, float)


def erro(X, dem):
    return np.linalg.norm(X - dem, axis=-1).mean(-1) * 100        # cm, média dos 30 passos do plano


def boot_ic(v, ep):
    """IC 95% (percentil) da média de v reamostrando EPISÓDIOS com reposição."""
    eps = np.unique(ep)
    grupos = [v[ep == e] for e in eps]
    medias = []
    for _ in range(B):
        esc = RNG.integers(0, len(eps), len(eps))
        medias.append(np.concatenate([grupos[k] for k in esc]).mean())
    return float(np.mean(v)), float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))


def sinal_exato(d, ep):
    """Teste pareado exato por troca de sinal no nível do episódio: H0 = a diferença média por episódio é simétrica
    em torno de 0. -> p bicaudal."""
    m = np.array([d[ep == e].mean() for e in np.unique(ep)])
    obs = abs(m.mean())
    tot = [abs((m * np.array(s)).mean()) >= obs - 1e-12 for s in itertools.product((1, -1), repeat=len(m))]
    return float(np.mean(tot))


def binom_ic(k, n):
    """Clopper-Pearson 95%."""
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", required=True)
    ap.add_argument("--split", default="/data/mrwlker/wla_cafe2/split.json")
    ap.add_argument("--testes", default="/data/mrwlker/testes_v13")
    ap.add_argument("--q0", default="/data/mrwlker/testes_v13_q0")
    ap.add_argument("--modelos", nargs="+", required=True)
    ap.add_argument("--par", nargs=2, default=None, help="com_frase sem_frase para os testes pareados")
    a = ap.parse_args()
    S, alvos, d02, d03 = amostras_do_teste(a.dados, a.split, 0.05, 17)
    ep = np.array([f"{s[2]}#{s[3]}" for s in S])
    S0, alvos0, _, _ = amostras_do_teste(a.dados, a.split, 0.0, 1)
    out = {"n_quadros": len(S), "n_episodios": int(len(np.unique(ep))), "B": B}
    E = {}
    for mod in a.modelos:
        f = Path(a.testes) / f"troca_{mod}.npz"
        if not f.exists():
            print("falta", f)
            continue
        z = np.load(f, allow_pickle=True)
        dem = z["demo"]
        r = {}
        for c in [k for k in ("certa", "trocada", "neutra", "vazia") if k in z.files]:
            vc, vr = por_quadro(z[c], S, alvos, d02, d03)
            er = erro(z[c], dem)
            E[(mod, c)] = er
            r[c] = {"vai_certo": boot_ic(vc * 100, ep), "vai_rival": boot_ic(vr * 100, ep), "erro_cm": boot_ic(er, ep)}
        if "certa" in z.files:
            sep = np.linalg.norm(z["certa"][:, -1] - z["trocada"][:, -1], axis=-1) * 100
            r["separa_cm"] = boot_ic(sep, ep)
            _, vr = por_quadro(z["trocada"], S, alvos, d02, d03)
            vc, _ = por_quadro(z["certa"], S, alvos, d02, d03)
            # a frase muda o destino? (vai certo com a certa) - (vai certo com a trocada), pareado por quadro
            vct, _ = por_quadro(z["trocada"], S, alvos, d02, d03)
            r["efeito_frase_pp"] = boot_ic((vc - vct) * 100, ep)
            r["efeito_frase_p"] = sinal_exato(vc - vct, ep)
            r["segue_trocada_vs_acaso_p"] = sinal_exato(vr - 0.5, ep)
        q = Path(a.q0) / f"troca_{mod}.npz"
        if q.exists():
            z0 = np.load(q, allow_pickle=True)
            r["quadro0"] = {}
            for c in [k for k in ("certa", "trocada", "neutra") if k in z0.files]:
                vc, vr = por_quadro(z0[c], S0, alvos0, d02, d03)
                k = int(vr.sum() if c == "trocada" else vc.sum())
                r["quadro0"][c] = {"k": k, "n": len(S0), "ic95": binom_ic(k, len(S0)),
                                   "medida": "vai ao rival" if c == "trocada" else "vai ao certo"}
        out[mod] = r
        print(mod, json.dumps(r, ensure_ascii=False)[:600], flush=True)
    if a.par:
        ca, cn = a.par
        if (ca, "certa") in E and (cn, "neutra") in E:
            d = E[(ca, "certa")] - E[(cn, "neutra")]
            out["pareado_erro"] = {"com_frase": ca, "sem_frase": cn, "dif_cm": boot_ic(d, ep), "p": sinal_exato(d, ep)}
            print("pareado", out["pareado_erro"], flush=True)
    json.dump(out, open(Path(a.testes) / "estatisticas.json", "w"), ensure_ascii=False, indent=1)
    print("✅", Path(a.testes) / "estatisticas.json")


if __name__ == "__main__":
    main()
