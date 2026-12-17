"""O v13a com ORDENS POR SEGUNDO x com a FRASE DO PASSO (16/11/2026), nos episódios de validação do café (cafe2 01/02/03).
Condições, no mesmo quadro e com o mesmo ruído:
  frase      a frase do passo (o que o robô recebe hoje)
  ordem_er1  a ordem do treino daquele segundo (rótulo do ER-1 + direção MEDIDA do futuro: o teto, privilegiada)
  ordem_geo  a ordem calculada só com o AGORA: alvo do passo (onde a caneca é pegada/solta) - mão atual -> direção
             (2 maiores componentes >= 2,5 cm, a regra do rótulo), dedos: perto do alvo -> fechar / soltar
  neutra     a frase neutra (referência: sem informação)
Métricas: erro do plano de 1 s da mão direita x demonstração (cm, média e fim), bootstrap por episódio.

    cd ~/DEV/unifolm-wla-lora && CUDA_VISIBLE_DEVICES=0 WLA_TATO=1 python .../valida_ordens.py \\
        --modelo playground/Checkpoints/prometheus_v13a:15000
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import testes_v12 as T  # noqa: E402

AQUI = Path(__file__).resolve().parent
RNG = np.random.default_rng(0)
NOME_ALVO = {"01": "the white mug", "02": "the coffee dripper", "03": "the X mark"}


def ic(v, ep, B=4000):
    eps = np.unique(ep)
    g = [v[ep == e] for e in eps]
    m = [np.concatenate([g[k] for k in RNG.integers(0, len(eps), len(eps))]).mean() for _ in range(B)]
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ordem_geo(passo, mao, alvo, segura):
    d = (alvo - mao) * 100
    comp = sorted(((abs(v), (mais if v > 0 else menos)) for v, mais, menos in
                   ((d[0], "forward", "back"), (d[1], "left", "right"), (d[2], "up", "down")) if abs(v) >= 2.5), reverse=True)
    dirs = " and ".join(w for _, w in comp[:2])
    nome = NOME_ALVO[passo]
    perto = np.linalg.norm(d) < 5.0
    if passo == "01" and not segura and perto:
        return f"Close the fingers to grasp {nome}."
    if passo in ("02", "03") and segura and perto:
        return f"Open the fingers to release it at {nome}."
    if not dirs:
        return "Hold it still." if segura else f"Hold still near {nome}."
    return f"Carry it {dirs} toward {nome}." if segura else f"Move the right hand {dirs} toward {nome}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--dados", default=str(AQUI / "dados_prometheus_cafe2.yaml"))
    ap.add_argument("--split", default="/data/mrwlker/wla_cafe2/split.json")
    ap.add_argument("--rotulos", default="/data/mrwlker/wla_er1/rotulos")
    ap.add_argument("--base", default="playground/Pretrained_models/UnifoLM-WLA-1.0-Base/checkpoints/model.safetensors")
    ap.add_argument("--saida", default="/data/mrwlker/testes_v13/ordens.json")
    a = ap.parse_args()
    import wla_v2
    from unifolm_wla.dataloader.multi_source_dataset.dataloader import create_training_dataloader
    from valida_wla import carrega
    split = json.load(open(a.split))
    _, ds = create_training_dataloader(a.dados, batch_size=1, num_workers=0, pin_memory=False, shuffle=False)
    grupos = list(ds.datasets) if hasattr(ds, "datasets") else [ds]
    desloc = [0] + list(ds.cumulative_sizes[:-1]) if hasattr(ds, "cumulative_sizes") else [0]
    rot = {}
    for f in glob.glob(f"{a.rotulos}/*Cafe2_0[123]*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            rot[(r["dataset"], int(r["episodio"]), int(r["quadro"]))] = r["instrucao"]
    S, alvos = [], {}
    for g, off in zip(grupos, desloc):
        cum = np.array(g._cum_lengths)
        for k, (td, d) in enumerate(zip(g._task_dirs, g._datasets)):
            nome = Path(td).name
            if nome not in split:
                continue
            t = d.hf_dataset.data
            ep = t.column("episode_index").to_numpy()
            fq = t.column("frame_index").to_numpy()
            pose = np.asarray(t.column(T.CHAVE_POSE).to_pylist(), float)
            dedos = np.asarray(t.column("observation.state.right_fig6d").to_pylist(), float).mean(1)
            # alvo do passo: 01 = onde os dedos FECHAM (pega); 02/03 = onde ABREM (solta) — média dos episódios de treino
            pts = []
            for e in split[nome]["treino"]:
                lc = np.where(ep == e)[0]
                if not len(lc):
                    continue
                meio = (dedos[lc].max() + dedos[lc].min()) / 2
                if "_01_" in nome:
                    ks = next((i for i in range(len(lc)) if dedos[lc[i]] > meio), None)
                else:
                    ks = next((i for i in range(int(0.3 * len(lc)), len(lc)) if dedos[lc[i]] < meio), None)
                if ks is not None:
                    pts.append(pose[lc[ks], :3])
            alvos[nome] = np.mean(pts, 0)
            for e in split[nome]["val"]:
                for i in np.where(ep == e)[0]:
                    chave = (nome, int(e), int(fq[i]))
                    if chave in rot:
                        S.append((off + (cum[k - 1] if k > 0 else 0) + int(i), pose[i], nome, int(e), rot[chave],
                                  bool(dedos[i] > 0.17)))
    I = [ds[int(s[0])] for s in S]
    print(f"{len(S)} quadros rotulados de {len({(s[2], s[3]) for s in S})} episódios", flush=True)
    run, passo = a.modelo.rsplit(":", 1)
    m = carrega(a.base, Path(run), passo)
    frases = wla_v2.frases_do_run(Path(run))
    conds = {
        "frase": [frases.get(it["task"], it["task"]) for it in I],
        "ordem_er1": [s[4] for s in S],
        "ordem_geo": [ordem_geo(s[2].split("_")[3] if False else ("01" if "_01_" in s[2] else "02" if "_02_" in s[2] else "03"),
                                s[1][:3], alvos[s[2]], s[5]) for s in S],
        "neutra": [T.NEUTRA] * len(S),
    }
    print("exemplos:", [(c, conds[c][len(S) // 3]) for c in conds], flush=True)
    D = None
    res = {}
    for c, ts in conds.items():
        P = T.prediz(m, T.com_tarefa(I, ts), 8, 5000)
        H = P.shape[1]
        X = np.stack([T.caminho(P[i], I[i], S[i][1]) for i in range(len(S))])
        if D is None:
            D = np.stack([T.caminho(T.arr(it["action"])[-H:], it, s[1]) for it, s in zip(I, S)])
        em = np.linalg.norm(X - D, axis=-1).mean(-1) * 100
        ef = np.linalg.norm(X[:, -1] - D[:, -1], axis=-1) * 100
        res[c] = {}
        for p in ("01", "02", "03", "tudo"):
            k = np.array([p == "tudo" or f"_{p}_" in s[2] for s in S])
            ep = np.array([f"{s[2]}#{s[3]}" for s, kk in zip(S, k) if kk])
            res[c][p] = {"erro_cm": ic(em[k], ep), "fim_cm": ic(ef[k], ep), "n": int(k.sum())}
        print(f"{c:10s} " + " | ".join(f"{p}: {res[c][p]['erro_cm'][0]:.2f} (fim {res[c][p]['fim_cm'][0]:.2f})"
                                       for p in ("01", "02", "03", "tudo")), flush=True)
    json.dump(res, open(a.saida, "w"), indent=1)
    print("✅", a.saida)


if __name__ == "__main__":
    main()
