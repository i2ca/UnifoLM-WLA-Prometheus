#!/usr/bin/env python
"""TESTES DO v12 (14/11/2026) nos episódios de VALIDAÇÃO do cafe2 (o treino não viu), mesmo ruído do fluxo em todas
as condições de um mesmo quadro.

  troca  (o teste do artigo A) — só cafe2_02 (caneca -> coador) e cafe2_03 (caneca -> X): COMEÇAM IGUAIS, só a frase
         diz o destino. Para cada quadro (fração 5..85% do episódio) e cada frase:
           certa | trocada (02<->03) | neutra (a do v12n) | vazia
         mede: erro da mão dir. vs a demonstração (cm), e se o 1 s planejado ANDA MAIS PARA O ALVO DA FRASE que para o
         outro alvo (alvo = posição da mão onde a caneca é SOLTA, média dos episódios da tarefa; referencial da base).
           vai_certo_%   em quantos quadros a mão se aproxima mais do alvo da tarefa verdadeira que do rival
           segue_frase_% com a frase TROCADA, em quantos ela vai mais para o alvo RIVAL (= obedece a frase errada)
           separa_cm     distância entre o fim do plano com a frase certa e com a trocada
  tato   — todos os episódios de validação (01, 02, 03): pressão de verdade x pressão zerada (como a mão solta);
           |Δ fim da mão| cm, |Δ dedos|, e o erro vs a demonstração nas duas, separado em COM contato / SEM contato.

    cd ~/DEV/unifolm-wla-lora && CUDA_VISIBLE_DEVICES=2 WLA_TATO=1 python .../testes_v12.py \\
        --modelos playground/Checkpoints/prometheus_v12a:2000 playground/Checkpoints/prometheus_v12a:4000 \\
                  playground/Checkpoints/prometheus_v12n:4000 --saida /data/mrwlker/testes_v12
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ["WLA_TATO"] = "1"
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, os.getcwd())
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import tato_v9  # noqa: E402,F401  (estado 78)

NEUTRA = "Follow the command of the high-level controller."
CHAVE_POSE = "observation.state.right_ee_pose_gripper_base"


def amostras(ds, nomes, split, fracs):
    """[(índice no ds, linha hf, tarefa_dir, episódio, fração, fim_da_mão)] dos episódios de validação."""
    cum = np.array(ds._cum_lengths)
    out, alvos = [], {}
    for k, (td, d) in enumerate(zip(ds._task_dirs, ds._datasets)):
        nome = Path(td).name
        if nome not in nomes:
            continue
        t = d.hf_dataset.data
        ep = t.column("episode_index").to_numpy()
        pose = np.asarray(t.column(CHAVE_POSE).to_pylist(), float)
        dedos = np.asarray(t.column("observation.state.right_fig6d").to_pylist(), float).mean(1)
        fins = []   # alvo = onde a caneca é SOLTA (1º quadro após 30% com os dedos abrindo); o último quadro é o repouso
        for e in np.unique(ep):
            lc = np.where(ep == e)[0]
            meio = (dedos[lc].max() + dedos[lc].min()) / 2
            ks = next((i for i in range(int(0.3 * len(lc)), len(lc)) if dedos[lc[i]] < meio), int(0.6 * len(lc)))
            fins.append(pose[lc[ks], :3])
        alvos[nome] = np.mean(fins, 0)
        for e in split[nome]["val"]:
            locs = np.where(ep == e)[0]
            if len(locs) == 0:
                continue
            for f in fracs:
                loc = int(locs[int(f * (len(locs) - 1))])
                out.append(((cum[k - 1] if k > 0 else 0) + loc, pose[loc], nome, int(e), float(f),
                            pose[locs[-1], :3]))
    return out, alvos


def arr(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def caminho(P, item, pose):
    """ação normalizada (H, D) -> caminho da mão direita (H, 3) no referencial da base."""
    from unifolm_wla.dataloader.multi_source_dataset.action_mapping import SLICES
    sx = SLICES["right_xyz_rotvec"]
    xyz = slice(sx.start, sx.start + 3)
    esc, off = arr(item["action_norm_scale"]).reshape(-1), arr(item["action_norm_offset"]).reshape(-1)
    rel = P[:, xyz] * esc[xyz] + off[xyz]
    R = Rotation.from_euler("xyz", pose[3:]).as_matrix()
    return pose[:3][None] + rel @ R.T


def prediz(m, itens, lote, semente):
    from unifolm_wla.dataloader.multi_source_dataset.dataloader import collate_fn
    out = []
    for i in range(0, len(itens), lote):
        torch.manual_seed(semente + i)
        with torch.no_grad():
            out.append(m.predict_action(examples=collate_fn(itens[i:i + lote]))["normalized_actions"])
    return np.concatenate(out, 0)


def com_tarefa(itens, tarefas):
    return [dict(it, task=t) for it, t in zip(itens, tarefas)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", nargs="+", required=True, help="run:passo")
    ap.add_argument("--dados", default="unifolm_wla/dataloader/multi_source_dataset/configs/dados_prometheus_cafe2.yaml")
    ap.add_argument("--split", default="/data/mrwlker/wla_cafe2/split.json")
    ap.add_argument("--base", default="playground/Pretrained_models/UnifoLM-WLA-1.0-Base/checkpoints/model.safetensors")
    ap.add_argument("--fracs", type=int, default=17, help="quadros por episódio, de 5%% a 85%%")
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--testes", nargs="+", default=["troca", "tato"])
    ap.add_argument("--saida", required=True)
    a = ap.parse_args()
    import wla_v2
    from unifolm_wla.dataloader.multi_source_dataset.action_mapping import SLICES, STATE_SLICES  # noqa: F401
    from unifolm_wla.dataloader.multi_source_dataset import action_mapping as AM
    from unifolm_wla.dataloader.multi_source_dataset.dataloader import create_training_dataloader
    from valida_wla import carrega

    split = json.load(open(a.split))
    _, ds = create_training_dataloader(a.dados, batch_size=1, num_workers=0, pin_memory=False, shuffle=False)
    nomes = sorted(split)
    d02 = next(n for n in nomes if "_02_" in n)
    d03 = next((n for n in nomes if "_03_" in n), d02)
    fracs = np.linspace(0.05, 0.85, a.fracs)
    S_troca, alvos = amostras(ds, {d02, d03}, split, fracs)
    S_tato, _ = amostras(ds, set(nomes), split, fracs) if "tato" in a.testes else ([], {})
    cache = {}

    def itens_de(S):
        out = []
        for s in S:
            if s[0] not in cache:
                cache[s[0]] = ds[int(s[0])]
            out.append(cache[s[0]])
        return out

    I_troca, I_tato = itens_de(S_troca), itens_de(S_tato)
    tarefa_ds = {n: next(it["task"] for it, s in zip(I_troca + I_tato, S_troca + S_tato) if s[2] == n)
                 for n in {s[2] for s in S_troca + S_tato}}
    print(f"troca: {len(S_troca)} quadros (val de {d02}, {d03}) | tato: {len(S_tato)} quadros | tarefas {tarefa_ds}\n"
          f"alvos (base, m): " + " | ".join(f"{n[-14:]} {np.round(v, 3)}" for n, v in alvos.items()), flush=True)
    sd = SLICES["right_fig6d"]
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    res = json.load(open(saida / "resultados.json")) if (saida / "resultados.json").exists() else {}

    for mod in a.modelos:
        run, passo = mod.rsplit(":", 1)
        nome_mod = f"{Path(run).name}@{passo}"
        neutro = "v12n" in Path(run).name
        m = carrega(a.base, Path(run), passo)
        frases = wla_v2.frases_do_run(Path(run))
        F = (lambda t: NEUTRA) if neutro else (lambda t: frases.get(t, t))   # noqa: E731
        r = res.setdefault(nome_mod, {})

        if "troca" in a.testes:
            certa = [F(tarefa_ds[s[2]]) for s in S_troca]
            rival = [F(tarefa_ds[d03 if s[2] == d02 else d02]) for s in S_troca]
            conds = {"certa": certa, "trocada": rival, "neutra": [NEUTRA] * len(S_troca), "vazia": [""] * len(S_troca)}
            if neutro:
                conds = {"neutra": conds["neutra"], "frase_do_passo": [frases.get(tarefa_ds[s[2]], tarefa_ds[s[2]])
                                                                        for s in S_troca]}
            C = {}
            for c, ts in conds.items():
                P = prediz(m, com_tarefa(I_troca, ts), a.lote, 1000)
                C[c] = np.stack([caminho(P[i], I_troca[i], S_troca[i][1]) for i in range(len(S_troca))])
            # a demonstração: o caminho de verdade (a ação do dataset, as mesmas contas)
            H = next(iter(C.values())).shape[1]
            dem = np.stack([caminho(arr(it["action"])[-H:], it, s[1]) for it, s in zip(I_troca, S_troca)])
            # 02 e 03 só se separam depois de ~20%: a saída é a parte AMBÍGUA (só a frase sabe), o resto a imagem já entrega
            fases = {"saida_5-20%": (0, 0.21), "indo_25-55%": (0.21, 0.56), "soltando_60-85%": (0.56, 1.01),
                     "tudo": (0, 1.01)}
            out = {}
            for fn, (f0, f1) in fases.items():
                sel = [i for i, s in enumerate(S_troca) if f0 <= s[4] < f1]
                o = {"quadros": len(sel)}
                for c, X in C.items():
                    erro, certo, rivl = [], [], []
                    for i in sel:
                        s = S_troca[i]
                        At = alvos[s[2]]
                        Ar = alvos[d03 if s[2] == d02 else d02]
                        p0, e = s[1][:3], X[i, -1]
                        ganho_t = np.linalg.norm(p0 - At) - np.linalg.norm(e - At)
                        ganho_r = np.linalg.norm(p0 - Ar) - np.linalg.norm(e - Ar)
                        erro.append(np.linalg.norm(X[i] - dem[i], axis=-1).mean() * 100)
                        certo.append(ganho_t > ganho_r)
                        rivl.append(ganho_r > ganho_t)
                    o[c] = {"erro_cm": round(float(np.mean(erro)), 3), "fim_erro_cm": round(float(np.mean(
                        [np.linalg.norm(X[i, -1] - dem[i, -1]) * 100 for i in sel])), 3),
                        "vai_alvo_certo_%": round(100 * float(np.mean(certo)), 1),
                        "vai_alvo_rival_%": round(100 * float(np.mean(rivl)), 1)}
                if "certa" in C:
                    o["separa_cm"] = round(float(np.mean([np.linalg.norm(C["certa"][i, -1] - C["trocada"][i, -1]) * 100
                                                          for i in sel])), 3)
                    o["lingua_razao"] = round(float(np.median([o_ for o_ in [
                        np.linalg.norm(C["trocada"][i] - dem[i], axis=-1).mean() /
                        max(np.linalg.norm(C["certa"][i] - dem[i], axis=-1).mean(), 1e-4) for i in sel]])), 3)
                dem_c = [np.linalg.norm(S_troca[i][1][:3] - alvos[S_troca[i][2]]) -
                         np.linalg.norm(dem[i, -1] - alvos[S_troca[i][2]]) >
                         np.linalg.norm(S_troca[i][1][:3] - alvos[d03 if S_troca[i][2] == d02 else d02]) -
                         np.linalg.norm(dem[i, -1] - alvos[d03 if S_troca[i][2] == d02 else d02]) for i in sel]
                o["demonstracao_vai_certo_%"] = round(100 * float(np.mean(dem_c)), 1)   # teto do teste
                out[fn] = o
            r["troca"] = out
            print(f"\n=== {nome_mod} · TROCA 02/03 ===", flush=True)
            for fn, o in out.items():
                print(f"  {fn:14s} n={o['quadros']:3d} | demo vai certo {o['demonstracao_vai_certo_%']}%"
                      + (f" | separa {o['separa_cm']} cm | razão {o['lingua_razao']}" if "separa_cm" in o else ""),
                      flush=True)
                for c in conds:
                    print(f"      {c:15s} erro {o[c]['erro_cm']:6.2f} cm | fim {o[c]['fim_erro_cm']:6.2f} | "
                          f"vai p/ alvo certo {o[c]['vai_alvo_certo_%']:5.1f}% | p/ rival {o[c]['vai_alvo_rival_%']:5.1f}%",
                          flush=True)
            np.savez_compressed(saida / f"troca_{nome_mod}.npz", demo=dem, **C,
                                frac=[s[4] for s in S_troca], tarefa=[s[2] for s in S_troca])

        if "tato" in a.testes:
            ts = [F(it["task"]) for it in I_tato]
            P1 = prediz(m, com_tarefa(I_tato, ts), a.lote, 2000)
            sem = []
            pres = []
            for it in I_tato:
                st = torch.as_tensor(it["state"]).clone()
                v = 0.0
                for lado in ("left", "right"):
                    sl = AM.STATE_SLICES[f"{lado}_pressure"]
                    v += float(st[..., sl].abs().sum())
                    st[..., sl] = 0.0
                pres.append(v)
                sem.append(dict(it, state=st))
            P0 = prediz(m, com_tarefa(sem, ts), a.lote, 2000)
            H = P1.shape[1]
            c1 = np.stack([caminho(P1[i], I_tato[i], S_tato[i][1]) for i in range(len(S_tato))])
            c0 = np.stack([caminho(P0[i], I_tato[i], S_tato[i][1]) for i in range(len(S_tato))])
            dem = np.stack([caminho(arr(it["action"])[-H:], it, s[1]) for it, s in zip(I_tato, S_tato)])
            pres = np.array(pres)
            out = {}
            for gn, sel in (("com_contato", pres > 0.3), ("sem_contato", pres <= 0.3), ("tudo", pres >= 0)):
                if not sel.any():
                    continue
                idx = np.nonzero(sel)[0]
                out[gn] = {"quadros": int(len(idx)), "pressao_media": round(float(pres[idx].mean()), 3),
                           "delta_mao_cm": round(float(np.linalg.norm(c1[idx] - c0[idx], axis=-1).mean() * 100), 3),
                           "delta_fim_cm": round(float(np.linalg.norm(c1[idx, -1] - c0[idx, -1], axis=-1).mean() * 100), 3),
                           "delta_dedos": round(float(np.abs(P1[idx][:, :, sd] - P0[idx][:, :, sd]).mean()), 4),
                           "erro_com_tato_cm": round(float(np.linalg.norm(c1[idx] - dem[idx], axis=-1).mean() * 100), 3),
                           "erro_sem_tato_cm": round(float(np.linalg.norm(c0[idx] - dem[idx], axis=-1).mean() * 100), 3)}
            r["tato"] = out
            print(f"\n=== {nome_mod} · TATO (pressão real x zerada) ===", flush=True)
            for gn, o in out.items():
                print(f"  {gn:12s} " + " | ".join(f"{k} {v}" for k, v in o.items()), flush=True)
        json.dump(res, open(saida / "resultados.json", "w"), indent=1, ensure_ascii=False)
        del m
        torch.cuda.empty_cache()
    print(f"\n✅ {saida / 'resultados.json'}", flush=True)


if __name__ == "__main__":
    main()
