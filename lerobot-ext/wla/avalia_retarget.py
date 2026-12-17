#!/usr/bin/env python
"""AVALIA O RETARGETING da demonstração humana (16/11/2026): COM x SEM normalização pelo corpo (corpo_humano.py),
nas mesmas gravações do óculos. Métricas por quadro com as duas mãos rastreadas:
  erro de alcance (cm)   onde a IK conseguiu pôr o punho x onde a demonstração pediu (0 = alcançável)
  inalcançável (%)       quadros com erro > 3 cm em alguma mão
  no limite (%)          juntas dos braços a < 3° do limite do URDF
  abaixo da mesa (%)     alvo do punho abaixo do tampo da mesa do café (atravessaria a mesa)
  salto (cm/quadro)      p95 da variação do punho comandado (suavidade)
Estatística: bootstrap por SESSÃO e por blocos de 1 s (os quadros vizinhos não são independentes).

    ~/miniconda3/envs/prometheus-vla/bin/python avalia_retarget.py ~/assistente_ar/gravacoes/2026* [--saida x.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

import processa_gravacao_ar as P

RNG = np.random.default_rng(0)


def metricas(r, lim_lo, lim_hi, mesa_z):
    v = r["valido"].astype(bool)
    eE, eD = r["erro_alcance_esq"][v] * 100, r["erro_alcance_dir"][v] * 100
    q = r["q_bracos"][v]
    perto = (np.minimum(q - lim_lo, lim_hi - q) < np.radians(3)).any(1)
    zE, zD = r["punho_esq"][v][:, 2, 3], r["punho_dir"][v][:, 2, 3]
    pD = r["punho_dir"][v][:, :3, 3]
    salto = np.linalg.norm(np.diff(pD, axis=0), axis=1) * 100 if len(pD) > 1 else np.zeros(1)
    return {"quadros": int(v.sum()), "erro_cm": np.concatenate([eE, eD]), "inalcancavel": (np.maximum(eE, eD) > 3.0),
            "no_limite": perto, "abaixo_mesa": (np.minimum(zE, zD) < mesa_z), "salto": salto}


def boot_blocos(x, bloco=30, B=5000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    blocos = [x[i:i + bloco] for i in range(0, len(x), bloco)]
    m = [np.concatenate([blocos[k] for k in RNG.integers(0, len(blocos), len(blocos))]).mean() for _ in range(B)]
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessoes", nargs="+")
    ap.add_argument("--saida", default="avalia_retarget.json")
    a = ap.parse_args()
    from teleop.robot_control.robot_arm_ik import G1_29_ArmIK
    import corpo_humano as CH
    ik = G1_29_ArmIK(juntas_fixas={})
    lo, hi = ik.reduced_robot.model.lowerPositionLimit, ik.reduced_robot.model.upperPositionLimit
    g1 = CH.geometria_g1(ik)
    # tampo da mesa no referencial da IK: ombro do G1 + (mesa - ombro)
    mesa_z = float(g1["dir"][2] + CH.MESA_REL_G1)
    print(f"G1 (modelo da IK): braço {g1['braco']:.3f} m, ombro dir {np.round(g1['dir'], 3)}, mesa z {mesa_z:.3f}", flush=True)
    res = {"g1": {"braco_m": g1["braco"], "mesa_z": mesa_z}, "sessoes": {}}
    acum = {"sem": [], "com": []}
    for s in a.sessoes:
        pasta = Path(s).expanduser()
        if not (pasta / "maos.bin").exists():
            continue
        t_m, bits, E, D = P.le_maos(pasta)
        t_c, H = P.le_cabeca(pasta)
        if not len(t_m) or (bits == 3).sum() < 30:
            print(f"— {pasta.name}: poucas mãos rastreadas, pulei", flush=True)
            continue
        corpo = P.calibra_sessao(t_m, bits, E, D, H)
        grade = P.video_30fps(pasta, float((pasta / "video_inicio.txt").read_text())) if (pasta / "video_inicio.txt").exists() and (pasta / "video.webm").exists() else None
        out = {"corpo": corpo}
        for nome, c in (("sem", None), ("com", corpo)):
            r = P.robo(pasta, t_m, bits, E, D, t_c, H, grade=grade, corpo=c, saida_npz=f"robo_{nome}_normalizacao.npz")
            m = metricas(r, lo, hi, mesa_z)
            acum[nome].append(m)
            out[nome] = {"quadros": m["quadros"], "erro_cm": boot_blocos(m["erro_cm"]),
                         "inalcancavel_%": boot_blocos(m["inalcancavel"] * 100), "no_limite_%": boot_blocos(m["no_limite"] * 100),
                         "abaixo_mesa_%": boot_blocos(m["abaixo_mesa"] * 100), "salto_p95_cm": float(np.percentile(m["salto"], 95))}
            print(f"  {pasta.name} {nome:3s}: erro {out[nome]['erro_cm'][0]:.1f} cm | inalcançável {out[nome]['inalcancavel_%'][0]:.0f}% | "
                  f"limite {out[nome]['no_limite_%'][0]:.0f}% | abaixo da mesa {out[nome]['abaixo_mesa_%'][0]:.0f}%", flush=True)
        res["sessoes"][pasta.name] = out
    for nome in ("sem", "com"):
        if acum[nome]:
            todos = {k: np.concatenate([m[k] for m in acum[nome]]) for k in ("erro_cm", "inalcancavel", "no_limite", "abaixo_mesa")}
            res[nome] = {"erro_cm": boot_blocos(todos["erro_cm"]), "inalcancavel_%": boot_blocos(todos["inalcancavel"] * 100),
                         "no_limite_%": boot_blocos(todos["no_limite"] * 100), "abaixo_mesa_%": boot_blocos(todos["abaixo_mesa"] * 100)}
    Path(a.saida).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res.get(k) for k in ("sem", "com")}, indent=1, default=float))


if __name__ == "__main__":
    main()
