"""O v13 pede o giro da cintura? (16/11/2026) — nos episódios de VALIDAÇÃO do passo 01 (pegar a caneca), o yaw da
cintura que o modelo prevê (action waist_joint[0], desnormalizado) x o do operador, ao longo do episódio.

    cd ~/DEV/unifolm-wla-lora && CUDA_VISIBLE_DEVICES=2 WLA_TATO=1 python .../testa_cintura.py \\
        --modelo playground/Checkpoints/prometheus_v13a:15000 --dados .../dados_prometheus_cafe2.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import testes_v12 as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--dados", required=True)
    ap.add_argument("--split", default="/data/mrwlker/wla_cafe2/split.json")
    ap.add_argument("--base", default="playground/Pretrained_models/UnifoLM-WLA-1.0-Base/checkpoints/model.safetensors")
    a = ap.parse_args()
    import wla_v2
    from unifolm_wla.dataloader.multi_source_dataset.action_mapping import SLICES
    from unifolm_wla.dataloader.multi_source_dataset.dataloader import create_training_dataloader
    from valida_wla import carrega
    split = json.load(open(a.split))
    _, ds = create_training_dataloader(a.dados, batch_size=1, num_workers=0, pin_memory=False, shuffle=False)
    d01 = next(n for n in sorted(split) if "_01_" in n)
    S, _ = T.amostras(ds, {d01}, split, np.linspace(0.0, 0.9, 10))
    I = [ds[int(s[0])] for s in S]
    run, passo = a.modelo.rsplit(":", 1)
    m = carrega(a.base, Path(run), passo)
    frases = wla_v2.frases_do_run(Path(run))
    tarefa = I[0]["task"]
    It = T.com_tarefa(I, [frases.get(tarefa, tarefa)] * len(I))
    P = T.prediz(m, It, 8, 1000)                                  # (N, H, D) normalizado
    sw = SLICES["waist_joint"]
    print(f"frase: {frases.get(tarefa, tarefa)!r} | {len(S)} quadros de {len({s[3] for s in S})} episódios")
    print(" ep  frac | yaw operador agora -> em 1 s | yaw do modelo agora -> em 1 s  (rad)")
    for i, (it, s) in enumerate(zip(I, S)):
        esc = np.asarray(it["action_norm_scale"]).reshape(-1)
        off = np.asarray(it["action_norm_offset"]).reshape(-1)
        yaw_mod = P[i][:, sw.start] * esc[sw.start] + off[sw.start]
        acao = np.asarray(it["action"])
        yaw_dem = acao[-P.shape[1]:, sw.start] * esc[sw.start] + off[sw.start] if acao.ndim == 2 else None
        print(f" {s[3]:3d} {s[4]:4.2f} | {yaw_dem[0]:+.3f} -> {yaw_dem[-1]:+.3f}            | "
              f"{yaw_mod[0]:+.3f} -> {yaw_mod[-1]:+.3f}")


if __name__ == "__main__":
    main()
