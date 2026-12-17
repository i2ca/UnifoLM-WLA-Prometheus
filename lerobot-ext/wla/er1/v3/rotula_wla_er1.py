#!/usr/bin/env python
"""O ER-1 DIZ AO WLA O QUE FAZER, SEGUNDO A SEGUNDO (14/11/2026) — rótulos para o v13 (WLA do base da Unitree com as
frases do ER-1). Para cada episódio dos datasets do robô, a cada --passo s: o ER-1 vê a câmera da cabeça AGORA e 1 s
DEPOIS e a tarefa, e diz o ALVO (para onde a mão vai / leva o que segura: só a visão sabe); a DIREÇÃO e os DEDOS vêm
da medida do dataset (exata). A ordem junta os dois: "Carry it left and down toward the X mark." (14/11: o ER-1
escrevendo a frase inteira ignorava a dica em ~1/3 dos casos). No robô o ER-1 aprende a dar a mesma ordem só com a
imagem de agora; o WLA aprende a obedecer a esse tipo de frase.

Saída: <saida>/<dataset>.parte<i>.jsonl  {dataset, episodio, quadro, s, tarefa, instrucao}
    CUDA_VISIBLE_DEVICES=0 python rotula_wla_er1.py --saida /data/mrwlker/wla_er1/rotulos --parte 0 --partes 6 <datasets...>
    --teste 4   : só 4 quadros por dataset, imprime (para escolher o prompt/adaptador)
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import av
import numpy as np
import pandas as pd
import torch
from PIL import Image

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent))
import treina_lora_er1 as T  # noqa: E402

FPS = 30
CAM = "observation.images.head_stereo_left"
PROMPT = ("You see a G1 humanoid robot's head camera: image 1 is NOW, image 2 is 1 second LATER. "
          "Overall task of this episode: \"{tarefa}\". During this second {dica}\n"
          "{pergunta} Answer with a short noun phrase only (e.g. \"the white mug\", \"the X mark\", "
          "\"the coffee dripper\", \"the kettle power switch\", \"the apple\", \"the rest pose\").")
P_SEGURA = "The right hand is holding something: where is it carrying it to?"
P_LIVRE = "The right hand is empty: which object or place is it going to?"
POSE = "observation.state.right_ee_pose_gripper_base"
DEDOS = "observation.state.right_fig6d"


def estados(ds):
    """{episódio: (pose (n,6), dedos (n,))} do parquet de dados."""
    fs = sorted(glob.glob(str(ds / "data/*/*.parquet")))
    d = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", POSE, DEDOS]) for f in fs])
    out = {}
    for e, g in d.groupby("episode_index"):
        g = g.sort_values("frame_index")
        out[int(e)] = (np.stack(g[POSE].values).astype(float), np.stack(g[DEDOS].values).astype(float).mean(1))
    return out


def medida(est, k, n):
    """(texto da dica, direções em palavras, evento dos dedos, segura?) de k a k+1 s (x frente, y esquerda, z cima)."""
    pose, dedos = est
    b = min(k + FPS, n - 1, len(pose) - 1)
    d = (pose[b, :3] - pose[k, :3]) * 100
    comp = []
    for v, mais, menos in ((d[0], "forward", "back"), (d[1], "left", "right"), (d[2], "up", "down")):
        if abs(v) >= 2.5:
            comp.append((abs(v), mais if v > 0 else menos))
    comp.sort(reverse=True)
    dirs = " and ".join(w for _, w in comp[:2])
    f0, f1 = dedos[k] > 0.17, dedos[b] > 0.17
    ev = "fecha" if (not f0 and f1) else "abre" if (f0 and not f1) else None
    mov = ("the right hand moves " + ", ".join(f"{v:.0f} cm {w}" for v, w in comp)) if comp else "the right hand barely moves"
    volta = (not f0) and dedos[:k + 1].max() > 0.17 and dedos[k:].max() <= 0.17   # já soltou e não pega mais
    return f"{mov}.", dirs, ev, f0, volta


def ordem(alvo, dirs, ev, segura):
    alvo = alvo.strip().strip('".,').strip() or "the object"
    if not alvo.lower().startswith(("the ", "a ", "an ")):
        alvo = "the " + alvo
    if ev == "fecha":
        return f"Close the fingers to grasp {alvo}."
    if ev == "abre":
        return f"Open the fingers to release it at {alvo}." if alvo != "the rest pose" else "Open the fingers."
    if not dirs:
        return "Hold it still." if segura else f"Hold still near {alvo}."
    if "rest pose" in alvo:
        return f"Move the right hand {dirs} back to the rest pose."
    return f"Carry it {dirs} toward {alvo}." if segura else f"Move the right hand {dirs} toward {alvo}."


def episodios(ds):
    fs = sorted(glob.glob(str(ds / "meta/episodes/*/*.parquet")))
    d = pd.concat([pd.read_parquet(f) for f in fs])
    out = []
    for _, r in d.iterrows():
        t = r["tasks"]
        out.append({"ep": int(r["episode_index"]), "n": int(r["length"]),
                    "tarefa": str(t[0] if hasattr(t, "__len__") and not isinstance(t, str) else t),
                    "arq": ds / "videos" / CAM / f"chunk-{int(r[f'videos/{CAM}/chunk_index']):03d}" /
                    f"file-{int(r[f'videos/{CAM}/file_index']):03d}.mp4",
                    "t0": float(r[f"videos/{CAM}/from_timestamp"])})
    return out


def quadros(arq, pedidos):
    """pedidos: {índice global de quadro no arquivo} -> {índice: PIL} (decodifica o arquivo uma vez, em ordem)."""
    falta, out = set(pedidos), {}
    if not falta:
        return out
    ult = max(falta)
    with av.open(str(arq)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for fr in c.decode(s):
            k = int(round(float(fr.pts * s.time_base) * FPS))
            if k in falta:
                out[k] = fr.to_image().resize((640, 480))
                falta.discard(k)
            if k >= ult or not falta:
                break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--parte", type=int, default=0)
    ap.add_argument("--partes", type=int, default=1)
    ap.add_argument("--passo", type=float, default=1.0)
    ap.add_argument("--adaptador", default="")
    ap.add_argument("--teste", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(T.ER1)
    m = AutoModelForImageTextToText.from_pretrained(T.ER1, dtype=torch.bfloat16, device_map="cuda").eval()
    if a.adaptador:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, a.adaptador).eval()
    saida = Path(a.saida)
    (saida / "tmp").mkdir(parents=True, exist_ok=True)
    pq = max(1, int(round(a.passo * FPS)))
    for ds in map(Path, a.datasets):
        eps = [e for i, e in enumerate(episodios(ds)) if i % a.partes == a.parte]
        est = estados(ds)
        if a.teste:
            eps = eps[:1]
        arq_out = saida / f"{ds.name}.parte{a.parte}.jsonl"
        feitos = set()
        if arq_out.exists() and not a.teste:
            feitos = {(j["episodio"], j["quadro"]) for j in map(json.loads, open(arq_out))}
        # agrupa por arquivo de vídeo: quadros AGORA e +1 s de cada rótulo
        por_arq = {}
        for e in eps:
            ks = list(range(pq // 2, e["n"], pq))
            if a.teste:
                ks = ks[:: max(1, len(ks) // a.teste)][: a.teste]
            for k in ks:
                if (e["ep"], k) in feitos:
                    continue
                g0 = int(round(e["t0"] * FPS))
                por_arq.setdefault(e["arq"], []).append((e, k, g0 + k, g0 + min(k + FPS, e["n"] - 1)))
        fh = open(arq_out, "a" if not a.teste else "w")
        for arq, itens in por_arq.items():
            img = quadros(arq, {x[2] for x in itens} | {x[3] for x in itens})
            for e, k, ga, gb in itens:
                if ga not in img or gb not in img:
                    continue
                pa, pb = saida / "tmp" / f"a{a.parte}.jpg", saida / "tmp" / f"b{a.parte}.jpg"
                img[ga].save(pa, quality=90)
                img[gb].save(pb, quality=90)
                dc, dirs, ev, segura, volta = medida(est[e["ep"]], k, e["n"])
                if volta and ev is None:
                    alvo = "the rest pose"
                else:
                    alvo = T.responde(m, proc, [str(pa), str(pb)], PROMPT.format(
                        tarefa=e["tarefa"], dica=dc, pergunta=P_SEGURA if segura else P_LIVRE), max_tokens=12)
                    alvo = alvo.strip().split("\n")[0].strip().strip('".,').lower().replace("the x", "the X")
                txt = ordem(alvo, dirs, ev, segura)
                fh.write(json.dumps({"dataset": ds.name, "episodio": e["ep"], "quadro": k, "s": round(k / FPS, 2),
                                     "tarefa": e["tarefa"], "dica": dc, "alvo": alvo, "instrucao": txt}, ensure_ascii=False) + "\n")
                fh.flush()
                print(f"   {ds.name[9:]} ep{e['ep']:3d} {k / FPS:5.1f}s | {dc} alvo={alvo!r} -> {txt}", flush=True)
            del img
        fh.close()
        print(f"🏷️ {ds.name} parte {a.parte}: pronto", flush=True)


if __name__ == "__main__":
    main()
