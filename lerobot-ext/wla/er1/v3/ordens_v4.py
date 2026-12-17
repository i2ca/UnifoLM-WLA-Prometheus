#!/usr/bin/env python
"""ER-1 v4 = v3 (orquestrador) + ORDENS POR SEGUNDO SÓ COM A IMAGEM DE AGORA (16/11/2026).
Os rótulos do v13 (rotula_wla_er1.py) foram feitos vendo o FUTURO (direção e dedos medidos 1 s depois). Aqui o ER-1
aprende a dar a MESMA ordem só com a câmera da cabeça + o punho direito de AGORA, a tarefa e se a mão segura algo —
exatamente o que ele tem no robô. Episódios de validação do v13 (/data/mrwlker/wla_v13/split.json) ficam de fora.

    python ordens_v4.py gera  [--saida /data/mrwlker/er1_v4]      -> treino_ordens.jsonl, val_ordens.jsonl, quadros/
    python ordens_v4.py junta [--v3 ~/er1_v3/dados/treino.jsonl --n-v3 8000]   -> treino.jsonl (ordens + v3, embaralhado)
    CUDA_VISIBLE_DEVICES=0 python ordens_v4.py avalia --adaptador <...>/adaptador --rotulo v4_ep2
"""
import argparse
import glob
import json
import os
import random
import sys
from pathlib import Path

PROMPT = ("You are the high-level controller of a G1 humanoid robot. Image 1 is its head camera NOW, image 2 is its "
          "right wrist camera NOW. Task: \"{tarefa}\". The right hand is {estado}.\n"
          "Give the low-level policy ONE short order for the next second, in this format: \"Move the right hand "
          "<directions> toward <target>.\" / \"Carry it <directions> toward <target>.\" / \"Close the fingers to grasp "
          "<object>.\" / \"Open the fingers to release it at <place>.\" / \"Hold still near <target>.\" / "
          "\"Hold it still.\" Directions: one or two of forward, back, left, right, up, down (robot frame).")
SEGURA_INI = ("Carry it", "Hold it still", "Open the fingers")
PASTAS = ("Prometheus_G1_Dex3_Cafe2", "Prometheus_G1_Dex3_V9", "Prometheus_G1_Dex3_V7", "Prometheus_G1_Dex3_Medido_Dataset")
FPS = 30


def pergunta(tarefa, segura):
    return PROMPT.format(tarefa=tarefa, estado="holding something" if segura else "empty")


def segura_da_ordem(txt):
    return txt.startswith(SEGURA_INI)


def caminho_ds(nome):
    U = os.path.expanduser("~/unifolm_data")
    for p in PASTAS + tuple(sorted(os.listdir(U))):
        d = Path(U) / p / nome
        if (d / "meta/info.json").exists():
            return d
    return None


def episodios(ds, cam):
    import pandas as pd
    fs = sorted(glob.glob(str(ds / "meta/episodes/*/*.parquet")))
    d = pd.concat([pd.read_parquet(f) for f in fs])
    out = {}
    for _, r in d.iterrows():
        out[int(r["episode_index"])] = (ds / "videos" / cam / f"chunk-{int(r[f'videos/{cam}/chunk_index']):03d}" /
                                        f"file-{int(r[f'videos/{cam}/file_index']):03d}.mp4",
                                        float(r[f"videos/{cam}/from_timestamp"]), int(r["length"]))
    return out


def quadros(arq, pedidos):
    import av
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


def gera(a):
    saida = Path(a.saida)
    (saida / "quadros").mkdir(parents=True, exist_ok=True)
    split = json.load(open(a.split))
    rot = {}
    for f in glob.glob(f"{a.rotulos}/*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            rot[(r["dataset"], int(r["episodio"]), int(r["quadro"]))] = r
    print(f"{len(rot)} ordens rotuladas", flush=True)
    tr, va = open(saida / "treino_ordens.jsonl", "w"), open(saida / "val_ordens.jsonl", "w")
    for nome in sorted({k[0] for k in rot}):
        ds = caminho_ds(nome)
        if ds is None:
            print(f"⚠️ sem dataset {nome}", flush=True)
            continue
        val = set(split.get(nome, {}).get("val", []))
        cams = {"cab": episodios(ds, "observation.images.head_stereo_left"),
                "pun": episodios(ds, "observation.images.wrist_right")}
        itens = [(k, r) for k, r in rot.items() if k[0] == nome]
        pedidos = {}   # (cam, arquivo) -> {quadro global: chave}
        for (n_, e, q), r in itens:
            for c in cams:
                arq, t0, _ = cams[c][e]
                pedidos.setdefault((c, arq), {})[int(round(t0 * FPS)) + q] = (e, q)
        ok = {}
        for (c, arq), ped in pedidos.items():
            for g, img in quadros(arq, set(ped)).items():
                e, q = ped[g]
                p = saida / "quadros" / f"{nome}_{e}_{q}_{c}.jpg"
                img.save(p, quality=90)
                ok.setdefault((e, q), set()).add(c)
        n = 0
        for (n_, e, q), r in itens:
            if ok.get((e, q)) != {"cab", "pun"}:
                continue
            txt = r["instrucao"]
            ex = {"imagens": [str(saida / "quadros" / f"{nome}_{e}_{q}_{c}.jpg") for c in ("cab", "pun")],
                  "pergunta": pergunta(r["tarefa"], segura_da_ordem(txt)), "resposta": txt,
                  "dataset": nome, "episodio": e, "quadro": q}
            (va if e in val else tr).write(json.dumps(ex, ensure_ascii=False) + "\n")
            n += 1
        print(f"   {nome}: {n} exemplos ({len(val)} eps de validação)", flush=True)
    tr.close()
    va.close()
    print("FIM gera", flush=True)


def junta(a):
    saida = Path(a.saida)
    ordens = [json.loads(l) for l in open(saida / "treino_ordens.jsonl")]
    v3 = [json.loads(l) for l in open(os.path.expanduser(a.v3))]
    random.Random(4).shuffle(v3)
    todos = [{k: o[k] for k in ("imagens", "pergunta", "resposta")} for o in ordens] + v3[:a.n_v3]
    random.Random(5).shuffle(todos)
    with open(saida / "treino.jsonl", "w") as f:
        for t in todos:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"treino.jsonl: {len(ordens)} ordens + {min(a.n_v3, len(v3))} da v3 = {len(todos)}", flush=True)


def partes(txt):
    """(tipo, direções, alvo) de uma ordem."""
    t = txt.strip().rstrip(".")
    tipo = next((p for p in ("Move the right hand", "Carry it", "Close the fingers", "Open the fingers",
                             "Hold still near", "Hold it still") if t.startswith(p)), "outro")
    dirs = frozenset(w for w in ("forward", "back", "left", "right", "up", "down") if f" {w}" in f" {t.split(' toward')[0]}"
                     and tipo in ("Move the right hand", "Carry it"))
    alvo = t.split(" toward ")[-1] if " toward " in t else t.split(" grasp ")[-1] if " grasp " in t else \
        t.split(" at ")[-1] if " at " in t else t.split(" near ")[-1] if " near " in t else ""
    return tipo, dirs, alvo.replace("back to ", "")


def avalia(a):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import treina_lora_er1 as T
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(T.ER1)
    m = AutoModelForImageTextToText.from_pretrained(T.ER1, dtype=torch.bfloat16, device_map="cuda").eval()
    if a.adaptador:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, a.adaptador).eval()
    V = [json.loads(l) for l in open(Path(a.saida) / "val_ordens.jsonl")]
    random.Random(0).shuffle(V)
    V = V[:a.n]
    ac = {"exata": 0, "tipo": 0, "direcoes": 0, "alvo": 0, "fechar_tp": 0, "fechar_fp": 0, "fechar_fn": 0}
    out = []
    for v in V:
        r = T.responde(m, proc, v["imagens"], v["pergunta"], max_tokens=24).split("\n")[0].strip()
        g, p = partes(v["resposta"]), partes(r)
        ac["exata"] += r.rstrip(".") == v["resposta"].rstrip(".")
        ac["tipo"] += g[0] == p[0]
        ac["direcoes"] += g[1] == p[1]
        ac["alvo"] += g[2].lower() == p[2].lower()
        fg, fp = g[0] == "Close the fingers", p[0] == "Close the fingers"
        ac["fechar_tp"] += fg and fp
        ac["fechar_fp"] += fp and not fg
        ac["fechar_fn"] += fg and not fp
        out.append({"certa": v["resposta"], "deu": r, "dataset": v["dataset"]})
    res = {k: (round(x / len(V), 3) if not k.startswith("fechar") else x) for k, x in ac.items()}
    res["n"] = len(V)
    res["n_fechar_certo"] = sum(partes(v["resposta"])[0] == "Close the fingers" for v in V)
    print(a.rotulo, json.dumps(res), flush=True)
    json.dump({"res": res, "exemplos": out[:60]}, open(Path(a.saida) / f"avalia_{a.rotulo}.json", "w"), indent=1,
              ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("acao", choices=["gera", "junta", "avalia"])
    ap.add_argument("--saida", default="/data/mrwlker/er1_v4")
    ap.add_argument("--rotulos", default="/data/mrwlker/wla_er1/rotulos")
    ap.add_argument("--split", default="/data/mrwlker/wla_v13/split.json")
    ap.add_argument("--v3", default="~/er1_v3/dados/treino.jsonl")
    ap.add_argument("--n-v3", type=int, default=8000)
    ap.add_argument("--adaptador", default="")
    ap.add_argument("--rotulo", default="x")
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    {"gera": gera, "junta": junta, "avalia": avalia}[a.acao](a)


if __name__ == "__main__":
    main()
