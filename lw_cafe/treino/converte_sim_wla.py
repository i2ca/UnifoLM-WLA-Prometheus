#!/usr/bin/env python
"""Dataset do café feito no Isaac (gera_dataset.py) -> LeRobot v3.0 no formato do UnifoLM-WLA, uma pasta por tarefa.

Mesmas regras do converte_dataset_dex3_wla.py: pose da mão e cintura da ação = MEDIDAS; dedos (fig6d) = COMANDO.
Câmeras: head_stereo_left e head_depth (640x360 + 60 px pretos em cima e embaixo). A simulação não tem punhos, e as
cozinhas 1-3 não têm pressão: essas colunas NÃO existem aqui (máscara desligada no treino, em vez de imagem preta ou zero falso).
Só entram os aprovados; validação = os que o gerador marcou (divisao).

    python converte_sim_wla.py BRUTO DESTINO --cozinhas 1 --split SPLIT.json --cpus 40
"""
import argparse, json, os, shutil, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
import av
import numpy as np
import pandas as pd
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1]), str(Path.home() / "DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla"), str(Path.home() / "DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino")]
from converte_dataset_dex3_wla import CINTURA, PERNAS, fig6d, pose6
from fk_g1 import FK, NOMES
from frases_sim import FRASES
from tato import kpa

CAMS = {"observation.images.head_stereo_left": 0, "observation.images.head_depth": 360}
DEDOS = {"left": ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"),      # ordem do SDK
         "right": ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")}


def tabela(z):
    S, A, ns, na = z["estado"].astype(float), z["acao"].astype(float), list(z["nomes_estado"]), list(z["nomes_acao"])
    fk, n = FK(), len(S); q = np.stack([S[:, ns.index(j)] for j in NOMES], 1); o = {}
    for l in ("left", "right"):
        p = np.stack([pose6(fk, x, l) for x in q]); o[f"observation.state.{l}_ee_pose_gripper_base"] = p; o[f"action.{l}_ee_pose_gripper_base"] = p
        ded = [f"{l}_hand_{d}_joint" for d in DEDOS[l]]
        o[f"observation.state.{l}_fig6d"] = fig6d(S[:, [ns.index(d) for d in ded]], l); o[f"action.{l}_fig6d"] = fig6d(A[:, [na.index(d) for d in ded]], l)
        i = 0 if l == "left" else 6; o[f"observation.state.{l}_leg"] = o[f"action.{l}_leg"] = q[:, i:i + 6].astype(np.float32)
    o["observation.state.waist_state_joint"] = o["action.waist_action_joint"] = q[:, 12:15].astype(np.float32)
    if "tato_N" in z.files and len(z["tato_N"]) == n:      # cozinhas 4+: 9 almofadas por mão em kPa, com o ruído do sensor real
        k = kpa(z["tato_N"], np.random.default_rng(n)); o["observation.state.left_pressure"], o["observation.state.right_pressure"] = k[:, :9], k[:, 9:]
    o["action.base_command"] = np.tile(np.float32([0, 0, 0, .74]), (n, 1))
    return {k: v.astype(np.float32) for k, v in o.items()}


def junta(fs, destino):
    """Emenda os vídeos sem recomprimir, com o quadro k exatamente em k/30 s. (O concat do ffmpeg perdia um pouco a cada
    emenda: 3,6 quadros de atraso no fim do arquivo, 29/12.)"""
    k = 0
    with av.open(str(destino), "w", options={"video_track_timescale": "15360"}) as o:
        saida = None
        for f in fs:
            with av.open(str(f)) as c:
                e = c.streams.video[0]; saida = saida or o.add_stream_from_template(e)
                for p in c.demux(e):
                    if p.size:
                        p.stream = saida; p.time_base = Fraction(1, 15360); p.pts = p.dts = k * 512; p.duration = 512; o.mux(p); k += 1


def episodio(arg):
    src, tmp = arg; z = np.load(src / "dados.npz", allow_pickle=True); t = tabela(z); n = len(z["estado"]); saidas = {}
    for c, y in CAMS.items():
        f = tmp / f"{src.name}_{c.rsplit('.', 1)[1]}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", str(src / "video.mp4"), "-vf", f"crop=640:360:0:{y},pad=640:480:0:60:black", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                        "-g", "2", "-bf", "0", "-pix_fmt", "yuv420p", "-video_track_timescale", "15360", "-threads", "2", str(f)], check=True)
        m = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(f)], capture_output=True, text=True, check=True).stdout.strip().strip(","))
        if m != n:
            return src.name, None, None, f"{c}: {m} quadros de vídeo x {n} de dados"
        saidas[c] = str(f)
    if not all(np.isfinite(v).all() for v in t.values()):
        return src.name, None, None, "valor não finito"
    return src.name, t, saidas, ""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("bruto", type=Path); ap.add_argument("destino", type=Path); ap.add_argument("--cozinhas", type=int, nargs="+", default=[1])
    ap.add_argument("--split", type=Path, required=True); ap.add_argument("--cpus", type=int, default=40); ap.add_argument("--max", type=int, default=0); a = ap.parse_args()
    modelo = json.load(open("/data/mrwlker/unifolm_data/Prometheus_G1_Dex3_Cafe3/G1_Dex3_Cafe3_03_Pegar_Chaleira/meta/info.json")); split = {}
    if a.destino.exists():
        sys.exit(f"{a.destino} já existe: use uma pasta nova")
    with ProcessPoolExecutor(a.cpus) as ex:
        for pasta, frase in FRASES.items():
            eps = sorted(d for k in a.cozinhas for d in (a.bruto / "aprovados" / pasta).glob(f"c{k:02d}_*")); eps = eps[:a.max] if a.max else eps
            if not eps:
                print("SEM EPISÓDIOS", pasta, flush=True); continue
            nome = "Sim_Cafe_" + pasta; dst = a.destino / nome; tmp = a.destino / f".tmp_{pasta}"; tmp.mkdir(parents=True)
            for d in ("data/chunk-000", "meta/episodes/chunk-000", *(f"videos/{c}/chunk-000" for c in CAMS)):
                (dst / d).mkdir(parents=True)
            tabs, metas, listas, ini, val, ids = [], [], {c: [] for c in CAMS}, 0, [], []
            for (ident, t, vids, erro), src in zip(ex.map(episodio, [(e, tmp) for e in eps]), eps):
                if erro:
                    print("FORA", pasta, ident, erro, flush=True); continue
                e, n = len(metas), len(t["action.base_command"]); d = pd.DataFrame({k: list(v) for k, v in t.items()})
                d["timestamp"] = (np.arange(n) / 30).astype(np.float32); d["frame_index"] = np.arange(n); d["episode_index"] = e; d["index"] = np.arange(ini, ini + n); d["task_index"] = 0; tabs.append(d)
                m = {"episode_index": e, "tasks": [frase], "length": n, "data/chunk_index": 0, "data/file_index": 0, "dataset_from_index": ini, "dataset_to_index": ini + n}
                for c in CAMS:
                    m.update({f"videos/{c}/chunk_index": 0, f"videos/{c}/file_index": 0, f"videos/{c}/from_timestamp": ini / 30, f"videos/{c}/to_timestamp": (ini + n) / 30}); listas[c].append(vids[c])
                m.update({"meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0}); metas.append(m); ids.append(ident); ini += n
                if json.loads((src / "nota.json").read_text())["divisao"] == "validacao":
                    val.append(e)
            for c, fs in listas.items():
                f = dst / f"videos/{c}/chunk-000/file-000.mp4"; junta(fs, f)
                m = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(f)], capture_output=True, text=True).stdout.strip().strip(","))
                assert m == ini, (c, m, ini)
            pd.concat(tabs, ignore_index=True).to_parquet(dst / "data/chunk-000/file-000.parquet", index=False); pd.DataFrame(metas).to_parquet(dst / "meta/episodes/chunk-000/file-000.parquet", index=False)
            pd.DataFrame({"task_index": [0]}, index=pd.Index([frase], name="task")).to_parquet(dst / "meta/tasks.parquet")
            info = json.loads(json.dumps(modelo)); info["features"] = {k: v for k, v in info["features"].items() if "wrist" not in k and ("pressure" not in k or k in tabs[0].columns) and "panoramica" not in k}
            info.update(total_episodes=len(metas), total_frames=ini, total_tasks=1, splits={"train": f"0:{len(metas)}"}); json.dump(info, open(dst / "meta/info.json", "w"), indent=1)
            faltam = [k for k in info["features"] if k not in tabs[0].columns and k not in CAMS]; assert not faltam, faltam
            json.dump({"ids": ids}, open(dst / "meta/origem.json", "w")); split[nome] = {"val": val, "excluidos": [], "treino": [e for e in range(len(metas)) if e not in val]}
            print(f"OK {pasta}: {len(metas)} eps, {ini} quadros, validação {len(val)}", flush=True); shutil.rmtree(tmp)      # tmp criado acima, nesta execução
    json.dump(split, open(a.split, "w"), indent=1); print("CONVERTEU", flush=True)


if __name__ == "__main__":
    main()
