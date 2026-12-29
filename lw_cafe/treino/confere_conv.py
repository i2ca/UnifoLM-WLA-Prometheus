"""Confere quadros sorteados do convertido contra o vídeo original e as tabelas contra o npz."""
import sys, json, random, av, numpy as np, pandas as pd
from pathlib import Path
from frases_sim import FRASES
D, B, N = Path(sys.argv[1]), Path("/data/mrwlker/cafe_sim_v1/bruto/aprovados"), int(sys.argv[2]); random.seed(1); pior = 99; lat = []
def quadro(f, i):
    with av.open(str(f)) as c:
        s = c.streams.video[0]; c.seek(int(max(0, i - 2) / 30 / s.time_base), stream=s)
        for x in c.decode(s):
            if round(float(x.pts * s.time_base) * 30) == i: return x.to_ndarray(format="rgb24").astype(float)
for t, frase in FRASES.items():
    p = D / f"Sim_Cafe_{t}"; ids = json.load(open(p / "meta/origem.json"))["ids"]; e = pd.read_parquet(p / "meta/episodes/chunk-000/file-000.parquet"); d = pd.read_parquet(p / "data/chunk-000/file-000.parquet")
    assert pd.read_parquet(p / "meta/tasks.parquet").index[0] == frase and len(ids) == len(e) and len(d) == e.length.sum() and (d["index"].values == np.arange(len(d))).all()
    for k in random.sample(range(len(ids)), min(N, len(ids))):
        r = e.iloc[k]; i = random.randrange(r.length); g = r.dataset_from_index + i; o = quadro(B / t / ids[k] / "video.mp4", i); psnrs = []
        for c, y in (("head_stereo_left", 0), ("head_depth", 360)):
            q = quadro(p / f"videos/observation.images.{c}/chunk-000/file-000.mp4", g); assert q.shape == (480, 640, 3) and q[:55].max() < 12
            m = ((q[60:420] - o[y:y + 360]) ** 2).mean(); psnrs.append(10 * np.log10(255 ** 2 / m))
        z = np.load(B / t / ids[k] / "dados.npz"); w = list(z["nomes_estado"]).index("waist_yaw_joint"); assert abs(z["estado"][i, w] - d.iloc[g]["action.waist_action_joint"][0]) < 1e-6
        pior = min(pior, *psnrs)
    P = np.stack(d["action.right_ee_pose_gripper_base"]); F = np.stack(d["action.right_fig6d"]); print(t, len(ids), "mão dir xyz min", P[:, :3].min(0).round(2), "max", P[:, :3].max(0).round(2), "dedos max", F.max(0).round(2), flush=True)
assert pior > 35, f"imagem fora de sincronia com o original: pior PSNR {pior:.1f}"
print("CONFERE ok, pior PSNR", round(pior, 1))
