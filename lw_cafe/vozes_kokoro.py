"""vozes_kokoro.py PASTA VOZ: faz voz_NN.wav de cada linha de PASTA/falas.txt (roda na Athena, ambiente dublagem, CPU)."""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, soundfile as sf
from kokoro import KPipeline
P, V = Path(sys.argv[1]), sys.argv[2]; p = KPipeline(lang_code="p", repo_id="hexgrad/Kokoro-82M", device="cpu")
for i, l in enumerate(P.joinpath("falas.txt").read_text().splitlines()):
    v, l = l.split("|", 1); a = np.concatenate([np.asarray(x[2]) for x in p(l, voice=v or V)]); sf.write(P / f"voz_{i:02d}.wav", a, 24000, subtype="PCM_16"); print(i, round(len(a) / 24000, 1), "s", flush=True)
