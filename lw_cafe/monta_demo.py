"""monta_demo.py PASTA SAIDA: um vídeo por tarefa com as 6 PRIMEIRAS tentativas (boas ou ruins) em grade 3x2, com a nota embaixo.
Câmera da cabeça; nas tarefas da chaleira, a panorâmica (a cabeça quase não vê a chaleira)."""
import json, subprocess, sys
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import tarefas as T

P, S = map(Path, sys.argv[1:3]); S.mkdir(parents=True, exist_ok=True); R = defaultdict(list); W, H, B = 640, 360, 34
F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
for p in P.glob("*provados/*/*/nota.json"):
    r = json.loads(p.read_text()); r["dir"] = p.parent; R[r["tarefa"]].append(r)
for n, t in enumerate([t[0] for c in T.CORRENTES.values() for t in c], 1):
    L = sorted(R[t], key=lambda r: (r["semente"] % 1000000, r["simulacao"]))[:6]
    if not L: print("sem tentativas:", t); continue
    f = Image.new("RGBA", (3 * W, 2 * (H + B) + 44), (0, 0, 0, 0)); d = ImageDraw.Draw(f); d.rectangle((0, 0, 3 * W, 44), fill="black"); d.text((12, 10), f"{n}. {t}", font=F, fill="white")
    for i, r in enumerate(L):
        x, y = i % 3 * W, 44 + i // 3 * (H + B) + H; ok = r["aprovado"]; d.rectangle((x, y, x + W, y + B), fill="black"); d.text((x + 10, y + 5), f"nota {r['nota']:.0f}  " + ("aprovado" if ok else f"reprovado: {r['motivo']}"), font=F, fill="#5f5" if ok else "#f66")
    m = S / f".{n}.png"; f.save(m); q = max(r["quadros"] for r in L) / 30 + 1
    cam = 720 if "chaleira" in t else 0; e = [a for r in L for a in ("-i", str(r["dir"] / "video.mp4"))]; g = "".join(f"[{i}:v]crop=640:360:0:{cam},tpad=stop_mode=clone:stop_duration=30[v{i}];" for i in range(len(L)))
    b = f"color=black:s={3*W}x{2*(H+B)+44}:r=30[b0];" + "".join(f"[b{i}][v{i}]overlay={i%3*W}:{44+i//3*(H+B)}[b{i+1}];" for i in range(len(L)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", *e, "-i", str(m), "-filter_complex", g + b + f"[b{len(L)}][{len(L)}:v]overlay=0:0,scale=1440:-2,format=yuv420p", "-t", f"{q:.1f}", "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "27", "-movflags", "+faststart", str(S / f"{n}_{t.replace(' ', '_')}.mp4")], check=True); m.unlink(); print(n, t, [r["nota"] for r in L], flush=True)
