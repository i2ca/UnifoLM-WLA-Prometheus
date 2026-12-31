"""monta_fala.py PASTA "PEDIDO" SAIDA.mp4 : vídeo do teste do Gemini com voz. PASTA tem falas.json (servidor_gemini.py --pedido) e .../video.mp4.
Imagem de fora grande, câmera da cabeça no canto, legenda. As vozes são do TTS do Gemini. Se uma fala é mais longa que o trecho, a imagem para no quadro até ela acabar."""
import json, subprocess, sys, wave, glob
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from voz import fala
P, pedido, saida = Path(sys.argv[1]), sys.argv[2], sys.argv[3]; F = [x for x in json.loads((P / "falas.json").read_text())]; V = glob.glob(str(P / "*provados/*/*/video.mp4"))[0]; SR, FPS = 24000, 30
falas = [(-1, "Pessoa", pedido, "Kore")] + [(f["t"], "Gemini", f["texto"], "Puck") for f in F]
def voz(i):
    a = P / f"voz_{i:02d}.wav"; t, q, txt, v = falas[i]
    if not a.exists(): fala(txt, str(a), v)
    w = wave.open(str(a)); assert w.getframerate() == SR, w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    k = np.flatnonzero(np.abs(x) > 400); x = x[max(0, k[0] - 1200):k[-1] + 2400].copy(); r = np.linspace(0, 1, 480); x[:480] *= r; x[-480:] *= r[::-1]; return x      # 20 ms de entrada e saída suaves
with ThreadPoolExecutor(2) as ex: som = list(ex.map(voz, range(len(falas))))
c = cv2.VideoCapture(V); Q = []
while True:
    ok, im = c.read()
    if not ok: break
    Q.append(im)
fonte = lambda n: ImageFont.truetype(next(x for x in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", cv2.__path__[0] + "/qt/fonts/DejaVuSans-Bold.ttf") if Path(x).exists()), n)
f1, f2 = fonte(30), fonte(20); cor = {"Pessoa": (255, 214, 102), "Gemini": (138, 196, 255)}
def legenda(quem, txt):
    im = Image.new("RGBA", (1280, 150), (0, 0, 0, 0)); d = ImageDraw.Draw(im); L, l = [], ""
    for w in txt.split():
        if d.textlength(l + " " + w, f1) > 1120: L.append(l); l = w
        else: l = (l + " " + w).strip()
    L.append(l); d.rounded_rectangle((40, 6, 1240, 46 + 40 * len(L)), 14, fill=(0, 0, 0, 170)); d.text((64, 12), quem, cor[quem], f2)
    for i, x in enumerate(L): d.text((64, 38 + 38 * i), x, "white", f1)
    return np.array(im)
# linha do tempo: (quadro da simulação, legenda) por quadro do vídeo
T, audio, pos, leg = [], [], 0, None; fim_som = 0
def poe(i):
    """Começa a fala i agora; antes, segura a imagem até a anterior acabar."""
    global fim_som
    while len(T) / FPS < fim_som: T.append((pos, T[-1][1] if T else None))
    audio.append((len(T) / FPS, som[i])); fim_som = len(T) / FPS + len(som[i]) / SR + .25; return legenda(falas[i][1], falas[i][2])
leg = poe(0)
while len(T) / FPS < fim_som: T.append((0, leg))
j = 1
for pos in range(len(Q)):
    while j < len(falas) and falas[j][0] * FPS <= pos: leg = poe(j); j += 1
    T.append((pos, leg if len(T) / FPS < fim_som + .6 else None))
while j < len(falas): leg = poe(j); j += 1; T.append((pos, leg))
while len(T) / FPS < fim_som + 1: T.append((pos, leg))
A = np.zeros(int((len(T) / FPS + 1) * SR), np.float32)
for t, x in audio: k = int(t * SR); A[k:k + len(x)] += x[:len(A) - k]
w = wave.open(str(P / "som.wav"), "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(np.clip(A, -32767, 32767).astype(np.int16).tobytes()); w.close()
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x720", "-r", str(FPS), "-i", "-", "-i", str(P / "som.wav"), "-c:v", "libx264", "-preset", "fast", "-crf", "24", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", saida], stdin=subprocess.PIPE)
ant, base = None, None
for p, l in T:
    if p != ant:
        im = Q[p]; h = im.shape[0] // 3; base = cv2.resize(im[2 * h:], (1280, 720), interpolation=cv2.INTER_CUBIC); base[16:16 + 216, 880:880 + 384] = cv2.resize(im[:h], (384, 216), interpolation=cv2.INTER_AREA); cv2.rectangle(base, (880, 16), (1264, 232), (255, 255, 255), 2); cv2.putText(base, "o que ele ve", (890, 226), 0, .55, (255, 255, 255), 2); cv2.putText(base, "simulacao", (20, 34), 0, .6, (255, 255, 255), 2); ant = p
    q = base.copy()
    if l is not None: a = l[..., 3:] / 255.; q[560:710] = (q[560:710] * (1 - a) + l[..., 2::-1] * a).astype(np.uint8)
    ff.stdin.write(q.tobytes())
ff.stdin.close(); ff.wait(); print("PRONTO", saida, round(len(T) / FPS, 1), "s", len(falas), "falas")
