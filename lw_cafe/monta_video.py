"""Vídeo das tentativas de uma tarefa: panorâmica em cima e câmera da cabeça embaixo, costuradas pela bancada (as poses das câmeras são conhecidas).
    python monta_video.py PASTA_DO_TESTE tarefa_com_sublinhado SAIDA.mp4 "Título" """
import glob, os, subprocess, sys
import cv2, numpy as np
from cameras_prometheus import CAMERAS as C
P, T, S, TIT = sys.argv[1:5]; F, W, H, BANCADA, X0, Y0, LW, LH = 300., 900, 1100, (-.035 if os.environ.get("LW_JEITO") == "2" else .10), 188, 282, 524, 592      # BANCADA: altura do tampo no referencial do torso (m)


def R(q): w, x, y, z = np.array(q) / np.linalg.norm(q); return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
def K(k): return np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1.]])


h, p = C["head_stereo_left"], C["head_panoramica"]; Rh, Rp = R(h["rot"]), R(p["rot"]); f = Rh[:, 2] + Rp[:, 2]; g, t = np.arctan2(Rp[1, 2], Rp[0, 2]), np.arctan2(-f[2], np.hypot(f[0], f[1]))
z = np.array([np.cos(g) * np.cos(t), np.sin(g) * np.cos(t), -np.sin(t)]); x = np.array([np.sin(g), -np.cos(g), 0]); V = np.c_[x, np.cross(z, x), z]; Kv = np.array([[F, 0, W / 2 - X0], [0, F, H / 2 - Y0], [0, 0, 1.]])
Hp = Kv @ V.T @ Rp @ np.linalg.inv(K(p["K"])); Hh = Kv @ (V.T @ Rh + np.outer(V.T @ (np.array(h["pos"]) - p["pos"]), Rh.T @ [0, 0, 1.]) / (BANCADA - h["pos"][2])) @ np.linalg.inv(K(h["K"]))
M = cv2.erode(cv2.warpPerspective(np.full((360, 640), 255, np.uint8), Hp, (LW, LH)), np.ones((5, 5), np.uint8)) > 250; M = M[..., None]
D = sorted(glob.glob(f"{P}/aprovados/{T}/*/video.mp4")) + sorted(glob.glob(f"{P}/reprovados/{T}/*/video.mp4")); caps = [cv2.VideoCapture(d) for d in D]; cols = min(3, len(D)); lin = -(-len(D) // cols); ult = [np.zeros((LH, LW, 3), np.uint8)] * len(D); vivo = [True] * len(D)
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{cols * LW}x{lin * LH + 40}", "-r", "30", "-i", "-", "-vf", "scale=1280:-2", "-c:v", "libx264", "-threads", "3", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", S], stdin=subprocess.PIPE)
def _tato(d):
    f = os.path.join(os.path.dirname(d), "dados.npz")
    if not os.path.exists(f): return None
    z = np.load(f); return __import__("tato").kpa(z["tato_N"]) if "tato_N" in z.files and len(z["tato_N"]) else None


TT, nq = [_tato(d) for d in D], [0] * len(D); ALM = ("polegar b", "polegar p", "medio b", "medio p", "indic. b", "indic. p", "palma")


def barras(q, k):      # tato da mão direita, em kPa (0 a 20)
    cv2.rectangle(q, (6, LH - 128), (186, LH - 6), (30, 30, 30), -1)
    for j, n in enumerate(ALM):
        v = float(k[9 + j] if j < 6 else k[15:18].max()); y = LH - 112 + 16 * j; cv2.putText(q, n, (10, y), 0, .4, (230, 230, 230), 1, cv2.LINE_AA); c = int(np.clip(v / 20, 0, 1) * 98); cv2.rectangle(q, (82, y - 9), (82 + c, y + 1), (60, 200, 255), -1)


while True:
    for i, c in enumerate(caps):
        ok, im = c.read() if vivo[i] else (False, None); vivo[i] = ok
        if ok:
            q = np.where(M, cv2.warpPerspective(im[720:], Hp, (LW, LH)), cv2.warpPerspective(im[:360], Hh, (LW, LH))); a = "aprovados" in D[i].split("/"); cv2.putText(q, f"{i + 1} {'ACERTOU' if a else 'errou'}", (10, 30), 0, .9, (90, 255, 90) if a else (90, 90, 255), 2, cv2.LINE_AA)
            if TT[i] is not None: barras(q, TT[i][min(nq[i], len(TT[i]) - 1)]); nq[i] += 1
            ult[i] = q
    if not any(vivo): break
    tela = np.zeros((lin * LH + 40, cols * LW, 3), np.uint8); cv2.putText(tela, TIT, (12, 28), 0, .85, (255, 255, 255), 2, cv2.LINE_AA)
    for i, q in enumerate(ult): a, b = divmod(i, cols); tela[40 + a * LH:40 + (a + 1) * LH, b * LW:(b + 1) * LW] = q
    ff.stdin.write(tela.tobytes())
ff.stdin.close(); ff.wait(); print(S, len(D), "tentativas")
