"""Confere a ponte SÓ pelas portas de rede, como um cliente do robô real, e filma.    python testa_ponte.py [HOST] [video.mp4]"""
import base64, json, subprocess, sys, threading, time
from pathlib import Path
import cv2, numpy as np, zmq
import tarefas as T
H = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"; VID = sys.argv[2] if len(sys.argv) > 2 else ""; C = zmq.Context.instance(); U, N, rot = {}, {}, ["começo"]; R = []


def ouve(porta):
    s = C.socket(zmq.SUB); s.setsockopt(zmq.SUBSCRIBE, b""); s.connect(f"tcp://{H}:{porta}")
    while True:
        m = json.loads(s.recv()); k = f"{porta}" + (m["data"]["side"] if porta == 6002 else ""); U[k] = (time.time(), m); N[k] = N.get(k, 0) + 1


def push(p): s = C.socket(zmq.PUSH); s.setsockopt(zmq.LINGER, 0); s.connect(f"tcp://{H}:{p}"); return s


def pede(**k): s = C.socket(zmq.REQ); s.setsockopt(zmq.RCVTIMEO, 25000); s.connect(f"tcp://{H}:6010"); s.send_json(k); r = s.recv_json(); s.close(); return r


def ok(nome, cond, det): R.append(bool(cond)); print("OK   " if cond else "FALHA", nome, det, flush=True)


for p in (5555, 6001, 6002, 6004, 6007): threading.Thread(target=ouve, args=(p,), daemon=True).start()
low, mao, pan = push(6000), push(6003), push(6006); q = lambda: np.array([m["q"] for m in U["6001"][1]["data"]["motor_state"][:29]]); qm = lambda l: np.array([m["q"] for m in U["6002" + l][1]["data"]["motor_state"]])


def corpo(alvo): low.send_json({"data": {"motor_cmd": [{"mode": int(i >= 12), "q": float(alvo[i]), "dq": 0., "kp": 300. if 12 <= i < 15 else 40. if i in (19, 20, 21, 26, 27, 28) else 80., "kd": 3. if i < 19 or 22 <= i < 26 else 1.5, "tau": 0.} for i in range(29)]}})
def dedos(l, x): mao.send_json({"topic": f"rt/dex3/{l}/cmd", "data": {"motor_cmd": [{"mode": 1, "q": float(v), "dq": 0., "kp": 1.5, "kd": .2, "tau": 0.} for v in x]}})


def filma():
    f = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x400", "-r", "15", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", VID], stdin=subprocess.PIPE); t = time.time(); V = Path("/dev/shm/lw_cafe")
    while not fim.is_set():
        try:
            P = cv2.imread(str(V / "head_panoramica_1.jpg")); K = cv2.imdecode(np.frombuffer(base64.b64decode(U["5555"][1]["images"]["head_stereo_left"]), np.uint8), 1)[60:420, :, ::-1]; im = np.zeros((400, 1280, 3), np.uint8); im[40:, :640], im[40:, 640:] = cv2.resize(P, (640, 360)), K
            cv2.putText(im, rot[0], (12, 27), 0, .75, (255, 255, 255), 2, cv2.LINE_AA); f.stdin.write(im.tobytes())
        except Exception:
            pass
        t += 1 / 15; time.sleep(max(0, t - time.time()))
    f.stdin.close(); f.wait()


def leva(alvo, seg, vivo=lambda: None):
    Q = []; t0 = time.time()
    while time.time() - t0 < seg: corpo(alvo); vivo(); Q.append((time.time(), q())); time.sleep(.02)
    return Q


time.sleep(1.5); pede(cmd="sorteia", corrente="caneca"); time.sleep(1); fim = threading.Event(); vt = threading.Thread(target=filma); VID and vt.start(); N.clear(); time.sleep(4); hz = {k: round(v / 4, 1) for k, v in N.items()}
ok("todas as portas publicam", all(hz.get(k, 0) > m for k, m in (("5555", 27), ("6001", 70), ("6002left", 70), ("6002right", 70), ("6004", 1), ("6007", 10))), f"mensagens por segundo {hz}")
i = cv2.imdecode(np.frombuffer(base64.b64decode(U["5555"][1]["images"]["head_depth"]), np.uint8), 1); ok("câmeras no tamanho do robô", i.shape == (480, 640, 3) and i[:47].max() < 12, f"{i.shape}, atraso {1000 * (U['5555'][0] - U['5555'][1]['timestamps']['head_depth']):.0f} ms")
import urllib.request
d = lambda x: cv2.imdecode(np.frombuffer(x, np.uint8), 1).astype(float); pg = d(urllib.request.urlopen(f"http://{H}:8611/jpg/head_depth/1", timeout=3).read()); pr = d(base64.b64decode(U["5555"][1]["images"]["head_depth"])); e1, e2 = np.abs(pr[..., ::-1] - pg).mean(), np.abs(pr - pg).mean(); ok("cores na ordem do robô (vermelho e azul trocados)", e1 < 4 < e2, f"diferença {e1:.1f} na ordem do robô, {e2:.1f} na normal")
ok("modo loco e gpio ok", U["6004"][1]["robot_mode"] == "loco" and U["6007"][1]["gpio"] == "ok", "")
rot[0] = "Teste 1: braco direito, pedido de 0,6 rad de uma vez"; a0 = q(); al = a0.copy(); al[25] += .6; Q = leva(al, 2.5); m = [(x, y[25]) for x, y in Q if .1 < y[25] - a0[25] < .5]; v = np.polyfit(*zip(*m), 1)[0]; ok("respeita 0,6 rad/s", .45 < v < .72, f"velocidade máxima {v:.2f} rad/s"); ok("chega no alvo", abs(q()[25] - al[25]) < .05, f"erro {np.degrees(abs(q()[25] - al[25])):.1f} graus")
rot[0] = "Teste 2: braco esquerdo e cintura"; al = a0.copy(); al[18] += .5; al[12] = .3; leva(al, 2.5); e = q() - al; ok("braço esquerdo e cintura", abs(e[18]) < .05 and abs(e[12]) < .05, f"erros {np.degrees(abs(e[18])):.1f} e {np.degrees(abs(e[12])):.1f} graus")
rot[0] = "Teste 3: dedos fecham e abrem"; F = {"right": np.array([0, -.6, -1., 1., 1., 1., 1.]), "left": np.array([0, .6, 1., -1., -1., -1., -1.])}; leva(a0, 1.8, lambda: [dedos(l, F[l]) for l in F]); G = {l: qm(l) for l in F}; f1 = {l: np.abs(G[l] - F[l]).max() for l in F}; leva(a0, 1.5, lambda: [dedos(l, 0 * F[l]) for l in F]); f2 = {l: np.abs(qm(l)).max() for l in F}; ok("dedos fecham e abrem", max(*f1.values(), *f2.values()) < .15, f"maior erro fechando {max(f1.values()):.2f}, abrindo {max(f2.values()):.2f} rad"); print('   dedos fechados, erro por junta', {l: np.round(G[l] - F[l], 2).tolist() for l in F}, flush=True)
rot[0] = "Teste 4: PANICO no meio do movimento"; al = a0.copy(); al[25] += .8; leva(al, .6); pan.send_json({"panico": True}); time.sleep(.25); p0 = q(); leva(al, 1.5); ok("pânico congela e ignora comandos", np.abs(q() - p0).max() < .03 and U["6007"][1]["panico"], f"andou {np.degrees(np.abs(q() - p0).max()):.1f} graus, descartados {U['6007'][1]['descartados']}")
rot[0] = "Teste 5: rearme, volta a obedecer"; pan.send_json({"rearmar": True}); time.sleep(.3); leva(a0, 2.5); ok("rearme volta a obedecer", np.abs(q() - a0)[12:].max() < .06 and not U["6007"][1]["panico"], f"erro {np.degrees(np.abs(q() - a0)[12:].max()):.1f} graus")
for tent in range(3):      # a pega do roteiro, só com o que passa pelas portas (posição dos objetos vem da 6010)
    pede(cmd="sorteia", corrente="caneca"); time.sleep(1); pede(cmd="marca"); rot[0] = f"Teste 6: pegar a caneca pelas portas do robo ({tent + 1} de 3)"; P = pede(cmd="poses"); E = T.Executor(lambda o: tuple(map(np.array, P[o])), np.random.default_rng(tent)); E.ritmo = 1.3; b = q(); E.q["D"][:7], E.q["E"][:7] = b[22:29], b[15:22]
    E.medido = lambda: ({"D": q()[22:29], "E": q()[15:22]}, q()[12]); E.comeca(T.pegar_caneca, "D"); t = t0 = time.time(); atras = 0
    while time.time() - t0 < 60:
        if np.abs(q()[22:29] - E.q["D"][:7]).max() < .06 and not E.passo(): break      # o roteiro espera o braço (0,6 rad/s)
        x = q(); x[22:29], x[15:22], x[12:15] = E.q["D"][:7], E.q["E"][:7], (E.c, 0, 0); corpo(x); dedos("right", E.q["D"][7:]); atras = max(atras, np.abs(q()[22:29] - E.q["D"][:7]).max()); t += 1 / 30; time.sleep(max(0, t - time.time()))
    r = pede(cmd="nota", tarefa="pegar a caneca"); rot[0] = f"Nota {r['nota']:.0f} {r['motivo'].encode('ascii', 'ignore').decode()}"; print("PEGA", tent + 1, r, f"maior atraso do braço {np.degrees(atras):.1f} graus", flush=True); time.sleep(1.5)
    R.append(r["nota"] >= T.NOTA_MIN) if tent == 2 else None
fim.set(); VID and vt.join(); print(f"RESULTADO {sum(R[:-1])} de {len(R) - 1} conferências das portas, em {time.strftime('%H:%M:%S')}", flush=True)
