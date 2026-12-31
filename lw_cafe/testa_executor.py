"""Executor REAL do robô (roda_wla_real.py) + modelo WLA dirigindo a simulação pela ponte. Filma de fora e dá a nota.
    python testa_executor.py IP_DA_PONTE PASTA_WLA PASTA_UNIFOLM ws://SERVIDOR VIDEO.mp4 "frase|tarefa da nota|corrente" [vezes]"""
import json, os, signal, subprocess, sys, threading, time, urllib.request
import cv2, numpy as np, zmq
H, WLA, UNI, SRV, VID, T, N = *sys.argv[1:7], int((sys.argv + ["2"])[7]); FR, NOTA, COR = T.split("|"); SEG = 35; ALCA = float(os.environ["ALCA"]) if "ALCA" in os.environ else None; ROT = os.environ.get("ROTULO", "WLA"); rot = [""]; mudo = [True];      # mudo: não filma enquanto o executor abre e assenta o braço (~13 s parado)
fim = threading.Event(); ctx = zmq.Context.instance()


def pede(**k): s = ctx.socket(zmq.REQ); s.setsockopt(zmq.RCVTIMEO, 25000); s.setsockopt(zmq.LINGER, 0); s.connect(f"tcp://{H}:6010"); s.send_json(k); r = s.recv_json(); s.close(); return r
def foto(c): return cv2.imdecode(np.frombuffer(urllib.request.urlopen(f"http://{H}:8611/jpg/{c}/1", timeout=2).read(), np.uint8), 1)


def filma():
    f = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x400", "-r", "15", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", VID], stdin=subprocess.PIPE); im = np.zeros((400, 1280, 3), np.uint8); t = time.time()
    while not fim.is_set():
        try:
            im[40:, :640], im[40:, 640:] = foto("fora"), foto("head_stereo_left")[60:420]
        except Exception:
            pass
        q = im.copy(); cv2.putText(q, rot[0], (12, 27), 0, .7, (255, 255, 255), 2, cv2.LINE_AA); not mudo[0] and f.stdin.write(q.tobytes()); t += 1 / 15; time.sleep(max(0, t - time.time()))
    f.stdin.close(); f.wait()


pan = ctx.socket(zmq.PUSH); pan.connect(f"tcp://{H}:6006"); vt = threading.Thread(target=filma); vt.start(); R = []; traj = open(f"{VID}.objetos.jsonl", "w")      # onde cada objeto estava, para explicar o erro depois (analisa_teste.py)

for i in range(N):
    rot[0] = f"{i + 1} de {N}: preparando"; pan.send_json({"rearmar": True}); time.sleep(.3); pede(cmd="sorteia", corrente=COR, alca=ALCA); time.sleep(1);      # o executor termina em pânico, como no robô
    log = open(f"{VID}.exec{i + 1}.log", "w")
    p = subprocess.Popen([sys.executable, "-u", f"{WLA}/roda_wla_real.py", "--robo", H, "--servidor", SRV, "--pose", "sim_cafe", "--cintura-reta", "--tempo-pose", "3", "--tarefa", FR, "--segundos", str(SEG), "--braco-esquerdo", "parado", "--juntas-travadas", "20",
                          "--dedos-estado", "medido", "--sem-punhos", "--narra", "", "--voz", "nenhuma", "--porta", "8092", "--gravar", ""], cwd=UNI, env={**os.environ, "PYTHONPATH": UNI}, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.PIPE, start_new_session=True)
    p.stdin.write(b"\n" * 5); p.stdin.flush()      # o "Enter para começar" é a trava do robô real; aqui a porta 6010 já garantiu que é a simulação
    pede(cmd="marca"); t0 = time.time(); melhor, bons, sobe = {"nota": -1}, 0, 0.; z0 = pede(cmd="poses"); alvo = "chaleira" if COR == "chaleira" else "copo"
    while p.poll() is None and time.time() - t0 < SEG + 60:
        mudo[0] = "seguindo o modelo" not in open(log.name, errors="ignore").read(); r = pede(cmd="nota", tarefa=NOTA); po = pede(cmd="poses"); traj.write(json.dumps({"vez": i + 1, "t": round(time.time(), 2), "poses": po}) + "\n"); z = 1000 * (po[alvo][0][2] - z0[alvo][0][2]); sobe = max(sobe, z); bons = bons + 1 if r.get("nota", 0) >= 70 else 0; r["seguidas"] = bons
        if r.get("nota", -1) > melhor["nota"] or bons > melhor.get("seguidas", 0): melhor = r
        rot[0] = f"{i + 1} de {N}  {ROT}: {FR}   subiu {z:.0f} mm   nota {r.get('nota', 0):.0f}"; time.sleep(.3)
    mudo[0] = True
    if p.poll() is None: os.killpg(p.pid, signal.SIGINT); time.sleep(5); p.poll() is None and os.killpg(p.pid, signal.SIGKILL)
    ok = melhor.get("seguidas", 0) >= 3; R.append(ok); print(json.dumps({"vez": i + 1, "ok": ok, "subiu_max_mm": round(sobe), "saida": p.poll(), "seg": round(time.time() - t0), "melhor": melhor}, ensure_ascii=False), flush=True)
fim.set(); vt.join(); print("RESULTADO", sum(R), "de", N, flush=True)
