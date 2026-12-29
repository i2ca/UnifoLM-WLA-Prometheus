"""G1 + utensílios do café em várias cozinhas do LW-BenchHub. NÃO GRAVA dataset nenhum.
    OMNI_KIT_ACCEPT_EULA=YES python cozinhas_web.py --headless --enable_cameras --cozinhas 1,2,3 --nome "teste tal"
Publica as imagens ao vivo em /dev/shm/lw_cafe; quem mostra é o pagina.py (fica sempre no ar em :8611).
    --fotos PASTA : também salva uma foto de cada câmera, sem sair.
"""
import argparse
import os
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser()
ap.add_argument("--cozinhas", default="1,2,3,4,5,6,7,8,9,10")
ap.add_argument("--nome", default="cozinhas")
ap.add_argument("--fotos", default="")
ap.add_argument("--acoes", default="", help="uma por cozinha, separadas por vírgula (nomes do acoes.npz, feito por acoes.py)")
ap.add_argument("--com_fora", action="store_true", help="liga também a câmera de fora (só para olhar, não vai para o dataset, custa ~15% da velocidade)")
ap.add_argument("--passos", type=int, default=4, help="passos de física por quadro de 1/30 s: 4 = 120 Hz, 3 = 90 Hz (mais leve)")
ap.add_argument("--largada", default="", help="NOME:N, só começa a tarefa quando os N simuladores do grupo NOME tiverem carregado")
ap.add_argument("--video", default="", help="mp4 da primeira passada das ações: de fora em cima, cabeça embaixo")
AppLauncher.add_app_launcher_args(ap)
ap.set_defaults(device="cpu")     # física na CPU: 11 ms/quadro contra 66 na GPU (poucos corpos)
a = ap.parse_args(); a.sem_fora = not a.com_fora
VIVO = Path("/dev/shm/lw_cafe"); VIVO.mkdir(exist_ok=True)


def publica(nome, dados):
    t = VIVO / f".{nome}.{os.getpid()}"; t.write_bytes(dados); os.replace(t, VIVO / nome)


def estado(**k):
    publica(f"estado_{a.cozinhas.replace(',', '-')}.json", json.dumps({"nome": a.nome, "pedidas": a.cozinhas.split(","), "fora": a.com_fora, "t": time.time(), **k}).encode())


estado(fase="abrindo o Isaac Sim", cozinhas={})
app = AppLauncher(a).app

import cv2
import numpy as np
import torch
from pxr import Gf, UsdPhysics
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import TiledCamera, TiledCameraCfg
TiledCamera._device = property(lambda s: "cuda:0", lambda s, v: None)     # imagens ficam na GPU mesmo com a física na CPU
_poses = TiledCamera._update_poses


def _poses_gpu(self, ids):
    v = self._view
    if not hasattr(v, "_na_gpu"):
        le, poe = v.get_world_poses, v.set_world_poses; v._na_gpu = True
        c = lambda x: x.cpu() if torch.is_tensor(x) else x
        v.get_world_poses = lambda *a, **k: tuple(x.to("cuda:0") for x in le(*map(c, a), **{i: c(j) for i, j in k.items()}))
        v.set_world_poses = lambda *a, **k: poe(*map(c, a), **{i: c(j) for i, j in k.items()})
    _poses(self, ids)


TiledCamera._update_poses = _poses_gpu
import omni.replicator.core as rep
torch.set_num_threads(1); cv2.setNumThreads(1)      # vários mundos na mesma CPU: tensores pequenos, uma linha basta
import warp as wp


from cena import CAM_H, CAM_W, OBJ, CamerasDoRobo, LUGARES, TAMPO, colore_prof, config, jpeg, poe_cozinha, publica_cabeca
from isaaclab.sim import SimulationCfg, SimulationContext
AQUI = Path(__file__).resolve().parent
KS = [int(k) for k in a.cozinhas.split(",")]
ACOES = [x for x in a.acoes.split(",") if x]
def main():
    sim = SimulationContext(SimulationCfg(dt=1 / 30 / a.passos, device=a.device, render_interval=a.passos))
    cfg = config(len(KS))
    if not a.sem_fora:
      cfg.fora = TiledCameraCfg(prim_path="{ENV_REGEX_NS}/fora", data_types=["rgb"], width=640, height=360,
                              spawn=sim_utils.PinholeCameraCfg(focal_length=19, clipping_range=(.05, 50)))
    cena = InteractiveScene(cfg); orig = cena.env_origins.cpu().numpy()
    for e, k in enumerate(KS):
        estado(fase=f"montando a cozinha {k} ({e + 1} de {len(KS)})", cozinhas={})
        poe_cozinha(sim.stage, e, k, orig[e])
    estado(fase="preparando a física e as câmeras", cozinhas={})
    sim.reset()
    cams = CamerasDoRobo(len(KS))
    for _ in range(4):
        sim.render()
    r = cena["robot"]; q = r.data.default_joint_pos.clone()
    # o reset deixa o robô na pose zero do USD (braços à frente, presos sob a bancada): escreve a postura antes do 1o passo
    r.write_joint_state_to_sim(q, torch.zeros_like(q)); r.set_joint_position_target(q); cena.write_data_to_sim()
    for n in ("left_shoulder_pitch_joint", "left_elbow_joint", "left_wrist_yaw_joint", "left_hand_index_0_joint"):
        i = r.joint_names.index(n)
        print("MOTOR", n, "forca", float(r.data.joint_effort_limits[0, i]), "kp", float(r.data.joint_stiffness[0, i]), "vel",
              float(r.data.joint_vel_limits[0, i]), "lim", r.data.joint_pos_limits[0, i].tolist(), "q0", float(r.data.joint_pos[0, i]))
    A = np.load(AQUI / "acoes.npz") if ACOES else None
    LUGAR = [dict(OBJ) for _ in KS]
    if ACOES:
        assert len(ACOES) == len(KS)
        idj = [r.joint_names.index(x) for x in A["juntas"]]; TRAJ = [torch.tensor(A[x], dtype=torch.float32, device=sim.device) for x in ACOES]
        FIM = max(map(len, TRAJ)) + 30
        for e, x in enumerate(ACOES):
            LUGAR[e].update(json.loads(str(A["obj:" + x])))
        # dedos: o USD vem com 300 Nm; a Dex3 real fica na casa de 1-2 Nm
        ded = [i for i, x in enumerate(r.joint_names) if "_hand_" in x]
        r.write_joint_effort_limit_to_sim(torch.tensor([[2.4 if "thumb" in r.joint_names[i] else 1.2 for i in ded]] * len(KS), device=sim.device), joint_ids=ded); r.write_joint_stiffness_to_sim(20.0, joint_ids=ded); r.write_joint_damping_to_sim(1.0, joint_ids=ded)

    def recomeca():
        r.write_joint_state_to_sim(q, torch.zeros_like(q))
        for o in OBJ:
            L = np.array([l[o] for l in LUGAR]); g = np.radians(L[:, 3]) / 2
            P = np.c_[L[:, 0], L[:, 1], TAMPO + L[:, 2] + .002, np.cos(g), 0 * g, 0 * g, np.sin(g)]; P[:, :3] += orig
            cena[o].write_root_pose_to_sim(torch.tensor(P, dtype=torch.float32, device=sim.device))
            cena[o].write_root_velocity_to_sim(torch.zeros(len(KS), 6, device=sim.device))

    COL = min(len(KS), 5); CW, CH = (640, 360) if len(KS) <= 3 else (384, 216)      # grade do vídeo
    video = None
    if ACOES:
        recomeca()
        if a.video:
            video = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{CW * COL}x{2 * CH * ((len(KS) - 1) // COL + 1)}", "-r", "30", "-i", "-",
                                      "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart", a.video], stdin=subprocess.PIPE)
    if ACOES:      # mais perto e pela direita, para ver a mão
        olho, alvo_cam = [[-.25, 1.05 * LUGARES[k][2], 1.50] for k in KS], [[.36, -.10, 1.0]] * len(KS)
    else:
        olho, alvo_cam = [[-1.35, 1.35 * LUGARES[k][2], 1.80] for k in KS], [[.30, 0., .88]] * len(KS)
    G = lambda x: torch.tensor(np.array(x) + orig, dtype=torch.float32, device="cuda:0")
    if not a.sem_fora:
        cena["fora"].set_world_poses_from_view(G(olho), G(alvo_cam))
    n, t0 = 0, time.time(); tq = [t0]; prox = t0; fila_video = ThreadPoolExecutor(1); fila_le = ThreadPoolExecutor(1)

    fila, pend, TP = ThreadPoolExecutor(8), [], {}

    def tempo(x, t):
        nonlocal TP
        TP[x] = TP.get(x, 0) + time.time() - t; return time.time()

    def mostra(c, k, f, im):       # compressão em paralelo, fora do laço da física
        im = f(im) if f else im; b = jpeg(im); publica(f"{c}_{k}.jpg", b)
        if a.fotos and n == 45:
            Path(a.fotos).mkdir(parents=True, exist_ok=True); (Path(a.fotos) / f"{c}_{k}.jpg").write_bytes(b)

    def largada():
        """Já carregado e com a 1a imagem na página: espera os outros simuladores, para abrir um não travar os outros."""
        nome, quantos = a.largada.split(":"); P = VIVO / f"largada_{nome}"; P.mkdir(exist_ok=True); (P / str(os.getpid())).touch(); t = time.time()
        while (k := len(list(P.iterdir()))) < int(quantos) and time.time() - t < 600:
            estado(fase=f"pronto, esperando os outros ({k} de {quantos})", cozinhas={}); time.sleep(.2)
        print(f"LARGADA {k} de {quantos}, esperou {time.time() - t:.0f} s", flush=True)

    while app.is_running():
        if a.largada and n == 5:
            for x in pend:
                x.result()
            largada(); recomeca() if ACOES else None; n, t0, TP, tq = 0, time.time(), {}, [time.time()]; a.largada = ""
        if ACOES:
            f = n % FIM; alvo = q.clone()
            if f == 0 and n:
                recomeca()
            for e, T in enumerate(TRAJ):
                alvo[e, idj] = T[min(f, len(T) - 1)]
        else:
            alvo = q
        tt = time.time()
        r.set_joint_position_target(alvo); r.write_data_to_sim()      # só o robô tem comando; motores implícitos: o alvo vale para os 4 subpassos
        for i in range(a.passos):
            sim.step(render=False)
        tt = tempo('fisica', tt); sim.render(); tt = tempo('render', tt); cena.update(1 / 30); n += 1
        if len(pend) > 40:      # página atrasada: espera em vez de acumular
            for x in pend:
                x.result()
        pend = [x for x in pend if not x.done() or x.result()]; tt = tempo('espera_jpg', tt)
        fut = fila_le.submit(cams.le, cams.pega())
        extra = {}
        if a.com_fora:
            extra["fora"] = list(cena["fora"].data.output["rgb"][..., :3].contiguous().cpu().numpy())
        # página: só a câmera que está sendo olhada (quadro sim, quadro não); as outras 1x por segundo
        try:
            olhada = (VIVO / "olhando").read_text()
        except OSError:
            olhada = ""
        vai = lambda c: n % 30 == 1 or (a.fotos and n == 45) or (c == olhada and n % 2 == 0)
        def publica_cam(c, e, k, fut=fut, extra=extra):
            q_, Z = fut.result()
            if c == "head_depth":
                mostra(c, k, lambda z: publica_cabeca(colore_prof(z)), Z[e])
            else:
                mostra(c, k, publica_cabeca if c == "head_stereo_left" else None, {**q_, **extra}[c][e])
        for c in (*cams.NOMES, "head_depth", *extra):
            for e, k in enumerate(KS if vai(c) else []):
                pend.append(fila.submit(publica_cam, c, e, k))
        tt = tempo('copia', tt)
        POS = {o: cena[o].data.root_pos_w.cpu().numpy() - orig for o in OBJ}
        est = {} if n % 3 == 1 or n % 15 == 0 or n <= 2 else est
        for e, k in enumerate(KS if not est else []):
            fora = {}
            for o, (x, y, dz, _) in LUGAR[e].items():
                p = POS[o][e]; d = float(np.linalg.norm(p - (x, y, TAMPO + dz)) * 1000)
                if not d < 15:
                    fora[o] = round(d) if d < 1e6 else -1
            est[k] = {"fora_do_lugar_mm": fora}
            if ACOES:
                est[k]["acao"] = ACOES[e]
        if video:
            if n <= FIM:
                def quadro_video(fut=fut, extra=extra):
                  quadro = {**fut.result()[0], **extra}
                  T = np.zeros((2 * CH * ((len(KS) - 1) // COL + 1), CW * COL, 3), np.uint8)
                  for e, x in enumerate(ACOES):
                      y, z = 2 * CH * (e // COL), CW * (e % COL)
                      for i, c in enumerate(("fora" if a.com_fora else "head_panoramica", "head_stereo_left")):
                          T[y + i * CH:y + (i + 1) * CH, z:z + CW] = cv2.resize(quadro[c][e], (CW, CH), interpolation=cv2.INTER_AREA)
                      cv2.rectangle(T, (z, y), (z + CW, y + 26), (20, 20, 20), -1)
                      cv2.putText(T, f"{KS[e]}: {x}", (z + 8, y + 19), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
                  video.stdin.write(T.tobytes())
                fila_video.submit(quadro_video)
            else:
                fila_video.shutdown(); video.stdin.close(); video.wait(); video = None; print("VIDEO_OK", a.video, flush=True)
        if ACOES and n <= FIM and n % 15 == 0:
            for e, x in enumerate(ACOES):
                o = "chaleira" if "chaleira" in x else "copo"; p = cena[o].data.root_pos_w[e].cpu().numpy() - orig[e]; w = cena[o].data.root_quat_w[e].cpu().numpy()
                tomb = np.degrees(np.arccos(np.clip(1 - 2 * (w[1] ** 2 + w[2] ** 2), -1, 1))); er = (r.data.joint_pos - alvo)[e, idj].cpu().numpy()
                if n in (150, 180, 210, 240):
                    print(f"JUNTAS {KS[e]} t={n / 30:.1f}", {j[6:-6]: round(float(v), 3) for j, v in zip(A['juntas'], er) if abs(v) > .02}, flush=True)
                print(f"ACAO {x} t={n / 30:.1f} {o} {p.round(3).tolist()} tomb {tomb:.0f} erro braço {np.abs(er[:7]).max():.3f} dedos {r.data.joint_pos[e, idj][7:14].cpu().numpy().round(2).tolist()} fora {est[KS[e]]['fora_do_lugar_mm']}", flush=True)
        e_ = dict(fase="ao vivo", cozinhas=est, quadro=n, fps=round((len(tq) - 1) / max(tq[-1] - tq[0], 1e-6), 1)); tq = tq[-60:] + [time.time()]
        if n % 5 == 0:
            estado(**e_)
        tempo('resto', tt)
        if not video:      # ao vivo: relógio fixo de 30 quadros/s (tempo real); um quadro lento é recuperado nos seguintes
            prox = max(prox + 1 / 30, time.time() - .1); time.sleep(max(0, prox - time.time()))
        if n % 100 == 1:
            print("TEMPO ms/quadro", {x: round(v / n * 1000) for x, v in TP.items()}, flush=True)
            print("QUADRO", n, json.dumps(e_), flush=True)
        if a.fotos and n in (1, 3, 8, 20):
            print("ERRO", n, {j: round(float(v), 2) for j, v in zip(r.joint_names, (r.data.joint_pos - q)[0]) if abs(v) > .05}, flush=True)
        if n == 45:
            print("FOTOS_OK", json.dumps(e_), "erro junta", {j: round(float(v), 3) for j, v in zip(r.joint_names, (r.data.joint_pos - q).abs().max(0).values) if v > .03}, flush=True)


try:
    main()
except BaseException as ex:
    estado(fase=f"parou com erro: {type(ex).__name__}: {str(ex)[:200]}", cozinhas={}); raise
app.close()
