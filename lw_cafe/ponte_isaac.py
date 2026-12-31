"""O G1 da simulação visto pela rede como o robô real: mesmas portas, mensagens e limites do init do robô
(init_prometheus-vla.sh -> dex3_g1_server_v3_panico.py e servidor de câmeras). O executor roda sem mudar nada: --robo IP_DESTA_MÁQUINA.
    bash ponte.sh [COZINHA] [CORRENTE]        depois: python3 manda.py sorteia caneca | nota "pegar a caneca" | panico | rearma
  5555 PUB câmeras (head_stereo_left, head_depth)   6000 PULL braços e cintura    6001 PUB juntas     6002 PUB mãos
  6003 PULL dedos    6004 PUB modo    6006 PULL pânico e rearme    6007 PUB estado do pânico    6010 REP só da simulação (sorteia, nota)
Diferenças do real: pelvis fixa (não anda, 6005 ignorada), sem câmeras de punho, peso do braço já compensado (o tau recebido é ignorado).
Com LW_JEITO=2 (padrão do ponte_real.sh) a bancada fica na altura da mesa real e as mãos mandam pressão; --mesa_real põe os objetos onde estavam no cafe3."""
import argparse
import base64
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--cozinha", type=int, default=1); ap.add_argument("--corrente", default="caneca"); ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--semente", type=int, default=0); ap.add_argument("--fps", type=int, default=60, choices=(30, 60))      # quadros da simulação; a física é sempre 1/120 s e a porta 5555 sempre 30 por segundo
ap.add_argument("--vel_braco", type=float, default=.6); ap.add_argument("--kp_braco", type=float, default=80); ap.add_argument("--kp_punho", type=float, default=40)      # os três do init do robô
ap.add_argument("--vel_mao", type=float, default=5.0); ap.add_argument("--tau_mao", type=float, default=.6); ap.add_argument("--kp_mao", type=float, default=1.5)
ap.add_argument("--mesa_real", action="store_true", help="objetos nas posições medidas nas gravações reais do cafe3"); ap.add_argument("--sem_fora", action="store_true", help="desliga a câmera de fora");  AppLauncher.add_app_launcher_args(ap); ap.set_defaults(device="cpu"); a = ap.parse_args(); VIVO = Path("/dev/shm/lw_cafe"); VIVO.mkdir(exist_ok=True)


def publica(nome, dados):
    t = VIVO / f".{nome}.{os.getpid()}"; t.write_bytes(dados); os.replace(t, VIVO / nome)


def estado(**k): publica("estado_9.json", json.dumps({"nome": "ponte do robô", "pedidas": [1], "fora": not a.sem_fora, "t": time.time(), **k}).encode())


estado(fase="abrindo o Isaac Sim", cozinhas={}); app = AppLauncher(a).app
import cv2
import numpy as np
import torch
import zmq
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sim import PinholeCameraCfg
from isaaclab.sim import SimulationCfg, SimulationContext
import tarefas as T
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix
from cena import CamerasDoRobo, LUGARES, TAMPO, colore_prof, config, jpeg, poe_cozinha, publica_cabeca

_p = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
CORPO = [f"{l}_{x}_joint" for l in ("left", "right") for x in _p] + [f"waist_{x}_joint" for x in ("yaw", "roll", "pitch")] + [f"{l}_{x}_joint" for l in ("left", "right") for x in T._B]
MAO = {"left": [f"left_hand_{x}_joint" for x in ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")], "right": [f"right_hand_{x}_joint" for x in T._M]}
PUNHOS = (19, 20, 21, 26, 27, 28)


class Ponte:
    """Guarda o último comando já limitado e o último estado; os sockets rodam em linhas próprias."""
    def __init__(self):
        self.tato = None; self.lock = threading.RLock(); self.panico, self.motivo, self.n_desc = False, "", 0; self.q = np.zeros(29); self.dq = np.zeros(29); self.tau = np.zeros(29); self.mq = {l: np.zeros(7) for l in MAO}; self.mdq = {l: np.zeros(7) for l in MAO}; self.zera()

    def zera(self):
        """Ninguém mandou nada ainda: segura onde está."""
        self.alvo = self.q.copy(); self.pedido = self.q.copy(); self.kp, self.kd = np.full(29, 60.), np.full(29, 2.); self.malvo = {l: self.mq[l].copy() for l in MAO}; self.mped = {l: self.mq[l].copy() for l in MAO}; self.mkp, self.mkd = {l: np.full(7, a.kp_mao) for l in MAO}, {l: np.full(7, .2) for l in MAO}; self.kp[12:15], self.kd[12:15] = 300, 8; self.mudou = True

    def lowcmd(self, m):
        mc = m.get("data", m).get("motor_cmd", [])
        with self.lock:
            if self.panico:
                self.n_desc += 1; return
            for i in range(12, min(29, len(mc))):
                c = mc[i]
                if int(c.get("mode", 0)) == 1:
                    kp = float(c.get("kp", 0)); kp = kp if i < 15 else min(kp, a.kp_punho if i in PUNHOS else a.kp_braco); kd = float(c.get("kd", 0)); self.pedido[i] = float(c["q"])
                    if (kp, kd) != (self.kp[i], self.kd[i]): self.kp[i], self.kd[i], self.mudou = kp, kd, True

    def handcmd(self, m):
        l = "left" if "left" in m.get("topic", "") else "right"; mc = m["data"]["motor_cmd"][:7]
        with self.lock:
            if self.panico:
                self.n_desc += 1; return
            self.mped[l] = np.array([float(c["q"]) for c in mc]); self.mkp[l] = np.array([a.kp_mao if float(c.get("kp", 0)) > 0 else 0. for c in mc]); self.mudou = True      # aperto firme: o teto de torque é que protege

    def rearme(self, m):
        with self.lock:
            if m.get("panico"):
                self.panico, self.motivo = True, "pedido do PC"; self.pedido = self.alvo = self.q.copy(); self.mped = {l: self.mq[l].copy() for l in MAO}; self.malvo = {l: self.mq[l].copy() for l in MAO}; print("PÂNICO: tudo congelado", flush=True)
            elif m.get("rearmar"):
                self.panico, self.motivo = False, ""; print("REARMADO", flush=True)

    def avanca(self, dt):
        with self.lock:
            v = np.full(29, a.vel_braco); v[12] = .3; self.alvo = self.alvo + np.clip(self.pedido - self.alvo, -v * dt, v * dt)
            for l in MAO: self.malvo[l] = self.malvo[l] + np.clip(self.mped[l] - self.malvo[l], -a.vel_mao * dt, a.vel_mao * dt)

    def mensagens(self):
        with self.lock:
            ms = [{"q": float(self.q[i]), "dq": float(self.dq[i]), "tau_est": float(self.tau[i]), "temperature": [35, 35], "mode": 1} for i in range(29)] + [{"q": 0., "dq": 0., "tau_est": 0., "temperature": [0, 0], "mode": 0}] * 6
            low = {"topic": "rt/lowstate", "data": {"mode_pr": 0, "mode_machine": 5, "motor_state": ms, "imu_state": {"quaternion": [1., 0, 0, 0], "gyroscope": [0.] * 3, "accelerometer": [0, 0, 9.81], "rpy": [0.] * 3, "temperature": 35.}}}
            maos = [{"topic": f"rt/dex3/{l}/state", "data": {"side": l, "motor_state": [{"q": float(x), "dq": float(y), "tau_est": 0.} for x, y in zip(self.mq[l], self.mdq[l])], "press_sensor_state": pressao(self.tato[l]) if self.tato else []}} for l in MAO]
            pan = {"panico": self.panico, "motivo": self.motivo, "gpio": "ok", "botao_ok": True, "botao_solto_s": 99., "descartados": self.n_desc, "vel_braco": a.vel_braco, "kp_braco": a.kp_braco, "kp_punho": a.kp_punho, "t": time.time(), "sim": True}
        return low, maos, pan


def pressao(kpa):
    """9 almofadas em kPa -> press_sensor_state da Dex3: 12 canais por almofada, um deles vivo (repouso 100000, 1000 por kPa), os outros 30000."""
    return [{"pressure": [100000. + 1000. * float(k)] + [30000.] * 11, "temperature": [30.] * 12} for k in kpa]


CTX, P, PEDIDOS = zmq.Context.instance(), Ponte(), []


def sock(tipo, porta, hwm=5):
    s = CTX.socket(tipo); s.setsockopt(zmq.SNDHWM, hwm); s.setsockopt(zmq.LINGER, 0); s.bind(f"tcp://{a.host}:{porta}"); return s


def recebe():
    f = {sock(zmq.PULL, 6000): P.lowcmd, sock(zmq.PULL, 6003): P.handcmd, sock(zmq.PULL, 6005): lambda m: None, sock(zmq.PULL, 6006): P.rearme}; po = zmq.Poller(); [po.register(s, zmq.POLLIN) for s in f]
    while True:
        for s, _ in po.poll(100):
            try:
                f[s](json.loads(s.recv()))
            except Exception as e:
                print("comando inválido:", e, flush=True)


def transmite():
    low, maos, modo, pan = sock(zmq.PUB, 6001), sock(zmq.PUB, 6002), sock(zmq.PUB, 6004), sock(zmq.PUB, 6007); n = 0
    while True:
        l, m, p = P.mensagens(); low.send_string(json.dumps(l)); [maos.send_string(json.dumps(x)) for x in m]
        if n % 5 == 0: pan.send_string(json.dumps(p))
        if n % 50 == 0: modo.send_string(json.dumps({"robot_mode": "loco"}))
        n += 1; time.sleep(.01)


def atende():
    s = sock(zmq.REP, 6010)
    while True:
        m = s.recv_json(); ev = threading.Event(); r = {}; PEDIDOS.append((m, r, ev)); ev.wait(20); s.send_json(r or {"erro": "sem resposta"})


def main():
    sim = SimulationContext(SimulationCfg(dt=1 / 120, device=a.device, render_interval=120 // a.fps)); cfg = config(1, compensa_peso=True, colados=("coador",) if T.JEITO2 else ()); extra = () if a.sem_fora else ("fora",)
    if extra:      # de fora, pelo lado livre da cozinha, olhando a bancada em frente ao robô
        olho = torch.tensor([[-.55, 1.15 * LUGARES[a.cozinha][2], 1.60]]); g = quat_from_matrix(create_rotation_matrix_from_view(olho, torch.tensor([[.36, -.05, .98]]), "Z"))[0]
        cfg.fora = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/fora", spawn=PinholeCameraCfg(focal_length=19, clipping_range=(.05, 50)), init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(olho[0].tolist()), rot=tuple(g.tolist())))
    cena = InteractiveScene(cfg); o0 = cena.env_origins.cpu().numpy()[0]
    estado(fase=f"montando a cozinha {a.cozinha}", cozinhas={}); poe_cozinha(sim.stage, 0, a.cozinha, o0); sim.reset(); cams = CamerasDoRobo(1, extra); r = cena["robot"]; N = r.joint_names
    ic, im = [N.index(x) for x in CORPO], {l: [N.index(x) for x in MAO[l]] for l in MAO}; q0 = r.data.default_joint_pos.clone(); raiz = r.data.default_root_state[:, :7].clone(); base = np.zeros(3); rng = np.random.default_rng(a.semente or None); S = {}
    r.write_joint_effort_limit_to_sim(a.tau_mao, joint_ids=im["left"] + im["right"]); r.write_joint_armature_to_sim(.002, joint_ids=im["left"] + im["right"])      # o USD traz 0,1: com o kp da Dex3 os dedos balançavam como mola (29/12)

    TT = None
    if T.JEITO2:
        import tato; sen = cena["tato"]; A = T.MAO_ALCA; sd = np.sign([A[1], A[2], A[5], A[6], A[3], A[4]]); TT = tato.Tato(sen.body_names, T.XML, {"right": sd, "left": -sd}); ib = [r.body_names.index(x) for x in sen.body_names]; rt = np.random.default_rng(1)

    def POSE(o):
        g = T.Rz(-base[2]); M = np.zeros(9); T.mujoco.mju_quat2Mat(M, cena[o].data.root_quat_w[0].cpu().numpy().astype(float)); return g @ (cena[o].data.root_pos_w[0].cpu().numpy() - o0 - (base[0], base[1], 0)), g @ M.reshape(3, 3)

    def quat(R): q = np.zeros(4); T.mujoco.mju_mat2Quat(q, R.ravel()); return q

    def sorteia(cor, alca=None):
        L, ex, robo = T.sorteia(rng, cor)
        if a.mesa_real:      # diferença medida entre a mão nas gravações reais (cafe3) e na simulação, 29/12
            for o in ("coador",) + (("copo",) if cor == "chaleira" else ()): L[o][0] += .06; L[o][1] -= .08
            for o in ("chaleira", "base_eletrica"): L[o][0] += .01; L[o][1] -= .036
            if cor == "caneca":      # caneca: x 34-39, y -24 a -14 cm, alça para a esquerda
                alca = -90 if alca is None else alca; c = np.array([rng.uniform(.34, .39), rng.uniform(-.24, -.14), 0])
                while np.hypot(*(c[:2] - L["coador"][:2])) < .155 or np.hypot(*(c[:2] - L["chaleira"][:2])) < .18: c = np.array([rng.uniform(.34, .39), rng.uniform(-.24, -.14), 0])
                x = c - T.Rz(np.radians(alca)) @ T.CENTRO_COPO; L["copo"] = [x[0], x[1], 0, alca]
        if alca is not None:      # gira a caneca no lugar: -90 = alça para a esquerda, como na mesa real (o dataset da simulação usa -30 +- 25)
            x, y, h, g0 = L["copo"]; p = np.array([x, y, 0]) + (T.Rz(np.radians(g0)) - T.Rz(np.radians(alca))) @ T.CENTRO_COPO; L["copo"] = [p[0], p[1], h, alca]
        base[:] = robo; g = T.Rz(robo[2]); q = q0.clone()
        for l in "DE": q[0, [N.index(x) for x in T.JUNTAS[l][:7]]] = torch.tensor(T.INI[l], dtype=torch.float32)
        z = raiz.clone(); z[0, :3] = torch.tensor(np.array([robo[0], robo[1], T.PELVIS]) + o0); z[0, 3:7] = torch.tensor(quat(g)); r.write_root_pose_to_sim(z); r.write_joint_state_to_sim(q, torch.zeros_like(q))
        S["preso"] = None
        for o, (x, y, h, gg) in L.items():
            preso = T.JEITO2 and o == "coador"; p = g @ np.array([x, y, TAMPO + h + (0 if preso else .002)]) + (robo[0], robo[1], 0) + o0; z = torch.tensor([np.r_[p, quat(g @ T.Rz(np.radians(gg)))]], dtype=torch.float32); cena[o].write_root_pose_to_sim(z)
            if preso:
                S["preso"] = [z, 60]; continue      # objeto preso ignora a primeira mudança de lugar: repete por meio segundo
            cena[o].write_root_velocity_to_sim(torch.zeros(1, 6))
        E = T.Executor(POSE, rng); [setattr(E, k, np.array(v) if isinstance(v, list) else v) for k, v in ex.items()]; E.escorrega = 0.; S.update(E=E, traco=[], antes=None, cor=cor); cena.update(0); le(); P.zera()

    def le():
        d = r.data; q, v, t = d.joint_pos[0].cpu().numpy(), d.joint_vel[0].cpu().numpy(), d.applied_torque[0].cpu().numpy()
        with P.lock:
            P.q, P.dq, P.tau = q[ic].astype(float), v[ic].astype(float), t[ic].astype(float); P.mq = {l: q[im[l]].astype(float) for l in MAO}; P.mdq = {l: v[im[l]].astype(float) for l in MAO}
            if TT:
                k = tato.kpa(TT.le(sen.data.net_forces_w[0].cpu().numpy(), d.body_quat_w[0, ib].cpu().numpy()), rt); P.tato = {"left": k[:9], "right": k[9:]}

    def manda():
        q = q0.clone()
        with P.lock:
            q[0, ic[12:]] = torch.tensor(P.alvo[12:], dtype=torch.float32)
            for l in MAO: q[0, im[l]] = torch.tensor(P.malvo[l], dtype=torch.float32)
            if P.mudou:
                f = lambda x: torch.tensor(np.asarray(x)[None], dtype=torch.float32); P.mudou = False; r.write_joint_stiffness_to_sim(f(P.kp[15:]), joint_ids=ic[15:]); r.write_joint_damping_to_sim(f(P.kd[15:]), joint_ids=ic[15:])
                for l in MAO: r.write_joint_stiffness_to_sim(f(P.mkp[l]), joint_ids=im[l]); r.write_joint_damping_to_sim(f(P.mkd[l]), joint_ids=im[l])
        r.set_joint_position_target(q)

    def responde(m):
        k = m.get("cmd")
        if k == "sorteia":
            sorteia(m.get("corrente", "caneca"), m.get("alca")); return {"ok": True, "corrente": S["cor"]}
        if k == "marca":      # começo de uma tarefa: a nota compara com este instante
            S["antes"] = {o: POSE(o) for o in T.FIXOS}; S["traco"] = []; return {"ok": True}
        if k == "nota":
            n, mot, med = T.avalia(m["tarefa"], S["E"], S["antes"] or {o: POSE(o) for o in T.FIXOS}, S["traco"] or [(9, 9, 0)]); return {"nota": n, "motivo": mot, "medidas": med}
        if k == "poses":
            return {o: [POSE(o)[0].tolist(), POSE(o)[1].tolist()] for o in T.FIXOS}
        return {"erro": f"não conheço {k}"}

    r.write_joint_damping_to_sim(1000.0, joint_ids=[N.index("waist_yaw_joint")]); sorteia(a.corrente); [threading.Thread(target=f, daemon=True).start() for f in (recebe, transmite, atende)]
    img = sock(zmq.PUB, 5555, 2); cada = a.fps // 30; n, prox, t0, folga = 0, time.time(), time.time(), []
    fila, pend = ThreadPoolExecutor(1), None

    def solta(T, t, pagina):      # na 5555 o JPEG sai com vermelho e azul trocados, como no servidor de câmeras do robô: o executor desfaz
        q, Z = cams.le(T); cab = {"head_stereo_left": publica_cabeca(q["head_stereo_left"][0]), "head_depth": publica_cabeca(colore_prof(Z[0]))}
        img.send_string(json.dumps({"images": {k: base64.b64encode(jpeg(v[..., ::-1])).decode() for k, v in cab.items()}, "timestamps": {k: t for k in cab}, "servidor": {"versao": "ponte_isaac", "config": f"cozinha {a.cozinha}"}}))
        if pagina:      # página: 15 por segundo
            for k, v in {**cab, **{k: q[k][0] for k in ("head_panoramica",) + extra}}.items(): publica(f"{k}_1.jpg", jpeg(v))

    while app.is_running():
        while PEDIDOS:
            m, res, ev = PEDIDOS.pop(0)
            try:
                res.update(responde(m))
            except Exception as e:
                res.update(erro=f"{type(e).__name__}: {e}")
            ev.set()
        for i in range(120 // a.fps):
            if S.get("preso") and S["preso"][1] > 0: cena["coador"].write_root_pose_to_sim(S["preso"][0]); S["preso"][1] -= 1
            P.avanca(1 / 120); manda(); r.write_data_to_sim(); sim.step(render=False); cena.update(1 / 120); le()
        sim.render()
        if n % cada == 0 and (pend is None or pend.done()):      # câmeras do robô: 30 por segundo; cópia na placa aqui, o resto na outra linha
            pend and pend.result(); pend = fila.submit(solta, cams.pega(), time.time(), n // cada % 2 == 0)
        if S["cor"] == "chaleira" and n % cada == 0:
            p, R = POSE("chaleira"); b = p + R @ T.BICO; c = POSE("coador")[0]; S["traco"].append((np.hypot(*(b - c)[:2]), b[2] - TAMPO - T.BORDA, T.tombo(R)))
        n += 1; prox += 1 / a.fps; s = prox - time.time(); folga.append(s); time.sleep(max(0, s)); prox = max(prox, time.time() - .1)
        if n % 15 == 0: estado(fase="ao vivo", quadro=n, fps=round(15 / max(1e-3, time.time() - t0), 1), cozinhas={1: {"fora_do_lugar_mm": {}, "acao": "PÂNICO" if P.panico else "esperando ordens pelas portas do robô"}}); t0 = time.time()
        if n % 300 == 0: print("RITMO folga por quadro ms: mediana", round(float(np.median(folga)) * 1000, 1), "| pior 5%", round(float(np.percentile(folga, 5)) * 1000, 1), flush=True); folga = []


try:
    main()
except BaseException as ex:
    import traceback
    traceback.print_exc(); estado(fase=f"parou com erro: {type(ex).__name__}: {str(ex)[:200]}", cozinhas={}); os._exit(1)
