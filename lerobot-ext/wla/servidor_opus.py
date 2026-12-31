#!/usr/bin/env python
"""
SERVIDOR "OPUS" (21/12/2026): o Claude Opus 5.5 controla o Prometheus SOZINHO, sem WLA nem ER-1
=================================================================================================
Fala o MESMO protocolo websocket/msgpack do servidor do WLA (servidor_wla_dex3.py): o roda_wla_real.py e a cabine
(sobe_cabine_wla.sh) se ligam a ele sem mudar nada. A diferença é quem decide:

  * o executor consulta como sempre (a ~20 Hz) e recebe NA HORA um trecho de 30 passos que leva a mão direita do
    ponto MEDIDO até o ALVO atual, a --vel-cm cm/s (e os dedos até o fechamento pedido) — sem rede nenhuma, só
    interpolação; sem alvo, o trecho é "fica onde está";
  * em paralelo, uma thread conversa com o Opus 5.5 (API da Anthropic, tool use com imagens). A cada tarefa nova da
    cabine ele olha as câmeras e chama ferramentas:
        ver()                   câmera da cabeça (com a mão e o alvo desenhados) + punho direito + estado
        apontar(u, v)           pixel da câmera da cabeça -> x, y, z na pelvis (profundidade da D435i + calibração)
        mover_mao(x, y, z)      alvo absoluto da mão direita (cm, pelvis); espera chegar (ou parar)
        ajustar_mao(dx, dy, dz) alvo relativo à posição medida
        girar_mao(r, p, y)      gira a mão (graus, eixos da pelvis), no máx. 30° por vez
        dedos(fechamento)       0 = aberta .. 1 = fechada; devolve a pressão das almofadas
        concluir(sucesso, ...)  fim da tarefa (a mão fica onde está)
A segurança é a de sempre: a caixa da mão, o passo máximo, a força dos dedos e o cogumelo ficam no executor.

    # na PGX: PARE o servidor do WLA (ele usa a mesma porta 8601) e suba este no lugar
    pkill -f "servidor_wla_[d]ex3"; cd ~/DEV/unifolm-wla && ~/miniforge3/envs/wla/bin/python \\
        ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/servidor_opus.py --port 8601
    # depois a cabine, sem ER-1 e sem os ajustes do executor feitos para o WLA
    TERMINOU=0 FALA=0 bash lerobot-ext/wla/sobe_cabine_wla.sh --segura-fechada 0 --colocar-z-max 999

Credencial: `ant auth login` (ou ANTHROPIC_API_KEY) na PGX. As imagens das câmeras vão para a API da Anthropic.
"""
import argparse
import asyncio
import base64
import json
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, os.path.join(os.getcwd(), "model_server"))
from tools import msgpack_numpy  # noqa: E402  (model_server/tools do unifolm-wla: o mesmo do executor)
import websockets.asyncio.server as ws_server  # noqa: E402

MODELO = "claude-opus-5-5"
T_TRECHO, HZ = 30, 20.0
DATA_KEYS = [
    "observation.images.cam_left_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist",
    "observation.state.left_ee_6d", "observation.state.right_ee_6d", "observation.state.lower_body",
    "observation.state.left_fig6d", "observation.state.right_fig6d",
    "observation.state.left_pressure", "observation.state.right_pressure",
    "action.left_ee_rpy", "action.right_ee_rpy", "action.left_fig6d", "action.right_fig6d",
    "action.lower_body", "action.base_command", "action.pivot",
]
FAIXA_PROF = (0.3, 1.2)   # head_depth = TURBO de 1/Z em 0,3-1,2 m (profundidade_hibrida.colore)


def ultimo(a):
    a = np.asarray(a)
    return a[-1] if a.ndim in (2, 4) else a


def ee9_para_pR(e9):
    """xyz + rot6d (duas primeiras colunas, [R00,R10,R20,R01,R11,R21]) -> p (3,), R (3,3)."""
    e9 = np.asarray(e9, float).ravel()
    a, b = e9[3:6], e9[6:9]
    c0 = a / np.linalg.norm(a)
    b = b - c0 * (c0 @ b)
    c1 = b / np.linalg.norm(b)
    return e9[:3].copy(), np.stack([c0, c1, np.cross(c0, c1)], axis=1)


class Profundidade:
    """Desfaz o TURBO do head_depth: cor -> 1/Z -> Z (m). Preto = sem medida."""

    def __init__(self, faixa=FAIXA_PROF):
        self.perto, self.longe = faixa
        self.lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0, :].astype(float)

    def z(self, bgr, u, v, raio=4):
        h, w = bgr.shape[:2]
        u0, u1 = max(0, int(u) - raio), min(w, int(u) + raio + 1)
        v0, v1 = max(0, int(v) - raio), min(h, int(v) + raio + 1)
        pix = bgr[v0:v1, u0:u1].reshape(-1, 3).astype(float)
        pix = pix[pix.sum(1) > 30]   # tira o preto (sem medida)
        if len(pix) < 5:
            return None
        idx = np.argmin(((pix[:, None, :] - self.lut[None]) ** 2).sum(-1), axis=1)
        inv = 1.0 / self.longe + (idx / 255.0) * (1.0 / self.perto - 1.0 / self.longe)
        return float(np.median(1.0 / inv))


class Estado:
    """O que chegou na última consulta do executor e o alvo que o Opus pediu."""

    def __init__(self):
        self.trava = threading.Lock()
        self.obs, self.t_obs, self.tarefa = None, 0.0, ""
        self.alvo_p, self.alvo_R, self.alvo_dedos = None, None, None
        self.alvo_yaw = None   # 28/12: giro da cintura (rad), girar_tronco
        self.p0, self.t0 = None, 0.0   # 28/12: início do movimento (o caminho anda no TEMPO, não a partir do medido)
        self.R0 = self.tR0 = self.yaw0 = self.ty0 = self.f0 = self.tf0 = None   # idem: giro da mão, cintura, dedos
        self.vel = 0.05

    def medido(self):
        with self.trava:
            o = self.obs
        if o is None:
            return None
        p, R = ee9_para_pR(ultimo(o["observation.state.right_ee_6d"]))
        dedos = np.asarray(ultimo(o.get("observation.state.right_fig6d", np.zeros(6))), float).ravel()
        press = o.get("observation.state.right_pressure")
        press = None if press is None else np.asarray(ultimo(press), float).ravel()
        return {"p": p, "R": R, "dedos": dedos, "pressao": press,
                "lower": np.asarray(ultimo(o["observation.state.lower_body"]), float).ravel()}


class ServidorOpus:
    def __init__(self, a):
        self.a = a
        self.est = Estado()
        self.est.vel = a.vel_cm / 100.0
        self.prof = Profundidade()
        self.cam, self.fk = None, None
        try:
            from fk_g1 import FK
            from servo_er1 import Camera, torso_na_pelvis
            self.fk, self.cam, self.torso = FK(), Camera.carrega(a.camera), torso_na_pelvis
            print(f"📷 calibração da cabeça: {a.camera}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"⚠️  sem calibração da câmera ({e}): apontar() e o desenho da mão ficam desligados", flush=True)
        self.agente = None
        self.ctrl = Controle(self)
        self.log = open(Path.home() / "opus_robo.log", "a")
        self.log_trava = threading.Lock()
        threading.Thread(target=self._http_ferramentas, daemon=True, name="http").start()

    def diz(self, texto):
        linha = f"[{time.strftime('%H:%M:%S')}] {texto}"
        print(linha, flush=True)
        with self.log_trava:
            self.log.write(linha + "\n")
            self.log.flush()

    def _http_ferramentas(self):
        """POST /ferramenta {"nome", "entrada"} -> {"resultado", "erro"}; GET /tarefa. Só para a própria máquina
        (o mcp_robo.py do Claude Code fala com isto)."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj, cod=200):
                d = json.dumps(obj, ensure_ascii=False).encode()
                self.send_response(cod)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(d)))
                self.end_headers()
                self.wfile.write(d)

            def do_GET(self):
                if self.path.startswith("/tarefa"):
                    return self._json({"tarefa": srv.est.tarefa, "executor_vivo": time.time() - srv.est.t_obs < 3,
                                       "estado": srv.texto_estado()})
                self._json({"erro": "rota desconhecida"}, 404)

            def do_POST(self):
                if not self.path.startswith("/ferramenta"):
                    return self._json({"erro": "rota desconhecida"}, 404)
                n = int(self.headers.get("Content-Length", 0))
                pedido = json.loads(self.rfile.read(n) or b"{}")
                nome, inp = pedido.get("nome", ""), pedido.get("entrada") or {}
                srv.diz(f"🔧 {nome}({json.dumps(inp, ensure_ascii=False)})")
                if nome == "_fala" and hasattr(srv, "le_resposta"):      # 30/12: a resposta escrita do Claude sai em voz alta, mesmo com o executor parado
                    return self._json({"resultado": srv.le_resposta(str(inp.get("texto", ""))), "erro": False})
                if time.time() - srv.est.t_obs > 3:
                    return self._json({"resultado": "o executor não está consultando: suba a cabine e dê uma tarefa",
                                       "erro": True})
                try:
                    r = srv.ctrl.executa(nome, inp)
                    if isinstance(r, str):
                        srv.diz(f"   ↳ {r[:300]}")
                    self._json({"resultado": r, "erro": False})
                except Exception as ex:  # noqa: BLE001
                    self._json({"resultado": f"erro: {ex!r}", "erro": True})

        ThreadingHTTPServer(("127.0.0.1", self.a.porta_ferramentas), H).serve_forever()

    # ── protocolo do WLA ───────────────────────────────────────────────────
    @property
    def metadata(self):
        return {"env": "opus_5_5_prometheus", "ckpt_path": MODELO, "data_keys": DATA_KEYS,
                "action_chunk_size": T_TRECHO, "available_unnorm_keys": ["opus"], "default_unnorm_key": "opus",
                "maos": "dex3_fig6d", "tato": True}

    def get_action(self, obs):
        frase = str(obs.get("instruction", "") or "").strip()
        with self.est.trava:
            self.est.obs, self.est.t_obs = obs, time.time()
        self._tarefa(frase)
        return self._trecho(obs)

    def _trecho(self, obs):
        e = self.est
        p, R = ee9_para_pR(ultimo(obs["observation.state.right_ee_6d"]))
        pl, Rl = ee9_para_pR(ultimo(obs["observation.state.left_ee_6d"]))
        dedos_m = np.asarray(ultimo(obs.get("observation.state.right_fig6d", np.zeros(6))), float).ravel()
        dedos_l = np.asarray(ultimo(obs.get("observation.state.left_fig6d", np.zeros(6))), float).ravel()
        lower = np.asarray(ultimo(obs["observation.state.lower_body"]), np.float32).ravel()
        with e.trava:
            alvo_p, alvo_R, alvo_d, vel = e.alvo_p, e.alvo_R, e.alvo_dedos, e.vel
            alvo_yaw, p0, t0 = e.alvo_yaw, e.p0, e.t0
            R0, tR0, yaw0, ty0, f0, tf0 = e.R0, e.tR0, e.yaw0, e.ty0, e.f0, e.tf0
        agora = time.time()
        k = (np.arange(T_TRECHO) + 1) / HZ                         # instantes do trecho (s)
        if alvo_p is None:
            P = np.repeat(p[None], T_TRECHO, 0)
        elif p0 is not None:
            # 28/12: o ponto comandado corre no TEMPO desde o início do movimento (p0 -> alvo a vel). Antes cada trecho
            # partia da mão MEDIDA: o alvo ficava sempre ~0,3 cm à frente dela e, com o kp baixo da ponte, o erro
            # não vencia o peso do braço (a mão empacava em y -33 cm no sim).
            d = alvo_p - p0
            n = np.linalg.norm(d)
            P = p0[None] + (d / max(n, 1e-9))[None] * np.minimum(n, vel * (time.time() - t0 + k))[:, None]
        else:
            d = alvo_p - p
            n = np.linalg.norm(d)
            P = p[None] + (d / max(n, 1e-9))[None] * np.minimum(n, vel * k)[:, None]
        if alvo_R is None:
            rpy = np.repeat(Rotation.from_matrix(R).as_euler("xyz")[None], T_TRECHO, 0)
        else:   # 28/12: no TEMPO desde R0 (antes do R medido: o giro ficava sempre ~1° à frente e não vencia o peso)
            Ri = R0 if R0 is not None else R
            ki = (agora - tR0 + k) if R0 is not None else k
            rel = Rotation.from_matrix(alvo_R @ Ri.T).as_rotvec()
            ang = np.linalg.norm(rel)
            frac = np.minimum(1.0, np.radians(self.a.vel_graus) * ki / max(ang, 1e-9))
            rpy = np.stack([(Rotation.from_rotvec(rel * f) * Rotation.from_matrix(Ri)).as_euler("xyz") for f in frac])
        if alvo_d is None:
            F = np.repeat(dedos_m[None], T_TRECHO, 0)
        else:
            fi = f0 if f0 is not None else dedos_m   # 28/12: no TEMPO desde f0 (do medido, os dedos mal andavam)
            ki = (agora - tf0 + k) if f0 is not None else k
            F = fi[None] + (alvo_d - fi)[None] * np.minimum(1.0, ki / 1.0)[:, None]   # 1 s para fechar
        dir_ = np.concatenate([P, rpy], 1).astype(np.float32)
        esq = np.repeat(np.concatenate([pl, Rotation.from_matrix(Rl).as_euler("xyz")])[None], T_TRECHO, 0)
        low = np.repeat(lower[None], T_TRECHO, 0)
        if alvo_yaw is not None:   # 28/12: a cintura gira até o yaw pedido (o executor limita e vai devagar)
            yi = yaw0 if yaw0 is not None else lower[12]
            ki = (agora - ty0 + k) if yaw0 is not None else k
            dy = alvo_yaw - yi
            low[:, 12] = yi + np.sign(dy) * np.minimum(abs(dy), np.radians(self.a.vel_graus) * ki)
        base = np.zeros((T_TRECHO, 4), np.float32)
        piv = np.zeros((T_TRECHO, 7), np.float32)
        piv[:, 3], piv[:, 4], piv[:, 5] = lower[12], lower[14], lower[13]
        return {"action.right_ee_rpy": dir_[None], "action.left_ee_rpy": esq.astype(np.float32)[None],
                "action.right_fig6d": np.clip(F, 0, 1).astype(np.float32)[None],
                "action.left_fig6d": np.repeat(dedos_l[None], T_TRECHO, 0).astype(np.float32)[None],
                "action.lower_body": low[None], "action.base_command": base[None], "action.pivot": piv[None]}

    def _tarefa(self, frase):
        e = self.est
        if frase == e.tarefa:
            return
        e.tarefa = frase
        if self.agente is not None:
            self.agente.cancela()
        self.ctrl.parar.set()
        with e.trava:
            e.alvo_p = e.alvo_R = e.alvo_dedos = e.alvo_yaw = e.p0 = e.R0 = e.yaw0 = e.f0 = None   # tarefa nova ou parada: fica onde está
        self.agente, self.ctrl = None, Controle(self)
        if frase:
            self.diz(f"📋 tarefa da cabine: {frase!r} (cérebro: {self.a.cerebro})")
            if self.a.cerebro == "api":
                self.agente = AgenteOpus(self, frase, self.ctrl)
            elif self.a.cerebro == "claude-code":
                self.agente = AgenteClaudeCode(self, frase, self.ctrl)
            if self.agente is not None:
                self.agente.start()

    # ── visão ──────────────────────────────────────────────────────────────
    def _q29(self, lower):
        q = np.zeros(29)
        q[:15] = lower[:15]
        return q

    def px(self, P, lower):
        if self.cam is None:
            return None
        R_tp, p_tp = self.torso(self.fk, self._q29(lower))
        u = self.cam.projeta(P, R_tp, p_tp)
        return u if np.all(np.isfinite(u)) else None

    def ponto_3d(self, u, v):
        with self.est.trava:
            o = self.est.obs
        if o is None or self.cam is None:
            return None, "sem calibração ou sem observação"
        lower = np.asarray(ultimo(o["observation.state.lower_body"]), float).ravel()
        R_tp, p_tp = self.torso(self.fk, self._q29(lower))
        prof = o.get("observation.images.head_depth")
        Z = self.prof.z(ultimo(prof)[..., ::-1], u, v) if prof is not None else None   # RGB do protocolo -> BGR (a LUT é do cv2)
        if Z is None:
            return None, "sem profundidade medida nesse pixel (preto na profundidade, ou fora de 0,3-1,2 m)"
        c = self.cam
        if c.dist is not None:
            K = np.array([[c.f, 0, c.cx], [0, c.f, c.cy], [0, 0, 1.0]])
            x, y = cv2.undistortPoints(np.array([[[float(u), float(v)]]]), K, c.dist)[0, 0]
        else:
            x, y = (u - c.cx) / c.f, (v - c.cy) / c.f
        P_c = np.array([x, y, 1.0]) * Z
        P_t = c.R_ct.T @ (P_c - c.t_ct)
        return p_tp + R_tp @ P_t, f"profundidade {Z * 100:.0f} cm"

    def imagens(self):
        """Cabeça com a mão medida (vermelho) e o alvo (verde) desenhados + régua de pixels; punho direito."""
        with self.est.trava:
            o = self.est.obs
            alvo = None if self.est.alvo_p is None else self.est.alvo_p.copy()
        if o is None:
            return []
        m = self.est.medido()
        if m is None:
            return []
        cab = np.ascontiguousarray(ultimo(o["observation.images.cam_left_high"])[..., ::-1])   # RGB do protocolo -> BGR (cv2)
        h, w = cab.shape[:2]
        for x in range(0, w, 80):
            cv2.line(cab, (x, 0), (x, 8), (255, 255, 255), 1)
            cv2.putText(cab, str(x), (x + 2, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        for y in range(0, h, 80):
            cv2.line(cab, (0, y), (8, y), (255, 255, 255), 1)
            cv2.putText(cab, str(y), (10, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        for P, cor, nome in ((m["p"], (0, 0, 255), "mao"), (alvo, (0, 255, 0), "alvo")):
            u = None if P is None else self.px(P, m["lower"])
            if u is not None:
                cv2.circle(cab, (int(u[0]), int(u[1])), 7, cor, 2)
                cv2.putText(cab, nome, (int(u[0]) + 9, int(u[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, cor, 1)
        saida = [("cabeça (640x480; régua em pixels; círculo vermelho = mão direita medida, verde = alvo)", cab)]
        if "observation.images.cam_right_wrist" in o:
            saida.append(("punho direito (câmera presa à mão direita)", np.ascontiguousarray(ultimo(o["observation.images.cam_right_wrist"])[..., ::-1])))
        return saida

    def texto_estado(self):
        m = self.est.medido()
        if m is None:
            return "sem observação ainda"
        rpy = np.degrees(Rotation.from_matrix(m["R"]).as_euler("xyz"))
        s = (f"mão direita (cm, pelvis: x frente, y esquerda, z cima): {np.round(m['p'] * 100, 1).tolist()} | "
             f"orientação rpy (graus): {np.round(rpy).tolist()} | dedos 0..1: {np.round(m['dedos'], 2).tolist()}")
        if m["pressao"] is not None:
            s += f" | pressão das 9 almofadas (kPa acima do repouso): {np.round(m['pressao'], 1).tolist()}"
        with self.est.trava:
            if self.est.alvo_p is not None:
                s += f" | alvo: {np.round(self.est.alvo_p * 100, 1).tolist()}"
        return s

    # ── websocket ──────────────────────────────────────────────────────────
    async def _handler(self, websocket):
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self.metadata))
        print(f"🔌 executor conectado: {websocket.remote_address}", flush=True)
        while True:
            try:
                msg = msgpack_numpy.unpackb(await websocket.recv())
                tipo = msg["type"]
                if tipo == "get_action":
                    resp = self.get_action(msg["obs"])
                elif tipo in ("policy_reset", "update_dataset"):
                    resp = {}
                elif tipo == "obs_chunk":
                    continue
                else:
                    resp = None
                await websocket.send(packer.pack(resp))
            except Exception as e:  # noqa: BLE001
                if e.__class__.__name__ == "ConnectionClosedOK" or "ConnectionClosed" in e.__class__.__name__:
                    print("🔌 executor desconectou", flush=True)
                    self._tarefa("")
                    break
                await websocket.send(traceback.format_exc())
                raise

    def run(self):
        async def _serve():
            async with ws_server.serve(self._handler, self.a.host, self.a.port, compression=None, max_size=None,
                                       ping_interval=None, ping_timeout=None) as s:
                await s.serve_forever()
        print(f"🤖 servidor Opus 5.5 (protocolo do WLA Dex3) | ws://{self.a.host}:{self.a.port} | log ~/opus_robo.log",
              flush=True)
        asyncio.run(_serve())


SISTEMA = """Você controla o braço e a mão direita do Prometheus, um humanoide Unitree G1 com mãos Dex3 de três dedos
(polegar, indicador, médio), em pé diante de uma mesa do LCAD/UFES. Você não comanda juntas: você dá ALVOS para a mão
direita e um controlador de baixo nível leva a mão até lá devagar e com segurança (limites de caixa, velocidade e força).

Referencial (pelvis do robô, em centímetros): x para a FRENTE, y para a ESQUERDA do robô, z para CIMA. A mão direita
começa por volta de x 25..35, y -20..-40, z 10..25. A mesa fica à frente; os objetos costumam estar em x 30..55.
A mão alcança com folga até uns 25 cm do ponto de partida; alvos fora disso são cortados pelo controlador.

Câmeras: a da CABEÇA (vista de cima, de frente) vem com uma régua de pixels e com a mão direita medida (círculo
vermelho) e o alvo atual (verde) projetados — use isso para conferir se a calibração está certa e corrigir aos poucos.
A do PUNHO direito está presa à mão e mostra o que fica logo à frente dos dedos.

Ferramentas: ver() para olhar; apontar(u, v) converte um pixel da câmera da cabeça em x, y, z (pela profundidade
medida; erra ~1-3 cm, menos no centro da imagem); mover_mao / ajustar_mao / girar_mao para a mão; dedos(f) para fechar
(0 aberta, 1 fechada; com objeto na mão a pressão nas almofadas sobe); concluir() ao terminar ou se for impossível.

Como trabalhar:
- Olhe primeiro (ver), ache o objeto, use apontar() na base/meio dele e planeje em poucos movimentos.
- Aproxime em ETAPAS: primeiro um ponto 8-10 cm antes do objeto, confira na imagem (e no punho), depois avance.
- Para pegar a caneca branca: mão aberta, chegue pelo lado com a palma voltada para ela, envolva o corpo da caneca
  (não a alça) mais ou menos na metade da altura, feche (dedos 0,8-1,0), confira a pressão, levante uns 10 cm.
- Para colocar: leve acima do lugar, desça até apoiar (a mão para de descer), abra e recue/suba.
- Após cada movimento confira com ver(). Se algo deu errado, corrija com ajustar_mao em passos de 1-5 cm.
- Seja econômico: cada chamada custa alguns segundos. Não descreva demais; aja.
- Segurança: não bata na mesa com força (desça devagar, em passos pequenos perto dela), não aperte por muito tempo
  objetos frágeis, e se ficar inseguro pare (concluir com sucesso=false e explique)."""

FERRAMENTAS = [
    {"name": "ver", "description": "Imagens atuais (cabeça com mão/alvo desenhados, punho direito) e o estado da mão.",
     "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}},
    {"name": "apontar", "description": "Converte um pixel (u = coluna, v = linha) da câmera da CABEÇA (640x480) em "
     "x, y, z em cm no referencial da pelvis, pela profundidade medida.",
     "input_schema": {"type": "object", "properties": {"u": {"type": "number"}, "v": {"type": "number"}},
                      "required": ["u", "v"], "additionalProperties": False}},
    {"name": "mover_mao", "description": "Leva a mão direita até x, y, z (cm, pelvis), em linha reta, e espera chegar "
     "(ou parar). velocidade_cm_s opcional (padrão 5, máx. 8; perto de objetos use 2-3).",
     "input_schema": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"},
                      "z": {"type": "number"}, "velocidade_cm_s": {"type": "number"}},
                      "required": ["x", "y", "z"], "additionalProperties": False}},
    {"name": "ajustar_mao", "description": "Move a mão direita dx, dy, dz cm a partir da posição MEDIDA agora.",
     "input_schema": {"type": "object", "properties": {"dx": {"type": "number"}, "dy": {"type": "number"},
                      "dz": {"type": "number"}, "velocidade_cm_s": {"type": "number"}},
                      "required": ["dx", "dy", "dz"], "additionalProperties": False}},
    {"name": "girar_mao", "description": "Gira a mão direita em torno dos eixos da pelvis (graus; roll em x, pitch em y, "
     "yaw em z), no máximo 30 graus por eixo por chamada.",
     "input_schema": {"type": "object", "properties": {"roll": {"type": "number"}, "pitch": {"type": "number"},
                      "yaw": {"type": "number"}}, "required": ["roll", "pitch", "yaw"], "additionalProperties": False}},
    {"name": "girar_tronco", "description": "Gira a CINTURA (yaw) até 'graus' (absoluto; + = para a esquerda, "
     "-30..30). Use quando a mão direita não alcança um objeto mais para o centro/esquerda: girar para a esquerda "
     "leva o ombro direito para a frente e para dentro. A mão tenta manter o alvo na pelvis.",
     "input_schema": {"type": "object", "properties": {"graus": {"type": "number"}},
                      "required": ["graus"], "additionalProperties": False}},
    {"name": "dedos", "description": "Fecha a mão direita até 'fechamento' (0 = aberta, 1 = fechada) em ~1 s e devolve "
     "os dedos medidos e a pressão das almofadas.",
     "input_schema": {"type": "object", "properties": {"fechamento": {"type": "number"}},
                      "required": ["fechamento"], "additionalProperties": False}},
    {"name": "concluir", "description": "Termina a tarefa. A mão fica onde está.",
     "input_schema": {"type": "object", "properties": {"sucesso": {"type": "boolean"}, "resumo": {"type": "string"}},
                      "required": ["sucesso", "resumo"], "additionalProperties": False}},
]
for _f in FERRAMENTAS:
    _f["strict"] = True


def _jpg_b64(bgr, q=85):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.standard_b64encode(buf.tobytes()).decode()


class Controle:
    """As ferramentas do robô (ver, apontar, mover_mao, ...). Uma por tarefa; parar = a tarefa acabou/foi trocada."""

    def __init__(self, srv):
        self.srv, self.parar = srv, threading.Event()

    def diz(self, texto):
        self.srv.diz(texto)

    def _espera_chegar(self, limite_s=15.0):
        e, t0, ult, parado = self.srv.est, time.time(), None, 0
        while time.time() - t0 < limite_s and not self.parar.is_set():
            time.sleep(0.25)
            if time.time() - e.t_obs > 3.0:
                return "o executor parou de consultar: a mão não está sendo comandada"
            m = e.medido()
            with e.trava:
                alvo = e.alvo_p
            if m is None or alvo is None:
                break
            dist = np.linalg.norm(alvo - m["p"])
            if dist < 0.008:
                return f"chegou (erro {dist * 100:.1f} cm)"
            if ult is not None and np.linalg.norm(m["p"] - ult) < 0.001:
                parado += 1
                if parado >= 8:   # 2 s sem sair do lugar: bateu em algo, ou o limite da caixa / da IK
                    return (f"PAROU a {dist * 100:.1f} cm do alvo (encostou em algo, ou o alvo está fora do alcance "
                            "/ da caixa de segurança)")
            else:
                parado = 0
            ult = m["p"]
        return "tempo esgotado antes de chegar" if not self.parar.is_set() else "tarefa interrompida"

    def _alvo(self, p_m, vel):
        e = self.srv.est
        p0 = e.medido()["p"].copy()   # fora da trava (medido() também pega a trava)
        with e.trava:
            e.alvo_p = np.asarray(p_m, float)
            e.p0, e.t0 = p0, time.time()
            e.vel = float(np.clip(vel if vel else self.srv.a.vel_cm, 0.5, 8.0)) / 100.0
        r = self._espera_chegar()
        return f"{r}. {self.srv.texto_estado()}"

    def executa(self, nome, inp):
        e = self.srv.est
        if nome == "ver":
            blocos = [{"type": "text", "text": self.srv.texto_estado()}]
            for legenda, img in self.srv.imagens():
                blocos.append({"type": "text", "text": legenda})
                blocos.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                            "data": _jpg_b64(img)}})
            return blocos
        if nome == "apontar":
            P, info = self.srv.ponto_3d(inp["u"], inp["v"])
            if P is None:
                return f"não deu: {info}"
            return f"x, y, z = {np.round(P * 100, 1).tolist()} cm ({info})"
        if nome == "mover_mao":
            return self._alvo([inp["x"] / 100, inp["y"] / 100, inp["z"] / 100], inp.get("velocidade_cm_s"))
        if nome == "ajustar_mao":
            m = e.medido()
            return self._alvo(m["p"] + np.array([inp["dx"], inp["dy"], inp["dz"]]) / 100, inp.get("velocidade_cm_s"))
        if nome == "girar_mao":
            m = e.medido()
            g = np.clip([inp["roll"], inp["pitch"], inp["yaw"]], -30, 30)
            with e.trava:
                base = e.alvo_R if e.alvo_R is not None else m["R"]
                e.R0, e.tR0 = m["R"].copy(), time.time()
                e.alvo_R = Rotation.from_euler("xyz", g, degrees=True).as_matrix() @ base
                if e.alvo_p is None:
                    e.alvo_p = m["p"].copy()
            time.sleep(max(np.abs(g)) / self.srv.a.vel_graus + 0.8)
            return self.srv.texto_estado()
        if nome == "girar_tronco":
            m = e.medido()
            g = float(np.clip(inp["graus"], -30, 30))
            with e.trava:
                e.yaw0, e.ty0 = float(m["lower"][12]), time.time()
                e.alvo_yaw = np.radians(g)
                if e.alvo_p is None:
                    e.alvo_p = m["p"].copy()
            time.sleep(abs(np.radians(g) - m["lower"][12]) / np.radians(self.srv.a.vel_graus) + 1.5)
            return f"cintura yaw medido {np.degrees(e.medido()['lower'][12]):.1f}° (pedido {g:.0f}°). " + self.srv.texto_estado()
        if nome == "dedos":
            f = float(np.clip(inp["fechamento"], 0.0, 1.0))
            m = e.medido()   # fora da trava (medido() também pega a trava)
            with e.trava:
                e.f0, e.tf0 = np.asarray(m["dedos"], float).copy(), time.time()
                e.alvo_dedos = np.full(6, f)
                if e.alvo_p is None:   # segura o braço onde está enquanto fecha
                    e.alvo_p = m["p"].copy()
            time.sleep(1.6)
            return self.srv.texto_estado()
        if nome == "concluir":
            if self.srv.a.cerebro != "nenhum":   # no modo conversa a mesma tarefa continua valendo
                self.parar.set()
            self.diz(f"🏁 {'SUCESSO' if inp.get('sucesso') else 'NÃO conseguiu'}: {inp.get('resumo')}")
            return "ok"
        return f"ferramenta desconhecida: {nome}"

class AgenteOpus(threading.Thread):
    """Cérebro 'api': o laço de ferramentas pela API da Anthropic (precisa de chave)."""

    def __init__(self, srv, frase, ctrl):
        super().__init__(daemon=True, name="opus")
        self.srv, self.frase, self.ctrl = srv, frase, ctrl
        self.parar = ctrl.parar
        self.custo = {"in": 0, "out": 0, "cache": 0}

    def cancela(self):
        self.parar.set()

    def diz(self, texto):
        self.srv.diz(texto)

    def executa(self, nome, inp):
        return self.ctrl.executa(nome, inp)

    # laço -----------------------------------------------------------------
    def run(self):
        try:
            import anthropic
        except ImportError:
            self.diz("❌ falta o pacote anthropic:  pip install anthropic")
            return
        a = self.srv.a
        cliente = anthropic.Anthropic()
        self.diz(f"🧠 Opus: nova tarefa: {self.frase!r}")
        msgs = [{"role": "user", "content": [{"type": "text", "text": f"Tarefa: {self.frase}"}]
                 + self.executa("ver", {})}]
        usa_fallback, sem_cache, t0, chamadas = True, False, time.time(), 0
        while not self.parar.is_set():
            if time.time() - self.srv.est.t_obs > 5.0:
                self.diz("⏹️  o executor parou de consultar (parar na cabine?): o Opus para também")
                break
            if time.time() - t0 > a.max_s or chamadas >= a.max_chamadas:
                self.diz(f"⏹️  limite da tarefa ({a.max_s:.0f} s / {a.max_chamadas} chamadas): fica onde está")
                break
            pedido = dict(model=MODELO, max_tokens=16000, system=SISTEMA, tools=FERRAMENTAS, messages=msgs,
                          output_config={"effort": a.esforco})
            if not sem_cache:
                pedido["cache_control"] = {"type": "ephemeral"}
            try:
                if usa_fallback:
                    resp = cliente.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                                                        **pedido)
                else:
                    resp = cliente.messages.create(**pedido)
            except TypeError as ex:
                if usa_fallback:
                    usa_fallback = False
                elif "cache_control" in str(ex) and sem_cache is False:
                    sem_cache = True
                else:
                    self.diz(f"❌ SDK: {ex} (atualize:  pip install -U anthropic)")
                    break
                continue
            except anthropic.BadRequestError as ex:
                if usa_fallback:   # SDK antigo ou conta sem o fallback: segue sem ele
                    usa_fallback = False
                    self.diz(f"   (sem fallback de recusa: {str(ex)[:120]})")
                    continue
                self.diz(f"❌ API: {ex}")
                break
            except anthropic.APIError as ex:
                self.diz(f"❌ API: {ex}")
                break
            chamadas += 1
            u = resp.usage
            self.custo["in"] += u.input_tokens or 0
            self.custo["out"] += u.output_tokens or 0
            self.custo["cache"] += getattr(u, "cache_read_input_tokens", 0) or 0
            for b in resp.content:
                if b.type == "text" and b.text.strip():
                    self.diz(f"💬 {b.text.strip()}")
            if resp.stop_reason == "refusal":
                self.diz("⛔ o modelo recusou: fica onde está")
                break
            msgs.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason != "tool_use":
                if resp.stop_reason == "pause_turn":
                    continue
                break
            resultados = []
            for b in resp.content:
                if b.type != "tool_use":
                    continue
                self.diz(f"🔧 {b.name}({json.dumps(b.input, ensure_ascii=False)})")
                if self.parar.is_set():
                    r, erro = "tarefa interrompida pela cabine", True
                else:
                    try:
                        r, erro = self.executa(b.name, b.input), False
                    except Exception as ex:  # noqa: BLE001
                        r, erro = f"erro: {ex!r}", True
                if isinstance(r, str):
                    self.diz(f"   ↳ {r[:300]}")
                    if b.name == "concluir":
                        self.diz(f"🏁 {'SUCESSO' if b.input.get('sucesso') else 'NÃO conseguiu'}: {b.input.get('resumo')}")
                resultados.append({"type": "tool_result", "tool_use_id": b.id, "content": r, "is_error": erro})
            msgs.append({"role": "user", "content": resultados})
        custo = self.custo["in"] * 4e-6 + self.custo["out"] * 20e-6 + self.custo["cache"] * 0.2e-6
        self.diz(f"🧾 fim: {chamadas} chamadas, {time.time() - t0:.0f} s, tokens entrada {self.custo['in']} "
                 f"(+{self.custo['cache']} do cache), saída {self.custo['out']}, ~US$ {custo:.2f}")


class AgenteClaudeCode(threading.Thread):
    """Cérebro 'claude-code': roda `claude -p` (Claude Code, logado na assinatura) com as ferramentas do robô pelo MCP
    (mcp_robo.py). Sem chave de API: o uso conta nos limites do plano."""

    def __init__(self, srv, frase, ctrl):
        super().__init__(daemon=True, name="claude-code")
        self.srv, self.frase, self.ctrl, self.proc = srv, frase, ctrl, None

    def cancela(self):
        self.ctrl.parar.set()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()

    def run(self):
        import shutil
        import subprocess
        a = self.srv.a
        exe = shutil.which("claude") or str(Path.home() / ".local/bin/claude")
        if not Path(exe).exists():
            self.srv.diz("❌ Claude Code não instalado (curl -fsSL https://claude.ai/install.sh | bash; depois claude /login)")
            return
        cfg = Path.home() / ".config/prometheus_mcp_robo.json"
        cfg.write_text(json.dumps({"mcpServers": {"robo": {"command": sys.executable,
                                                           "args": [str(AQUI / "mcp_robo.py"),
                                                                    "--porta", str(a.porta_ferramentas)]}}}))
        cmd = [exe, "-p", f"Tarefa: {self.frase}\nComece com ver().", "--model", a.modelo_cc,
               "--mcp-config", str(cfg), "--strict-mcp-config", "--allowedTools", "mcp__robo",
               "--append-system-prompt", SISTEMA, "--output-format", "stream-json", "--verbose",
               "--max-turns", str(a.max_chamadas)]
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}   # usa a assinatura, não a chave
        self.srv.diz(f"🧠 Claude Code ({a.modelo_cc}): {self.frase!r}")
        t0 = time.time()
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                     cwd=str(Path.home()))
        for linha in self.proc.stdout:
            if self.ctrl.parar.is_set() or time.time() - t0 > a.max_s:
                self.proc.terminate()
                break
            try:
                ev = json.loads(linha)
            except ValueError:
                self.srv.diz(f"   {linha.strip()[:200]}")
                continue
            if ev.get("type") == "assistant":
                for b in ev.get("message", {}).get("content", []):
                    if b.get("type") == "text" and b.get("text", "").strip():
                        self.srv.diz(f"💬 {b['text'].strip()}")
            elif ev.get("type") == "result":
                self.srv.diz(f"🧾 fim: {ev.get('num_turns')} turnos, {time.time() - t0:.0f} s, "
                             f"{ev.get('subtype')} {str(ev.get('result', ''))[:200]}")
        self.proc.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8601, help="a porta do WLA: o sobe_cabine_wla.sh conecta nela")
    ap.add_argument("--camera", default=str(Path.home() / "servo_camera.json"), help="calibração da câmera da cabeça")
    ap.add_argument("--esforco", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--vel-cm", type=float, default=5.0, help="velocidade padrão da mão (cm/s)")
    ap.add_argument("--vel-graus", type=float, default=20.0, help="velocidade de giro da mão (graus/s)")
    ap.add_argument("--max-s", type=float, default=300.0, help="tempo máximo por tarefa")
    ap.add_argument("--max-chamadas", type=int, default=60, help="chamadas à API (turnos) por tarefa")
    ap.add_argument("--cerebro", choices=["claude-code", "api", "nenhum"], default="claude-code",
                    help="claude-code = `claude -p` na assinatura (sem chave); api = SDK com ANTHROPIC_API_KEY; "
                         "nenhum = só as ferramentas (você conversa com o Claude Code, que usa o mcp_robo.py)")
    ap.add_argument("--modelo-cc", default="opus", help="modelo do Claude Code (opus, sonnet, ...)")
    ap.add_argument("--porta-ferramentas", type=int, default=8612, help="HTTP local das ferramentas (MCP)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    ServidorOpus(a).run()


if __name__ == "__main__":
    main()
