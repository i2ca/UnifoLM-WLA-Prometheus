"""Prometheus Studio — as FONTES de dados (09/11/2026). Cada uma numa thread; a interface só lê o último valor.

  ZMQ direto do robô:  juntas :6001, mãos Dex3 + tato :6002, lidar :5558, câmeras :5555
  HTTP dos serviços:   cabine do robô :8090, cabine do ER-1 :8092 (PGX), painel do init :8095 (robô),
                       atenção do WLA :8602 (PGX), mapa da sala :8605 (PGX)

Robustez: tudo para e reconecta (reconfigura) sem fechar o app; cada dado tem instante e versão (a tela só redesenha o
que mudou e esconde o que ficou velho); serviço fora do ar é tentado de novo com intervalo crescente (até 5 s); erro
numa thread vai para o log e a thread continua.
"""
import base64
import json
import logging
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import zmq

RAIZ = Path(__file__).resolve().parents[1]          # lerobot-ext
sys.path.insert(0, str(RAIZ / "wla"))
sys.path.insert(0, str(RAIZ))
import mapa_ocupacao as mo  # noqa: E402  (calibração da D435i, lidar no torso, Robo :6001)
from fk_g1 import FK  # noqa: E402
from tato_dex3 import MaosDex3  # noqa: E402

LOG = logging.getLogger("studio")
FLIP = np.diag([1.0, -1.0, -1.0])
PADRAO = {"robo": "192.168.123.164", "pgx": "192.168.123.165", "cabine": 8090, "cabine_er1": 8092, "painel": 8095,
          "atencao": 8602, "sala": 8605, "objetos": 8606}
CAMERAS = [("head_stereo_left", "cabeça"), ("head_depth", "profundidade"), ("wrist_left", "punho esquerdo"),
           ("wrist_right", "punho direito"), ("head_panoramica", "sala (panorâmica, ER-1)")]   # 10/11: a D435i de cima
OPCOES = {"max_lidar": 60000, "nuvem_passo": 2, "nuvem_max_m": 3.0}


def sombreia(V, F, C):
    """09/11: luz e sombra 'assadas' na cor de cada vértice (a malha só com a cor ficava chapada, sem volume):
    normal por vértice (média das faces) e duas luzes difusas + ambiente; superfícies de frente e de costas iluminam igual."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    luzes = [(np.array([0.3, -0.4, 0.87]), 0.55), (np.array([-0.6, 0.5, 0.35]), 0.25)]
    luz = 0.35 + sum(w * np.abs(N @ (d / np.linalg.norm(d))) for d, w in luzes)
    return np.clip(C * luz[:, None], 0, 1).astype(np.float32)


def T44(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


class Fontes:
    def __init__(self, cfg, opcoes=None):
        self.fk = FK()
        self.cfg = dict(PADRAO, **cfg)
        self.op = dict(OPCOES, **(opcoes or {}))
        self.http, self.t_ok, self.v, self.hz = {}, {}, {}, {"lidar": 0.0, "cam": 0.0}
        self.lidar = self.nuvem_cam = self.sala = self.sala_pose = None
        self.imgs, self.t_img = {}, {}
        self.sala_v = -1
        self.nuvem_sala, self.nuvem_v, self._t_nuvem = None, -1, 0.0
        self.slam_T = self.slam_nuvem = None          # 09/11: o SLAM da Unitree (slam_unitree.py ponte, robô :5572)
        self.slam_rastro, self.slam_info = [], ""
        self._gen = 0
        self.robo = self.maos = None
        self.inicia()

    # ── ciclo de vida ──
    def inicia(self):
        self._gen += 1
        g = self._gen
        ctx = zmq.Context.instance()
        self.robo = mo.Robo(ctx, self.cfg["robo"])
        self.maos = MaosDex3(ctx, self.cfg["robo"])
        laços = [("lidar", self._lidar), ("cameras", self._cameras), ("slam", self._slam),
                 ("cabine", lambda g: self._poll(g, "cabine", lambda: self.url("pgx", "cabine") + "/estado.json", 0.5)),
                 ("er1", lambda g: self._poll(g, "er1", lambda: self.url("pgx", "cabine_er1") + "/estado", 1.0)),
                 ("painel", lambda g: self._poll(g, "painel", lambda: self.url("robo", "painel") + "/estado.json", 1.0)),
                 ("atencao", lambda g: self._poll(g, "atencao", lambda: self.url("pgx", "atencao") + "/atencao.json", 0.7)),
                 ("objetos", lambda g: self._poll(g, "objetos", lambda: self.url("pgx", "objetos") + "/objetos.json", 1.0))]
        for nome, f in laços:
            threading.Thread(target=self._protegido, args=(nome, f, g), daemon=True, name=f"fonte_{nome}").start()
        LOG.info("fontes iniciadas: robô %s, PGX %s", self.cfg["robo"], self.cfg["pgx"])

    def parar(self):
        self._gen += 1                      # as threads da geração antiga saem sozinhas
        for x in (self.robo, self.maos):
            if x is not None:
                x.parar()

    def reconfigura(self, cfg=None, opcoes=None):
        self.parar()
        if cfg:
            self.cfg = dict(PADRAO, **cfg)
        if opcoes:
            self.op.update(opcoes)
        self.http, self.t_ok = {}, {}
        self.lidar = self.nuvem_cam = self.sala = self.sala_pose = None
        self.imgs, self.t_img, self.sala_v = {}, {}, -1
        time.sleep(0.6)                     # as threads antigas notam a nova geração (RCVTIMEO 500 ms)
        self.inicia()

    def _ativa(self, g):
        return g == self._gen

    def _protegido(self, nome, f, g):
        while self._ativa(g):
            try:
                f(g)
                return
            except Exception:  # noqa: BLE001
                LOG.exception("fonte %s caiu; recomeçando em 2 s", nome)
                time.sleep(2)

    # ── utilidades ──
    def url(self, host, porta):
        return f"http://{self.cfg[host]}:{self.cfg[porta]}"

    def _marca(self, nome):
        self.t_ok[nome] = time.time()
        self.v[nome] = self.v.get(nome, 0) + 1

    def fresco(self, nome, idade=2.0):
        return time.time() - self.t_ok.get(nome, 0) < idade

    def vivo(self, nome, idade=3.0):
        if nome == "juntas":
            return self.robo.q29()[1]
        if nome == "maos":
            return self.maos.vivo(("left",)) or self.maos.vivo(("right",))
        return self.fresco(nome, idade)

    def post(self, url, corpo=None, quando=None, metodo="POST"):
        """Pedido em segundo plano; quando(ok, resposta|erro) roda na thread (use um sinal Qt para a interface)."""
        def vai():
            try:
                dados = json.dumps(corpo or {}).encode() if metodo == "POST" else None
                req = urllib.request.Request(url, data=dados, method=metodo, headers={"Content-Type": "application/json"})
                r = urllib.request.urlopen(req, timeout=5).read().decode(errors="ignore")[:300]
                LOG.info("%s %s -> ok", metodo, url)
                if quando:
                    quando(True, r)
            except Exception as e:  # noqa: BLE001
                LOG.warning("%s %s -> %s", metodo, url, e)
                if quando:
                    quando(False, str(e))
        threading.Thread(target=vai, daemon=True).start()

    def T_pelve_lidar(self):
        q, vivo = self.robo.q29()
        if not vivo:
            return None
        R_tp, p_tp = mo.cadeia_pts(self.fk, q, "right")[1]
        return T44(R_tp @ mo.R_URDF, p_tp + R_tp @ mo.P_LIDAR)   # o lidar DESVIRADO na pelve

    def _socket(self, porta, hwm):
        s = zmq.Context.instance().socket(zmq.SUB)
        s.setsockopt_string(zmq.SUBSCRIBE, "")
        s.setsockopt(zmq.RCVHWM, hwm)
        s.setsockopt(zmq.RCVTIMEO, 500)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(f"tcp://{self.cfg['robo']}:{porta}")
        return s

    # ── laços ──
    def _poll(self, g, nome, url, periodo):
        falhas = 0
        while self._ativa(g):
            try:
                self.http[nome] = json.loads(urllib.request.urlopen(url(), timeout=2).read())
                self._marca(nome)
                if falhas:
                    LOG.info("%s voltou", nome)
                falhas = 0
            except Exception:  # noqa: BLE001
                falhas += 1
                if falhas == 1:
                    LOG.info("%s sem resposta", nome)
            time.sleep(periodo if not falhas else min(5.0, periodo * 2 ** min(falhas, 4)))

    def _lidar(self, g):
        s = self._socket(5558, 4)
        junta, t0, n = [], time.time(), 0
        while self._ativa(g):
            try:
                _, b = s.recv_multipart()
            except zmq.Again:
                continue
            T = self.T_pelve_lidar()
            if T is None:
                continue
            P = np.frombuffer(b, np.float32).reshape(-1, 4)[:, :3] @ FLIP.T
            junta.append(P @ T[:3, :3].T + T[:3, 3])
            n += 1
            if time.time() - t0 > 0.3:
                W = np.concatenate(junta)
                m = int(self.op["max_lidar"])
                if len(W) > m:
                    W = W[np.random.default_rng().choice(len(W), m, replace=False)]
                self.lidar = W.astype(np.float32)
                self.hz["lidar"] = n / (time.time() - t0)
                self._marca("lidar")
                junta, t0, n = [], time.time(), 0
        s.close()

    def _cameras(self, g):
        s = self._socket(5555, 2)
        K, R_lc = mo.K_D435, mo.RCL_D435.T
        T_lc = T44(R_lc, -R_lc @ mo.PCL_D435)
        ult = {}
        while self._ativa(g):
            try:
                d = json.loads(s.recv_multipart()[0])
            except zmq.Again:
                continue
            except ValueError:
                continue
            ims, agora = d.get("images") or {}, time.time()
            self._marca("cameras")
            for k, _ in CAMERAS:
                if k in ims and agora - ult.get(k, 0) > 0.08:
                    ult[k] = agora
                    img = cv2.imdecode(np.frombuffer(base64.b64decode(ims[k]), np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        self.imgs[k], self.t_img[k] = img, agora
                        self.v["img_" + k] = self.v.get("img_" + k, 0) + 1
            # 10/11: a CÂMERA EXTRA (D435i de cima da cabeça) no 3D, posta pela calibração (Ferramentas -> Calibração)
            if "head_panoramica_depth" in ims and "head_panoramica" in ims and agora - ult.get("nuvem_pan", 0) > 0.3:
                ult["nuvem_pan"] = agora
                try:
                    self._nuvem_panoramica(ims, (d.get("servidor") or {}).get("intrinsecos") or {}, agora)
                except Exception as e:  # noqa: BLE001
                    LOG.debug("nuvem da câmera extra: %s", e)
            if "head_d435_depth" in ims and "head_d435_raw" in ims and agora - ult.get("nuvem", 0) > 0.2:
                T = self.T_pelve_lidar()
                if T is None:
                    continue
                ult["nuvem"] = agora
                p_ = int(self.op["nuvem_passo"])
                Z = cv2.imdecode(np.frombuffer(base64.b64decode(ims["head_d435_depth"]), np.uint8), cv2.IMREAD_UNCHANGED)
                cor = cv2.imdecode(np.frombuffer(base64.b64decode(ims["head_d435_raw"]), np.uint8), cv2.IMREAD_COLOR)
                if Z is None or cor is None:
                    continue
                Z, cor = Z[::p_, ::p_].astype(np.float32) / 1000.0, cor[::p_, ::p_]
                v, u = np.mgrid[0:Z.shape[0], 0:Z.shape[1]] * p_
                ok = (Z > 0.2) & (Z < float(self.op["nuvem_max_m"]))
                Pc = np.c_[(u[ok] - K["cx"]) / K["fx"] * Z[ok], (v[ok] - K["cy"]) / K["fy"] * Z[ok], Z[ok]]
                T_pc = T @ T_lc
                W = Pc @ T_pc[:3, :3].T + T_pc[:3, 3]
                C = np.c_[cor[ok].astype(np.float32) / 255.0, np.ones(int(ok.sum()), np.float32)]
                self.nuvem_cam = (W.astype(np.float32), C)
                self.hz["cam"] = 1.0 / max(1e-3, agora - getattr(self, "_t_nuv", agora - 1))
                self._t_nuv = agora
                self._marca("nuvem")
        s.close()

    def _calib_pan(self):
        """(R, t) da câmera extra (p_cam = R·p_lidar + t), de ~/.config/LCAD/calib_cameras.json; relê se mudar."""
        arq = Path("~/.config/LCAD/calib_cameras.json").expanduser()
        if not arq.exists():
            return None
        mt = arq.stat().st_mtime
        if getattr(self, "_cal_mt", None) != mt:
            self._cal_mt = mt
            c = json.loads(arq.read_text()).get("panoramica")
            self._cal_pan = None if c is None else (np.array(c["R"]), np.array(c["t"]))
        return self._cal_pan

    def _nuvem_panoramica(self, ims, intr, agora):
        cal, T = self._calib_pan(), self.T_pelve_lidar()
        k = (intr.get("Panoramica") or {}).get("prof")
        if cal is None or T is None or not k:
            return
        R, t = cal
        Z = cv2.imdecode(np.frombuffer(base64.b64decode(ims["head_panoramica_depth"]), np.uint8), cv2.IMREAD_UNCHANGED)
        cor = cv2.imdecode(np.frombuffer(base64.b64decode(ims["head_panoramica"]), np.uint8), cv2.IMREAD_COLOR)
        if Z is None or cor is None:
            return
        cor = cv2.resize(cor, (Z.shape[1], Z.shape[0]), interpolation=cv2.INTER_AREA)
        p_ = max(2, int(self.op["nuvem_passo"]))
        Z, cor = Z[::p_, ::p_].astype(np.float32) / 1000.0, cor[::p_, ::p_]
        v, u = np.mgrid[0:Z.shape[0], 0:Z.shape[1]] * p_
        ok = (Z > 0.3) & (Z < 5.0)
        Pc = np.c_[(u[ok] - k["cx"]) / k["fx"] * Z[ok], (v[ok] - k["cy"]) / k["fy"] * Z[ok], Z[ok]]
        Pl = (Pc - t) @ R                                    # câmera -> lidar desvirado (inverso da calibração)
        W = Pl @ T[:3, :3].T + T[:3, 3]                      # -> pelve
        C = np.c_[cor[ok].astype(np.float32) / 255.0, np.ones(int(ok.sum()), np.float32)]
        self.nuvem_pan = (W.astype(np.float32), C)
        self._marca("nuvem_pan")

    def _slam(self, g):
        """09/11: o SLAM da Unitree: pose (odom do mapeamento/localização) e a nuvem acumulada (1 ponto a cada 5 cm)."""
        def quat_R(q):   # (x, y, z, w) -> matriz de rotação (sem scipy no ambiente do Studio)
            x, y, z, w = q / max(1e-12, np.linalg.norm(q))
            return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        s = self._socket(5572, 50)
        chaves, pos, vezes = np.zeros(0, np.int64), np.zeros((0, 3), np.float32), np.zeros(0, np.int32)
        MIN_VEZES = 5   # 09/11: célula vista em pelo menos 5 varreduras (~0,5 s): pessoa passando não mancha o mapa
        ult_r, t_pub = 0.0, 0.0
        while self._ativa(g):
            try:
                cab, b = s.recv_multipart()
            except zmq.Again:
                continue
            h = json.loads(cab)
            if h["tipo"] == "odom":
                # o lidar da Unitree -> o nosso lidar desvirado (mo.R_UNITREE_LIDAR, roll -1°, pitch +2,25°)
                T = T44(quat_R(np.array(h["quat"], float)) @ mo.R_UNITREE_LIDAR, np.array(h["pos"], float))
                self.slam_T, self.slam_fonte = T, h.get("fonte")
                self.slam_bruto = list(h["pos"]) + list(h["quat"])     # para "localizar aqui" (x y z qx qy qz qw)
                self._marca("slam")
                if time.time() - ult_r > 0.2:
                    self.slam_rastro = (self.slam_rastro + [T[:3, 3].astype(np.float32)])[-1500:]
                    ult_r = time.time()
            elif h["tipo"] in ("pontos", "mapa"):
                P = np.frombuffer(b, np.float32).reshape(-1, 3)
                if not len(P):
                    continue
                # 09/11: localizado, a varredura ao vivo NÃO entra no mapa (quem passava na frente virava parede): fica
                # só como "agora" (pontos vermelhos no 2D). O mapa é o salvo; um mapa salvo diferente recomeça a conta.
                if h["tipo"] == "pontos" and h.get("fonte") == "localizado":
                    self.slam_vivo = (time.time(), P.copy())
                    self.v["slam_vivo"] = self.v.get("slam_vivo", 0) + 1
                    continue
                if h["tipo"] == "mapa":
                    self.slam_mapa = P.copy()
                    if len(P) != getattr(self, "_n_mapa", -1):
                        self._n_mapa = len(P)
                        # 09/11: todo mapa salvo que chega fica guardado aqui (o sala.pcd fica no PC interno do robô,
                        # sem acesso, e um mapeamento novo sobrescreve o anterior)
                        try:
                            d = Path("~/.local/state/prometheus_studio/mapas").expanduser()
                            d.mkdir(parents=True, exist_ok=True)
                            np.save(d / time.strftime(f"mapa_unitree_%Y%m%d_%H%M%S_{len(P)}pts.npy"), P)
                            LOG.info("mapa da Unitree guardado (%d pts)", len(P))
                        except Exception:  # noqa: BLE001
                            LOG.exception("guardar mapa")
                        chaves, pos, vezes = np.zeros(0, np.int64), np.zeros((0, 3), np.float32), np.zeros(0, np.int32)
                        self.v["slam_mapa"] = self.v.get("slam_mapa", 0) + 1
                k = np.floor(P / 0.05).astype(np.int64) + (1 << 20)
                k = (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]
                k, u = np.unique(k, return_index=True)
                if len(chaves):
                    j = np.searchsorted(chaves, k)
                    ja = (j < len(chaves)) & (chaves[np.minimum(j, len(chaves) - 1)] == k)
                    vezes[j[ja]] += 1                                    # cada varredura conta 1 vez por célula
                else:
                    ja = np.zeros(len(k), bool)
                novo = ~ja
                if novo.any():
                    chaves = np.concatenate([chaves, k[novo]])
                    pos = np.concatenate([pos, P[u][novo]])
                    # o mapa global salvo é firme de saída (vem numa mensagem só, a cada 10 s)
                    vezes = np.concatenate([vezes, np.full(int(novo.sum()), 1000 if h["tipo"] == "mapa" else 1, np.int32)])
                    if len(chaves) > 2_000_000:
                        fica = np.argsort(vezes)[-2_000_000:]           # cheio: ficam as células mais vistas
                        chaves, pos, vezes = chaves[fica], pos[fica], vezes[fica]
                    o = np.argsort(chaves)
                    chaves, pos, vezes = chaves[o], pos[o], vezes[o]
                if time.time() - t_pub > 1.0:   # para a tela: cor pela altura, 1 vez por segundo
                    t_pub = time.time()
                    firme = pos[vezes >= MIN_VEZES]
                    if not len(firme):
                        continue
                    z = firme[:, 2]
                    v = np.clip((z - np.percentile(z, 2)) / max(1e-3, np.percentile(z, 98) - np.percentile(z, 2)), 0, 1)
                    C = np.c_[0.25 + 0.2 * v, 0.55 + 0.4 * v, 0.95 - 0.35 * v, np.ones(len(v))].astype(np.float32)
                    self.slam_nuvem = (firme.copy(), C)
                    self.v["slam_nuvem"] = self.v.get("slam_nuvem", 0) + 1
            elif h["tipo"] == "info":
                self.slam_info = h.get("texto", "")[:300]
        s.close()

    def _sala(self, g):
        falhas = 0
        while self._ativa(g):
            try:
                base = self.url("pgx", "sala")
                P = json.loads(urllib.request.urlopen(base + "/sala_pose.json", timeout=2).read())
                self.sala_pose = P
                self._marca("sala")
                falhas = 0
                if P.get("malha_v", -1) != self.sala_v:
                    D = json.loads(urllib.request.urlopen(base + "/sala.json", timeout=15).read())
                    m = D.get("malha")
                    if m:
                        V = np.frombuffer(base64.b64decode(m["v_mm_b64"]), np.int16).reshape(-1, 3).astype(np.float32) / 1000
                        F = np.frombuffer(base64.b64decode(m["tri_b64"]), np.uint32).reshape(-1, 3)
                        C = np.frombuffer(base64.b64decode(m["cor_b64"]), np.uint8).reshape(-1, 3).astype(np.float32) / 255
                        if len(F) and F.max() < len(V):
                            self.sala = (V, F, np.c_[sombreia(V, F, C), np.ones(len(C), np.float32)])
                            self.v["malha"] = self.v.get("malha", 0) + 1
                    self.sala_v = P.get("malha_v", -1)
                # 09/11: a nuvem ACUMULADA (estilo LIO-SAM), binária, quando mudou e no máximo a cada 3 s
                if P.get("nuvem_v", -1) != self.nuvem_v and time.time() - self._t_nuvem > 3.0:
                    import io
                    self._t_nuvem = time.time()
                    z = np.load(io.BytesIO(urllib.request.urlopen(base + "/sala_nuvem.npz", timeout=15).read()))
                    W = z["mm"].astype(np.float32) / 1000.0
                    C = np.c_[z["cor"].astype(np.float32) / 255.0, np.ones(len(W), np.float32)]
                    self.nuvem_sala = (W, C)
                    self.nuvem_v = P.get("nuvem_v", -1)
                    self.v["nuvem_sala"] = self.v.get("nuvem_sala", 0) + 1
            except Exception:  # noqa: BLE001
                falhas += 1
                if not self.fresco("sala", 3):
                    self.sala_pose = None
            time.sleep(0.25 if not falhas else min(5.0, 0.25 * 2 ** min(falhas, 5)))
