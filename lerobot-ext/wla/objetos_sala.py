#!/usr/bin/env python
"""OBJETOS DA SALA (09/11/2026) — o ER-1 acha o objeto na imagem, a profundidade da D435i vira uma CAIXA 3D na sala,
ela fica salva e some quando o objeto some. Etapas 2-3 do "ER-1 que sabe onde as coisas estão".

  1. localizar: pergunta ao ER-1 (er1_pergunta.py :8098, livre) a caixa do objeto na câmera da cabeça — ele responde
     {"bbox_2d": [x1,y1,x2,y2]} em 0..1000 (às vezes só um ponto [x,y]); a cabeça mostra a cor da D435i (640x360)
     centrada em 640x480, então a caixa volta para os pixels da D435i;
  2. caixa 3D: os pixels de profundidade dentro da caixa; fica só o grupo mais perto e coerente (tira a mesa e o
     fundo); com só um ponto, cresce a região de profundidade parecida em volta dele. Vai para a SALA com a pose do
     mapa da sala (mapa_sala.py :8605) e a calibração câmera-lidar; caixa em pé (z da sala), girada pelo PCA no chão;
  3. memória: ~/mapas/objetos_sala.json; o mesmo nome a menos de 30 cm atualiza em vez de duplicar;
  4. some -> apaga: a cada --confere s pergunta ao TSDF da sala (POST :8605/consulta) por pontos da caixa; se o lugar
     foi visto e ficou LIVRE (nada a menos de 2 cm de superfície) por 2 vezes seguidas, o objeto é apagado.

  09/11 (noite): a POSE agora vem da LOCALIZAÇÃO DA UNITREE (slam_unitree.py ponte, robô :5572, a pose do lidar
  desvirado no mapa salvo) — as caixas ficam no quadro "unitree" (o mesmo do mapa 2D/3D do Studio). Sem o TSDF, o
  "sumiu" é conferido pela PRÓPRIA profundidade da D435i: os pontos da caixa vão para a imagem atual; se a câmera
  enxerga ATRÁS de onde a caixa estava (lugar vazio) em 2 conferências seguidas, apaga; se algo está na frente
  (oclusão) ou longe/fora da imagem, não decide. --pose sala volta para o mapa_sala.py antigo.

  HTTP :8606  /objetos.json · /localiza?nome=white mug[&pt=caneca branca] · /apaga?id=N · /onde?nome=...
              /anota?nome=mesa do café&x=..&y=..[&yaw=rad]  (12/11: lugar fixo anotado no mapa 2D do Studio)
"""
import argparse
import base64
import json
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import zmq

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import mapa_ocupacao as mo  # noqa: E402  (K_D435, RCL_D435, PCL_D435)

T_CORPO_LIDAR = np.array([-0.011, 0.02329, -0.04412])   # o mesmo do mapa_sala.py
ARQ = Path("~/mapas/objetos_sala.json").expanduser()
CONFIRMA = 'Is there a {nome} clearly visible in this image? Answer only "yes" or "no".'
PERGUNTA = 'Locate the {nome} in the image. Output its bounding box as JSON: {{"bbox_2d": [x1, y1, x2, y2]}}.'


def T44(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


class Objetos:
    def __init__(self, a):
        self.a = a
        self.trava = threading.Lock()
        self.lista = json.loads(ARQ.read_text()) if ARQ.exists() else []
        self.prox_id = 1 + max([o["id"] for o in self.lista] or [0])
        R_lc = mo.RCL_D435.T
        # 10/11: a câmera da marcação — padrão a PANORÂMICA (D435i de cima da cabeça: vê a sala/mesa inteira), com a
        # profundidade dela e a calibração com o lidar (~/.config/LCAD/calib_cameras.json, janela de calibração do Studio)
        # 11/11: --camera ambas (padrão) = tenta a panorâmica e, se o ER-1 não achar nela, a da cabeça (a antiga)
        cabeca = {"cor": "head_stereo_left", "prof": "head_d435_depth", "faixa": True, "K": dict(mo.K_D435),
                  "T": T44(R_lc, -R_lc @ mo.PCL_D435), "Z": None}       # câmera no lidar DESVIRADO (calibração da caixa)
        self.cams = [cabeca]
        if a.camera in ("panoramica", "ambas"):
            cal = json.loads(Path("~/.config/LCAD/calib_cameras.json").expanduser().read_text())["panoramica"]
            R, t = np.array(cal["R"]), np.array(cal["t"])
            pan = {"cor": "head_panoramica", "prof": "head_panoramica_depth", "faixa": False, "K": None,
                   "T": T44(R.T, -R.T @ t), "Z": None}
            self.cams = [pan, cabeca] if a.camera == "ambas" else [pan]
        self.cam = self.cams[0]          # a câmera ATIVA (localiza troca, com a trava_cam)
        self.trava_cam = threading.RLock()
        print("📷 marcação pelas câmeras " + " → ".join(f"{c['cor']} (profundidade {c['prof']})" for c in self.cams), flush=True)
        self.slam = None                 # (t, T_mapa_lidar, fonte) da Unitree
        self.chao = None                 # z do chão no mapa da Unitree (do mapa global)
        for o in self.lista:
            o.setdefault("quadro", "sala")
        threading.Thread(target=self._camera, daemon=True).start()
        threading.Thread(target=self._slam, daemon=True).start()
        threading.Thread(target=self._confere, daemon=True).start()
        print(f"📦 {len(self.lista)} objetos salvos em {ARQ}", flush=True)

    # ── entradas ──
    def _camera(self):
        s = zmq.Context.instance().socket(zmq.SUB)
        s.setsockopt_string(zmq.SUBSCRIBE, "")
        s.setsockopt(zmq.RCVHWM, 2)
        s.setsockopt(zmq.RCVTIMEO, 1000)
        s.connect(f"tcp://{self.a.robo}:5555")
        while True:
            try:
                d = json.loads(s.recv_multipart()[0])
            except Exception:  # noqa: BLE001
                continue
            ims = d.get("images") or {}
            for c in self.cams:
                if c["cor"] == "head_panoramica":
                    k = (((d.get("servidor") or {}).get("intrinsecos") or {}).get("Panoramica") or {}).get("prof")
                    if k:
                        c["K"] = k
                if c["prof"] in ims:
                    Z = cv2.imdecode(np.frombuffer(base64.b64decode(ims[c["prof"]]), np.uint8), cv2.IMREAD_UNCHANGED)
                    if Z is not None:
                        c["Z"] = (time.time(), Z.astype(np.float32) / 1000.0)

    # a câmera ativa (o resto do código não mudou)
    cam_cor = property(lambda self: self.cam["cor"])
    cam_prof = property(lambda self: self.cam["prof"])
    faixa = property(lambda self: self.cam["faixa"])
    K_prof = property(lambda self: self.cam["K"])
    prof = property(lambda self: self.cam["Z"])
    T_lidar_cam = property(lambda self: self.cam["T"])

    def _slam(self):
        s = zmq.Context.instance().socket(zmq.SUB)
        s.setsockopt_string(zmq.SUBSCRIBE, "")
        s.setsockopt(zmq.RCVHWM, 20)
        s.setsockopt(zmq.RCVTIMEO, 1000)
        s.connect(f"tcp://{self.a.robo}:5572")
        while True:
            try:
                c, _ = s.recv_multipart()
            except Exception:  # noqa: BLE001
                continue
            h = json.loads(c)
            if h.get("tipo") == "mapa" and _:
                self.chao = float(np.percentile(np.frombuffer(_, np.float32).reshape(-1, 3)[:, 2], 3))
            if h.get("tipo") != "odom":
                continue
            x, y, z, w = h["quat"]
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            self.slam = (time.time(), T44(R @ mo.R_UNITREE_LIDAR, np.array(h["pos"], float)), h.get("fonte"))

    def _get(self, url, timeout=5):
        return json.loads(urllib.request.urlopen(url, timeout=timeout).read())

    def pose_camera(self):
        """(T_mapa_camera, quadro)."""
        if self.a.pose == "unitree":
            if self.slam is None or time.time() - self.slam[0] > 1.0:
                raise RuntimeError("sem a pose da Unitree (slam_unitree.py localizar + ponte no robô)")
            if self.slam[2] != "localizado":
                print(f"⚠  a pose da Unitree é '{self.slam[2]}' (não localizado no mapa salvo)", flush=True)
            return self.slam[1] @ self.T_lidar_cam, "unitree"
        return self._pose_sala(), "sala"

    def _pose_sala(self):
        P = self._get(f"{self.a.sala}/sala_pose.json", 2)
        if not P.get("T_sala_corpo") or not P.get("lio_vivo"):
            raise RuntimeError("sem a pose da sala (mapa_sala.py / FAST-LIO)")
        return np.array(P["T_sala_corpo"]) @ T44(np.eye(3), T_CORPO_LIDAR) @ self.T_lidar_cam

    # ── localizar ──
    def confirma_er1(self, nome):
        """09/11: o ER-1 devolve caixa até para o que NÃO está na imagem (deu uma "caneca" num pé de mesa): antes de
        localizar, um sim/não. Só "yes" segue."""
        q = urllib.parse.urlencode({"q": CONFIRMA.format(nome=nome), "livre": "1", "max": "6", "lora": "0", "cam": self.cam_cor})
        txt = self._get(f"{self.a.er1}/pergunta?{q}", 40).get("resposta", "").strip().lower()
        if not txt.startswith(("yes", "sim")):
            raise RuntimeError(f"o ER-1 diz que não vê '{nome}' agora ({txt[:40]!r})")

    def pergunta_er1(self, nome):
        q = urllib.parse.urlencode({"q": PERGUNTA.format(nome=nome), "livre": "1", "max": "80", "lora": "0", "cam": self.cam_cor})
        r = self._get(f"{self.a.er1}/pergunta?{q}", 40)
        txt = r.get("resposta", "")
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", txt.split("bbox_2d", 1)[-1])][:4]
        if len(nums) < 2:
            raise RuntimeError(f"o ER-1 não achou '{nome}' ({txt[:80]!r})")
        return nums, r.get("ms")

    def caixa_3d(self, nums):
        """0..1000 da imagem da cabeça (640x480, D435 centrada) -> pixels da D435 -> pontos 3D do objeto na câmera."""
        if self.prof is None or time.time() - self.prof[0] > 1.0:
            raise RuntimeError("sem profundidade da D435i (init com CABECA_REALSENSE_CRUS?)")
        Z = self.prof[1]
        H, W = Z.shape
        if self.faixa:     # cabeça: a D435i centrada no quadro 640x480 da ZED (faixas pretas)
            off = (480 - H * 640 / W) / 2
            px = lambda x, y: (x / 1000 * 640 * W / 640, y / 1000 * 480 - off)  # noqa: E731
        else:              # panorâmica: a imagem inteira, sem faixas; profundidade alinhada (640x360)
            px = lambda x, y: (x / 1000 * W, y / 1000 * H)  # noqa: E731
        K = self.K_prof
        if K is None:
            raise RuntimeError("sem os intrínsecos da câmera panorâmica (servidor de câmeras antigo?)")
        if len(nums) >= 4:
            (u1, v1), (u2, v2) = px(nums[0], nums[1]), px(nums[2], nums[3])
            u1, u2 = sorted((int(max(0, u1)), int(min(W - 1, u2))))
            v1, v2 = sorted((int(max(0, v1)), int(min(H - 1, v2))))
            sub = Z[v1:v2 + 1, u1:u2 + 1]
            vv, uu = np.nonzero(sub > 0.2)
            if len(vv) < 20:
                raise RuntimeError("pouca profundidade dentro da caixa")
            z = sub[vv, uu]
            # o grupo mais perto e coerente: histograma de 2 cm, o primeiro pico forte (tira a mesa/o fundo atrás)
            h, b = np.histogram(z, bins=np.arange(z.min(), z.min() + 1.5, 0.02))
            pico = int(np.argmax(h > max(5, 0.15 * h.max())))
            z0 = b[pico]
            ok = (z >= z0 - 0.02) & (z <= z0 + max(0.06, 0.25 * (z0 if z0 < 1.5 else 1.5)))
            vv, uu, z = vv[ok] + v1, uu[ok] + u1, z[ok]
        else:
            u0, v0 = px(nums[0], nums[1])
            u0, v0 = int(np.clip(u0, 0, W - 1)), int(np.clip(v0, 0, H - 1))
            jan = Z[max(0, v0 - 3):v0 + 4, max(0, u0 - 3):u0 + 4]
            z0 = float(np.median(jan[jan > 0.2])) if (jan > 0.2).any() else 0.0
            if z0 <= 0:
                raise RuntimeError("sem profundidade no ponto")
            # cresce a região conectada com profundidade parecida (±6 cm) em volta do ponto
            m = ((np.abs(Z - z0) < 0.06) & (Z > 0.2)).astype(np.uint8)
            n, rot = cv2.connectedComponents(m)
            alvo = rot[v0, u0]
            if alvo == 0:
                raise RuntimeError("o ponto não cai num objeto")
            vv, uu = np.nonzero(rot == alvo)
            z = Z[vv, uu]
        Pc = np.c_[(uu - K["cx"]) / K["fx"] * z, (vv - K["cy"]) / K["fy"] * z, z]
        return Pc

    def localiza(self, nome, apelido=None):
        """Tenta cada câmera na ordem (panorâmica, depois a da cabeça); a primeira que achar vale."""
        with self.trava_cam:
            erro = None
            try:
                for c in self.cams:
                    self.cam = c
                    try:
                        o = self._localiza(nome, apelido)
                        o["camera"] = c["cor"]
                        return o
                    except RuntimeError as e:
                        print(f"📷 {c['cor']}: {e}", flush=True)
                        erro = erro or e
                raise erro
            finally:
                self.cam = self.cams[0]

    def _localiza(self, nome, apelido=None):
        if self.a.confirma:
            self.confirma_er1(nome)
        nums, ms = self.pergunta_er1(nome)
        T_sc, quadro = self.pose_camera()
        Pc = self.caixa_3d(nums)
        W = Pc @ T_sc[:3, :3].T + T_sc[:3, 3]
        # tira pontos soltos (10% mais longe do centro)
        c = np.median(W, 0)
        d = np.linalg.norm(W - c, axis=1)
        W = W[d <= np.percentile(d, 90)]
        if quadro == "unitree" and self.chao is not None and np.percentile(W[:, 2], 90) < self.chao + 0.04:
            raise RuntimeError(f"a caixa de '{nome}' só tem chão (o ER-1 errou o lugar)")
        # caixa em pé: yaw pelo PCA no chão, tamanhos pelos percentis
        xy = W[:, :2] - W[:, :2].mean(0)
        ev, evec = np.linalg.eigh(np.cov(xy.T)) if len(xy) > 3 else (None, np.eye(2))
        eixo = evec[:, -1]
        yaw = float(np.arctan2(eixo[1], eixo[0]))
        R2 = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        L = (W[:, :2]) @ R2.T
        lo, hi = np.percentile(L, 2, 0), np.percentile(L, 98, 0)
        zlo, zhi = np.percentile(W[:, 2], 2), np.percentile(W[:, 2], 98)
        cl = (lo + hi) / 2
        centro = np.r_[R2.T @ cl, (zlo + zhi) / 2]
        tam = np.r_[hi - lo, zhi - zlo]
        tam = np.maximum(tam, 0.02)
        agora = time.time()
        with self.trava:
            ja = next((o for o in self.lista if o["nome"] == nome and o.get("quadro") == quadro and not o.get("fixo")
                       and np.linalg.norm(np.array(o["centro"]) - centro) < 0.30), None)
            if ja:   # mesmo objeto: média com o que já tinha (fica estável)
                ja["centro"] = list(np.round(0.5 * np.array(ja["centro"]) + 0.5 * centro, 3))
                ja["tamanho"] = list(np.round(0.5 * np.array(ja["tamanho"]) + 0.5 * tam, 3))
                ja["yaw"], ja["visto"], ja["vezes"] = round(yaw, 3), agora, ja.get("vezes", 1) + 1
                ja["livre_seguidas"] = 0
                o = ja
            else:
                o = {"id": self.prox_id, "nome": nome, "pt": apelido or nome, "centro": list(np.round(centro, 3)),
                     "tamanho": list(np.round(tam, 3)), "yaw": round(yaw, 3), "criado": agora, "visto": agora,
                     "vezes": 1, "pontos": int(len(W)), "livre_seguidas": 0, "quadro": quadro}
                self.prox_id += 1
                self.lista.append(o)
            self._salva()
        print(f"📦 {nome}: centro {[float(v) for v in o['centro']]} tamanho {[float(v) for v in o['tamanho']]} ({len(W)} pts, ER-1 {ms} ms)", flush=True)
        return o

    # ── memória e limpeza ──
    def _salva(self):
        ARQ.parent.mkdir(parents=True, exist_ok=True)
        ARQ.write_text(json.dumps(self.lista, ensure_ascii=False, indent=1))

    def anota(self, nome, x, y, yaw=None):
        """12/11: LUGAR anotado à mão no mapa 2D do Studio (ex.: "mesa do café"): fica no quadro "unitree", é FIXO
        (a conferência de "sumiu" não mexe nele) e, com yaw, é a pose em que o robô deve parar lá."""
        with self.trava:
            self.lista = [o for o in self.lista if not (o.get("fixo") and o["nome"].lower() == nome.lower())]
            agora = time.time()
            o = {"id": self.prox_id, "nome": nome, "pt": nome, "fixo": True, "quadro": "unitree",
                 "centro": [round(x, 3), round(y, 3), round(float(self.chao or 0.0), 3)], "tamanho": [0.3, 0.3, 0.02],
                 "yaw": round(yaw, 3) if yaw is not None else 0.0, "pose_yaw": round(yaw, 3) if yaw is not None else None,
                 "criado": agora, "visto": agora, "vezes": 1, "pontos": 0, "livre_seguidas": 0}
            self.prox_id += 1
            self.lista.append(o)
            self._salva()
        print(f"📍 lugar anotado: {nome} em ({x:+.2f}, {y:+.2f})", flush=True)
        return o

    def lugar(self, nome):
        n = nome.strip().lower()
        with self.trava:
            return next((dict(o) for o in self.lista
                         if o.get("fixo") and n in (o["nome"].lower(), str(o.get("pt")).lower())), None)

    def apaga(self, oid):
        with self.trava:
            antes = len(self.lista)
            self.lista = [o for o in self.lista if o["id"] != oid]
            self._salva()
            return antes != len(self.lista)

    @staticmethod
    def _pontos_caixa(o):
        c, t, yaw = np.array(o["centro"]), np.array(o["tamanho"]), o["yaw"]
        g = np.stack(np.meshgrid(*[np.linspace(-0.4, 0.4, 5)] * 3, indexing="ij"), -1).reshape(-1, 3) * t
        R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        return g @ R.T + c

    def _livre_na_camera(self, o):
        """True = a câmera vê atrás de onde a caixa estava (saiu); False = ainda está lá; None = não dá para dizer.
        11/11: confere pela câmera que marcou o objeto."""
        with self.trava_cam:
            self.cam = next((c for c in self.cams if c["cor"] == o.get("camera")), self.cams[0])
            try:
                return self._livre_na_camera1(o)
            finally:
                self.cam = self.cams[0]

    def _livre_na_camera1(self, o):
        if self.prof is None or time.time() - self.prof[0] > 0.5:
            return None
        T_mc, quadro = self.pose_camera()
        if quadro != o.get("quadro"):
            return None
        Z = self.prof[1]
        H, W = Z.shape
        K = self.K_prof
        if K is None:
            return None
        Tc = np.linalg.inv(T_mc)
        P = self._pontos_caixa(o) @ Tc[:3, :3].T + Tc[:3, 3]
        P = P[(P[:, 2] > 0.3) & (P[:, 2] < 3.0)]
        if len(P) < 15:
            return None
        u = np.round(K["fx"] * P[:, 0] / P[:, 2] + K["cx"]).astype(int)
        v = np.round(K["fy"] * P[:, 1] / P[:, 2] + K["cy"]).astype(int)
        den = (u >= 4) & (u < W - 4) & (v >= 4) & (v < H - 4)
        if den.sum() < 15:
            return None
        zm, zp = Z[v[den], u[den]], P[den, 2]
        val = zm > 0.2
        if val.sum() < 15:
            return None
        zm, zp = zm[val], zp[val]
        atras = zm > zp + 0.08          # enxerga através: o lugar está vazio
        frente = zm < zp - 0.08         # algo na frente (o próprio objeto pela face da frente, ou uma oclusão)
        perto = ~atras & ~frente
        if perto.mean() > 0.15:
            return False
        if atras.mean() > 0.7:
            return True
        return None

    def _confere(self):
        """Quadro "unitree": a profundidade ao vivo (_livre_na_camera). Quadro "sala": o TSDF do mapa_sala.py."""
        while True:
            time.sleep(self.a.confere)
            with self.trava:
                lista = [dict(o) for o in self.lista]
            for o in lista:
                try:
                    if o.get("fixo"):
                        continue                                    # lugar anotado à mão: nunca some
                    if o.get("quadro") == "unitree":
                        livre = self._livre_na_camera(o)
                        if livre is None:
                            continue
                        self._marca_livre(o, livre)
                        continue
                    P = self._pontos_caixa(o)
                    req = urllib.request.Request(f"{self.a.sala}/consulta", method="POST",
                                                 data=json.dumps({"pontos": P.round(4).tolist(), "mapa": 1}).encode(),
                                                 headers={"Content-Type": "application/json"})
                    q = np.array(json.loads(urllib.request.urlopen(req, timeout=3).read())["tsdf"])
                    visto = q[:, 1] > 0.5
                    if visto.mean() < 0.5:
                        continue                                    # não foi bem visto ainda: não decide
                    ocupado = (np.abs(q[:, 0]) < 0.02) & visto
                    self._marca_livre(o, not ocupado.any())
                except Exception:  # noqa: BLE001
                    pass

    def _marca_livre(self, o, livre):
        with self.trava:
            for x in self.lista:
                if x["id"] == o["id"]:
                    x["livre_seguidas"] = x.get("livre_seguidas", 0) + 1 if livre else 0
                    if not livre:
                        x["confirmado"] = time.time()
                    if x["livre_seguidas"] >= 2:
                        print(f"🗑  {x['nome']} #{x['id']} sumiu (o lugar ficou livre): apagado", flush=True)
                        self.lista = [y for y in self.lista if y["id"] != x["id"]]
                        self._salva()
                    break


def sobe_http(porta, ob):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
            try:
                if u.path == "/objetos.json":
                    with ob.trava:
                        lista = [dict(o) for o in ob.lista]
                    d = {"objetos": lista, "t": time.time(), "robo": None}
                    # 09/11: onde cada objeto está EM RELAÇÃO AO ROBÔ (distância, ângulo; + = à esquerda), para o
                    # ER-1 raciocinar sobre posições e o Studio listar
                    if ob.slam is not None and time.time() - ob.slam[0] < 2.0:
                        T = ob.slam[1]
                        yaw = float(np.arctan2(T[1, 0], T[0, 0]))
                        d["robo"] = {"x": round(float(T[0, 3]), 3), "y": round(float(T[1, 3]), 3),
                                     "yaw_graus": round(float(np.degrees(yaw)), 1), "fonte": ob.slam[2]}
                        for o in lista:
                            if o.get("quadro") != "unitree":
                                continue
                            dx, dy = o["centro"][0] - T[0, 3], o["centro"][1] - T[1, 3]
                            a = (np.degrees(np.arctan2(dy, dx) - yaw) + 180) % 360 - 180
                            o["dist_m"], o["ang_graus"] = round(float(np.hypot(dx, dy)), 2), round(float(a), 0)
                elif u.path in ("/localiza", "/onde"):
                    nome = q.get("nome", "").strip()
                    if not nome:
                        raise ValueError("falta ?nome=")
                    o = ob.lugar(nome) or ob.localiza(nome, q.get("pt"))     # lugar anotado: não pergunta ao ER-1
                    d = {"ok": True, "objeto": o}
                elif u.path == "/anota":
                    nome = q.get("nome", "").strip()
                    if not nome:
                        raise ValueError("falta ?nome=")
                    d = {"ok": True, "objeto": ob.anota(nome, float(q["x"]), float(q["y"]),
                                                        float(q["yaw"]) if q.get("yaw") not in (None, "") else None)}
                elif u.path == "/apaga":
                    d = {"ok": ob.apaga(int(q.get("id", -1)))}
                else:
                    raise ValueError("rota")
                cod = 200
            except Exception as e:  # noqa: BLE001
                d, cod = {"ok": False, "erro": str(e)}, 400
            b = json.dumps(d, ensure_ascii=False).encode()
            try:
                self.send_response(cod)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            except (BrokenPipeError, ConnectionResetError):
                pass

    ThreadingHTTPServer(("0.0.0.0", porta), H).serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robo", default="192.168.123.164")
    ap.add_argument("--er1", default="http://127.0.0.1:8098")
    ap.add_argument("--sala", default="http://127.0.0.1:8605")
    ap.add_argument("--porta", type=int, default=8606)
    ap.add_argument("--pose", choices=["unitree", "sala"], default="unitree",
                    help="unitree: localização da Unitree (:5572); sala: mapa_sala.py (FAST-LIO, antigo)")
    ap.add_argument("--camera", choices=["ambas", "panoramica", "cabeca"], default="ambas",
                    help="10/11: câmera da marcação (panoramica = D435i de cima da cabeça, calibrada no Studio)")
    ap.add_argument("--confirma", type=int, default=1, help="1: o ER-1 confirma (sim/não) que vê o objeto antes")
    ap.add_argument("--confere", type=float, default=3.0, help="s entre as conferências de quem sumiu")
    a = ap.parse_args()
    ob = Objetos(a)
    print(f"📦 objetos da sala em http://0.0.0.0:{a.porta}/objetos.json", flush=True)
    sobe_http(a.porta, ob)


if __name__ == "__main__":
    main()
