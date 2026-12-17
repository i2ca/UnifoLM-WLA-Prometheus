"""JANELA DE CALIBRAÇÃO das câmeras com o lidar (10/11/2026) — Prometheus Studio.

Para cada câmera (a panorâmica nova, em cima da cabeça, e a D435i antiga da cabeça) acha a pose dela em relação ao
LIDAR DESVIRADO (o mesmo quadro do resto do sistema): p_cam = R · p_lidar + t (a mesma convenção de RCL_D435/PCL_D435).
  - a imagem da câmera com os pontos do lidar desenhados por cima (cor = distância): calibrado = pontos em cima das bordas;
  - ajuste manual: roll/pitch/yaw (°) e x/y/z (cm), ao vivo;
  - AUTOMÁTICO (ICP): a nuvem da profundidade da câmera é encaixada na nuvem do lidar (ponto a ponto, raio de busca
    diminuindo), partindo do ajuste atual — chegue perto à mão e depois refine no automático;
  - medida ao vivo: % dos pontos do lidar que caem na imagem e batem com a profundidade medida (±5 cm);
  - Salvar: ~/.config/LCAD/calib_cameras.json; com as duas câmeras salvas mostra a pose da nova EM RELAÇÃO à antiga.
"""
import base64
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import zmq
from PyQt5 import QtCore, QtGui, QtWidgets

import mapa_ocupacao as mo

ARQ = Path("~/.config/LCAD/calib_cameras.json").expanduser()
FLIP = np.diag([1.0, -1.0, -1.0])
# base "olhando para a FRENTE": z da câmera = x do lidar, x da câmera = -y, y da câmera = -z. Os ângulos da janela são
# EM CIMA desta base (perto de zero = intuitivos): inclinação (eixo x da câmera), giro (eixo y), rolagem (eixo z).
RB = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])
NOMES = {"inclinação": ("cima/baixo", "°"), "giro": ("esq/dir", "°"), "rolagem": ("", "°"),
         "frente": ("posição da câmera", " cm"), "esquerda": ("", " cm"), "cima": ("", " cm")}
CAMS = {"panorâmica (em cima da cabeça)": {"cor": "head_panoramica", "prof": "head_panoramica_depth", "chave": "panoramica"},
        "cabeça (D435i antiga)": {"cor": "head_d435_raw", "prof": "head_d435_depth", "chave": "cabeca"}}


def rpy_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def R_rpy(R):
    p = -np.arcsin(np.clip(R[2, 0], -1, 1))
    return np.arctan2(R[2, 1], R[2, 2]), p, np.arctan2(R[1, 0], R[0, 0])


def kabsch(A, B):
    """R, t com B ≈ R·A + t."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def vizinho(A, B, lote=800):
    """Para cada ponto de A, o índice e a distância do mais perto em B (força bruta em lotes)."""
    idx, dist = np.empty(len(A), int), np.empty(len(A))
    for i in range(0, len(A), lote):
        d = ((A[i:i + lote, None, :] - B[None]) ** 2).sum(-1)
        j = d.argmin(1)
        idx[i:i + lote], dist[i:i + lote] = j, np.sqrt(d[np.arange(len(j)), j])
    return idx, dist


class JanelaCalibracao(QtWidgets.QWidget):
    def __init__(self, robo, evento=print):
        super().__init__(None, QtCore.Qt.Window)
        self.robo, self.evento = robo, evento
        self.setWindowTitle("Prometheus · calibração câmera ↔ lidar")
        self.resize(1450, 860)
        self.setMinimumSize(1050, 680)
        self.ativo, self.trava = True, threading.Lock()
        self.cor = self.prof = None
        self.intr = {}
        self.lidar = None
        self.salvo = json.loads(ARQ.read_text()) if ARQ.exists() else {}
        # ── interface ──
        self.img = QtWidgets.QLabel("esperando a câmera…")
        self.img.setAlignment(QtCore.Qt.AlignCenter)
        self.img.setMinimumSize(640, 360)
        self.img.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.cam = QtWidgets.QComboBox()
        self.cam.addItems(list(CAMS))
        self.cam.currentTextChanged.connect(self._troca_cam)
        self.sl = {}
        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.addRow("câmera", self.cam)
        for k, (lo, hi, esc, rot) in {"inclinação": (-90, 90, 10, "°"), "giro": (-90, 90, 10, "°"), "rolagem": (-90, 90, 10, "°"),
                                      "frente": (-60, 60, 10, " cm"), "esquerda": (-60, 60, 10, " cm"), "cima": (-20, 80, 10, " cm")}.items():
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(1)
            s.setSingleStep(0.2 if rot == "°" else 0.5)
            s.setSuffix(rot)
            s.setKeyboardTracking(False)
            s.valueChanged.connect(self._desenha)
            s.setMinimumHeight(28)
            s.setMinimumWidth(118)
            self.sl[k] = s
            if NOMES[k][0]:
                s.setToolTip(NOMES[k][0])
            form.addRow(k, s)
        self.alpha = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.alpha.setRange(1, 6)
        self.alpha.setValue(2)
        form.addRow("tamanho do ponto", self.alpha)
        bt_auto = QtWidgets.QPushButton("Automático (ICP)")
        bt_auto.clicked.connect(self._auto)
        bt_salva = QtWidgets.QPushButton("Salvar calibração")
        bt_salva.clicked.connect(self._salva)
        bt_rev = QtWidgets.QPushButton("Voltar ao salvo")
        bt_rev.clicked.connect(lambda: self._troca_cam(self.cam.currentText()))
        self.medida = QtWidgets.QLabel()
        self.medida.setWordWrap(True)
        self.rel = QtWidgets.QLabel()
        self.rel.setWordWrap(True)
        dica = QtWidgets.QLabel("Calibrado = os pontos do lidar (coloridos pela distância) caem em cima das bordas de paredes, "
                                "mesas e objetos. Chegue perto à mão (giros primeiro) e refine no Automático. Ponha algo "
                                "com quinas na frente (uma caixa) para ficar mais fácil.")
        dica.setWordWrap(True)
        dica.setObjectName("sutil")
        lado = QtWidgets.QVBoxLayout()
        lado.addLayout(form)
        for w in (bt_auto, bt_salva, bt_rev, self.medida, self.rel, dica):
            lado.addWidget(w)
        lado.addStretch(1)
        ld = QtWidgets.QWidget()
        ld.setLayout(lado)
        ld.setMinimumWidth(360)
        for b in (bt_auto, bt_salva, bt_rev):
            b.setMinimumHeight(34)
        rola = QtWidgets.QScrollArea()
        rola.setWidget(ld)
        rola.setWidgetResizable(True)
        rola.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        rola.setMinimumWidth(400)
        # 10/11: divisor arrastável (antes largura fixa: a janela redimensionava mal)
        div = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        div.addWidget(self.img)
        div.addWidget(rola)
        div.setStretchFactor(0, 1)
        div.setStretchFactor(1, 0)
        div.setSizes([1000, 430])
        div.setCollapsible(0, False)
        div.setCollapsible(1, False)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(div)
        threading.Thread(target=self._camera, daemon=True).start()
        threading.Thread(target=self._lidar, daemon=True).start()
        t = QtCore.QTimer(self)
        t.timeout.connect(self._desenha)
        t.start(250)
        self._troca_cam(self.cam.currentText())

    # ── dados ──
    def _camera(self):
        s = zmq.Context.instance().socket(zmq.SUB)
        s.setsockopt_string(zmq.SUBSCRIBE, "")
        s.setsockopt(zmq.RCVHWM, 2)
        s.setsockopt(zmq.RCVTIMEO, 1000)
        s.connect(f"tcp://{self.robo}:5555")
        while self.ativo:
            try:
                d = json.loads(s.recv_multipart()[0])
            except Exception:  # noqa: BLE001
                continue
            c = CAMS[self.cam.currentText()]
            ims = d.get("images") or {}
            self.intr = (d.get("servidor") or {}).get("intrinsecos") or {}
            if c["cor"] in ims and c["prof"] in ims:
                cor = cv2.imdecode(np.frombuffer(base64.b64decode(ims[c["cor"]]), np.uint8), cv2.IMREAD_COLOR)
                prof = cv2.imdecode(np.frombuffer(base64.b64decode(ims[c["prof"]]), np.uint8), cv2.IMREAD_UNCHANGED)
                with self.trava:
                    self.cor, self.prof = cor, prof
            time.sleep(0.2)

    def _lidar(self):
        s = zmq.Context.instance().socket(zmq.SUB)
        s.setsockopt_string(zmq.SUBSCRIBE, "")
        s.setsockopt(zmq.RCVHWM, 4)
        s.setsockopt(zmq.RCVTIMEO, 1000)
        s.connect(f"tcp://{self.robo}:5558")
        junta = []
        while self.ativo:
            try:
                _, b = s.recv_multipart()
            except Exception:  # noqa: BLE001
                continue
            P = np.frombuffer(b, np.float32).reshape(-1, 4)[:, :3] @ FLIP.T      # lidar DESVIRADO
            junta = (junta + [P])[-6:]
            with self.trava:
                self.lidar = np.concatenate(junta)

    def K(self, larg):
        """Intrínsecos da câmera escolhida, na largura pedida (cor ou profundidade)."""
        c = CAMS[self.cam.currentText()]
        if c["chave"] == "panoramica":
            k = self.intr.get("Panoramica")
            if not k:
                return None
            e = larg / k["w"]
            return {"fx": k["fx"] * e, "fy": k["fy"] * e, "cx": k["cx"] * e, "cy": k["cy"] * e}
        k = mo.K_D435
        e = larg / k["w"]
        return {"fx": k["fx"] * e, "fy": k["fy"] * e, "cx": k["cx"] * e, "cy": k["cy"] * e}

    # ── pose ──
    def pose(self):
        """(R, t) com p_cam = R · p_lidar + t, a partir dos ângulos (sobre a base olhando para a frente) e da POSIÇÃO
        da câmera no lidar (frente, esquerda, cima)."""
        R = rpy_R(*(np.radians(self.sl[k].value()) for k in ("inclinação", "giro", "rolagem"))) @ RB
        c = np.array([self.sl[k].value() for k in ("frente", "esquerda", "cima")]) / 100.0
        return R, -R @ c

    def poe_pose(self, R, t):
        for k, v in zip(("inclinação", "giro", "rolagem"), np.degrees(R_rpy(R @ RB.T))):
            self.sl[k].blockSignals(True)
            self.sl[k].setValue(float(v))
            self.sl[k].blockSignals(False)
        for k, v in zip(("frente", "esquerda", "cima"), -R.T @ t * 100):
            self.sl[k].blockSignals(True)
            self.sl[k].setValue(float(v))
            self.sl[k].blockSignals(False)
        self._desenha()

    def _troca_cam(self, nome):
        chave = CAMS[nome]["chave"]
        if chave in self.salvo:
            R, t = np.array(self.salvo[chave]["R"]), np.array(self.salvo[chave]["t"])
        elif chave == "cabeca":
            R, t = mo.RCL_D435.copy(), mo.PCL_D435.copy()      # partida: a calibração antiga da D435i (caixa, GICP)
        else:
            # partida da NOVA: olhando para a FRENTE (z da câmera = x do lidar, x = -y, y = -z), ~10° para baixo,
            # uns 25 cm acima e 5 cm à frente do lidar — a busca grossa do Automático acha o resto
            R = rpy_R(np.radians(10), 0, 0) @ RB
            t = -R @ np.array([0.05, 0.0, 0.25])
        with self.trava:
            self.cor = self.prof = None
        self.poe_pose(R, t)
        self._relativa()

    # ── desenho e medida ──
    def _desenha(self):
        with self.trava:
            cor, prof, L = self.cor, self.prof, self.lidar
        if cor is None or L is None:
            return
        R, t = self.pose()
        Pc = L @ R.T + t
        Pc = Pc[(Pc[:, 2] > 0.25) & (Pc[:, 2] < 8.0)]
        H, W = cor.shape[:2]
        k = self.K(W)
        if k is None:
            self.medida.setText("sem os intrínsecos da câmera (servidor de câmeras antigo?)")
            return
        u = (k["fx"] * Pc[:, 0] / Pc[:, 2] + k["cx"]).astype(int)
        v = (k["fy"] * Pc[:, 1] / Pc[:, 2] + k["cy"]).astype(int)
        den = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v, z = u[den], v[den], Pc[den, 2]
        img = cor.copy()
        cm = cv2.applyColorMap(np.clip((z - 0.3) / 4.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO).reshape(-1, 3)[:, ::-1]
        r = self.alpha.value()
        for (uu, vv), c in zip(np.c_[u, v][::2], cm[::2]):
            cv2.circle(img, (int(uu), int(vv)), r, tuple(int(x) for x in c), -1)
        # medida: o lidar bate com a profundidade da câmera?
        txt = f"{len(u)} pontos do lidar na imagem"
        if prof is not None and len(u):
            hp, wp = prof.shape[:2]
            up, vp = (u * wp / W).astype(int), (v * hp / H).astype(int)
            zm = prof[np.clip(vp, 0, hp - 1), np.clip(up, 0, wp - 1)].astype(np.float32) / 1000.0
            val = zm > 0.2
            if val.sum() > 20:
                bate = np.abs(zm[val] - z[val]) < 0.05
                txt += f" · {100 * bate.mean():.0f}% batem com a profundidade (±5 cm) · erro mediano {100 * np.median(np.abs(zm[val] - z[val])):.1f} cm"
        self.medida.setText(txt)
        q = QtGui.QImage(img.data, W, H, 3 * W, QtGui.QImage.Format_RGB888)   # o servidor publica em RGB
        self.img.setPixmap(QtGui.QPixmap.fromImage(q).scaled(self.img.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def _auto(self):
        """ICP ponto a ponto: nuvem da profundidade da câmera (no quadro da câmera) x nuvem do lidar levada pela pose
        atual; raio de busca 30 -> 4 cm. Corrige a pose por cima da atual."""
        with self.trava:
            prof, L = self.prof, self.lidar
        if prof is None or L is None:
            self.evento("calibração: sem profundidade ou sem lidar")
            return
        hp, wp = prof.shape[:2]
        k = self.K(wp)
        vv, uu = np.nonzero(prof[::3, ::3] > 0)
        vv, uu = vv * 3, uu * 3
        z = prof[vv, uu].astype(np.float32) / 1000.0
        ok = (z > 0.3) & (z < 4.0)
        C = np.c_[(uu[ok] - k["cx"]) / k["fx"] * z[ok], (vv[ok] - k["cy"]) / k["fy"] * z[ok], z[ok]]
        rng = np.random.default_rng(0)
        C = C[rng.choice(len(C), min(2500, len(C)), replace=False)]
        R, t = self.pose()
        Lsel = L[np.linalg.norm(L, axis=1) < 5.0]
        Lsel = Lsel[rng.choice(len(Lsel), min(6000, len(Lsel)), replace=False)]
        # 1) BUSCA GROSSA dos giros em volta do atual (o ICP só refina se começar perto)
        Cp = C[rng.choice(len(C), min(500, len(C)), replace=False)]
        Lp = Lsel[rng.choice(len(Lsel), min(2500, len(Lsel)), replace=False)]
        cam_pos = -R.T @ t                                    # posição da câmera no lidar (fica fixa na busca)
        melhor = (-1, R)
        for dp in np.radians(np.arange(-30, 31, 5)):
            for dr in np.radians(np.arange(-10, 11, 5)):
                for dy in np.radians(np.arange(-25, 26, 5)):
                    Rn = rpy_R(dp, dy, dr) @ R                # giro no quadro da CÂMERA (x: pitch, y: yaw, z: roll)
                    _, d = vizinho(Cp, Lp @ Rn.T - Rn @ cam_pos)
                    sc = (d < 0.10).mean()
                    if sc > melhor[0]:
                        melhor = (sc, Rn)
        R = melhor[1]
        t = -R @ cam_pos
        self.evento(f"calibração: busca grossa — {100 * melhor[0]:.0f}% dos pontos da câmera com lidar a < 10 cm")
        if len(C) < 200 or len(Lsel) < 200:
            self.evento("calibração: poucos pontos em comum (aponte a câmera para onde o lidar vê)")
            return
        def nota(R_, t_):
            _, d_ = vizinho(C, Lsel @ R_.T + t_)
            return (d_ < 0.05).mean(), d_
        R0, t0 = R, t
        n0, _ = nota(R0, t0)
        for raio in (0.20, 0.12, 0.08, 0.06, 0.05, 0.04, 0.04, 0.04):
            Lc = Lsel @ R.T + t
            j, d = vizinho(C, Lc)
            m = d < raio
            if m.sum() < 150:
                break
            dR, dt = kabsch(Lc[j[m]], C[m])       # leva o lidar (já no quadro da câmera) para cima da nuvem da câmera
            R, t = dR @ R, dR @ t + dt
        n1, d = nota(R, t)
        giro = np.degrees(np.arccos(np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1)))
        desloc = np.linalg.norm(-R.T @ t - (-R0.T @ t0))
        if n1 <= n0 or giro > 25 or desloc > 0.30:
            self.poe_pose(R0, t0)
            self.evento(f"calibração: o ICP não melhorou ({100 * n0:.0f}% -> {100 * n1:.0f}%, {giro:.0f}°, {100 * desloc:.0f} cm) — "
                        "fiquei com a busca grossa. Deixe a cena parada (sem gente andando) e tente de novo.")
            return
        self.poe_pose(R, t)
        self.evento(f"calibração automática: {100 * n0:.0f}% -> {100 * n1:.0f}% dos pontos a < 5 cm · erro mediano "
                    f"{100 * np.median(d[d < 0.1]):.1f} cm")

    def _salva(self):
        R, t = self.pose()
        chave = CAMS[self.cam.currentText()]["chave"]
        self.salvo[chave] = {"R": R.tolist(), "t": t.tolist(),
                             "angulos_graus": {k: self.sl[k].value() for k in ("inclinação", "giro", "rolagem")},
                             "posicao_cm": {k: self.sl[k].value() for k in ("frente", "esquerda", "cima")},
                             "convencao": "p_cam = R · p_lidar_desvirado + t", "data": time.strftime("%Y-%m-%d %H:%M")}
        ARQ.parent.mkdir(parents=True, exist_ok=True)
        ARQ.write_text(json.dumps(self.salvo, indent=1, ensure_ascii=False))
        self.evento(f"calibração da câmera '{chave}' salva em {ARQ}")
        self._relativa()

    def _relativa(self):
        if "panoramica" in self.salvo and "cabeca" in self.salvo:
            T = lambda c: np.r_[np.c_[np.array(self.salvo[c]["R"]), np.array(self.salvo[c]["t"])], [[0, 0, 0, 1]]]  # noqa: E731
            M = T("panoramica") @ np.linalg.inv(T("cabeca"))       # câmera antiga -> câmera nova
            r = np.degrees(R_rpy(M[:3, :3]))
            self.rel.setText(f"<b>nova em relação à antiga</b>: giro ({r[0]:+.1f}°, {r[1]:+.1f}°, {r[2]:+.1f}°), "
                             f"deslocamento ({100 * M[0, 3]:+.1f}, {100 * M[1, 3]:+.1f}, {100 * M[2, 3]:+.1f}) cm")
        else:
            self.rel.setText("salve as duas câmeras para ver a pose da nova em relação à antiga")

    def closeEvent(self, e):
        self.ativo = False
        super().closeEvent(e)
