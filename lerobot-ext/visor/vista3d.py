"""Prometheus Studio — o MUNDO 3D (09/11/2026): G1 do URDF com os dedos, nuvens do lidar e da D435i, a sala do
nvblox e o rastro do FAST-LIO, em OpenGL (pyqtgraph.opengl).

Referencial:  "robô"  o G1 parado no centro (pelve) e a sala se mexendo em volta;
              "sala"  a sala parada e o G1 andando dentro dela (precisa do mapa da sala com o FAST-LIO).
Câmera:       órbita (girar em volta do ponto), seguir (o centro acompanha o robô), atrás do robô (terceira pessoa,
              gira junto com ele), livre (W A S D anda, Q/E sobe/desce, setas giram).
"""
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PyQt5 import QtCore, QtGui, QtWidgets

from fontes import RAIZ, T44
from fk_g1 import NOMES, _eixo, _rpy

ASSETS = RAIZ / "assets" / "g1"
# 09/11: só o SLAM da Unitree ativo (o nosso FAST-LIO + mapa da sala foi desligado: dois mapas davam conflito)
# 09/11 (noite): só o mapa do PRÓPRIO ROBÔ (SLAM da Unitree). O nvblox/FAST-LIO (mapa da sala) saiu do app.
CAMADAS = [("robô", True), ("lidar", True), ("câmera RGB", True), ("câmera extra", True), ("mapa do robô", True), ("trajeto", True),
           ("objetos", True), ("navegação", True), ("grade", True)]
DESLIGADAS = set()   # começam desligadas mesmo que o arranjo salvo diga o contrário
CORES_OBJ = [(0.24, 0.90, 1.0, 1.0), (1.0, 0.55, 0.20, 1.0), (0.45, 1.0, 0.45, 1.0), (1.0, 0.40, 0.75, 1.0),
             (1.0, 0.90, 0.30, 1.0), (0.65, 0.55, 1.0, 1.0)]


def arestas_caixa(c, t, yaw):
    """As 12 arestas (24 pontos, modo 'lines') de uma caixa em pé no referencial da sala."""
    x, y, z = np.array(t) / 2
    v = np.array([[sx * x, sy * y, sz * z] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    v = v @ R.T + np.array(c)
    pares = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    return np.array([v[i] for p_ in pares for i in p_], np.float32)
MODOS_CAMERA = ["órbita", "seguir", "atrás do robô", "livre"]
REFERENCIAIS = ["mapa do robô", "robô"]


def le_stl(arq):
    b = Path(arq).read_bytes()
    if b[:5] == b"solid" and b"facet" in b[:400]:
        v = [list(map(float, l.split()[1:4])) for l in b.decode(errors="ignore").splitlines() if l.strip().startswith("vertex")]
        return np.array(v, np.float32).reshape(-1, 3, 3)
    n = int(np.frombuffer(b[80:84], np.uint32)[0])
    reg = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return reg["v"].copy()


def visuais_urdf():
    raiz = ET.parse(ASSETS / "g1_body29_hand14.urdf").getroot()
    out = {}
    for link in raiz.findall("link"):
        vis = link.find("visual")
        if vis is None or vis.find("geometry/mesh") is None:
            continue
        o = vis.find("origin")
        xyz = np.array(list(map(float, (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split())))
        rpy = list(map(float, (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()))
        arq = ASSETS / vis.find("geometry/mesh").get("filename")
        if arq.exists():
            out[link.get("name")] = (le_stl(arq), T44(_rpy(*rpy), xyz))
    return out


def poses_links(fk, juntas):
    poses, pilha = {"pelvis": np.eye(4)}, ["pelvis"]
    while pilha:
        pai = pilha.pop()
        for filho in fk.filhos.get(pai, []):
            j = fk.junta_do_filho[filho]
            T = poses[pai] @ T44(j["R"], j["p"])
            if j["tipo"] in ("revolute", "continuous") and j["nome"] in juntas:
                T = T @ T44(_eixo(j["eixo"], juntas[j["nome"]]), np.zeros(3))
            poses[filho] = T
            pilha.append(filho)
    return poses


def tr(T):
    return pg.Transform3D(*np.asarray(T, float).ravel())


class GL(gl.GLViewWidget):
    """O GLViewWidget com o modo LIVRE: W A S D anda no plano da vista, Q/E sobe e desce (Shift = mais rápido)."""

    def __init__(self):
        super().__init__()
        self.livre = False
        self.setFocusPolicy(QtCore.Qt.ClickFocus)

    def keyPressEvent(self, ev):
        if self.livre:
            passo = 0.25 if ev.modifiers() & QtCore.Qt.ShiftModifier else 0.06
            d = {QtCore.Qt.Key_W: (0, passo, 0), QtCore.Qt.Key_S: (0, -passo, 0), QtCore.Qt.Key_A: (-passo, 0, 0),
                 QtCore.Qt.Key_D: (passo, 0, 0), QtCore.Qt.Key_Q: (0, 0, passo), QtCore.Qt.Key_E: (0, 0, -passo)}.get(ev.key())
            if d is not None:
                az = np.radians(self.opts["azimuth"])
                frente = np.array([-np.cos(az), -np.sin(az), 0.0])     # para onde a câmera olha (no chão)
                lado = np.array([-frente[1], frente[0], 0.0])
                v = d[0] * -lado + d[1] * frente + np.array([0, 0, d[2]])
                c = self.opts["center"]
                self.opts["center"] = pg.Vector(c.x() + v[0], c.y() + v[1], c.z() + v[2])
                self.update()
                return
        super().keyPressEvent(ev)


class Vista3D(QtWidgets.QWidget):
    def __init__(self, fontes):
        super().__init__()
        self.f = fontes
        self.gl = GL()
        self.gl.setBackgroundColor((12, 15, 22))
        self.grade = gl.GLGridItem(size=QtGui.QVector3D(12, 12, 1))
        self.grade.setSpacing(0.25, 0.25, 0.25)
        self.grade.setColor((70, 82, 110, 110))
        self.gl.addItem(self.grade)
        self.eixos = gl.GLAxisItem(size=QtGui.QVector3D(0.2, 0.2, 0.2))
        self.gl.addItem(self.eixos)
        self.robo = {}
        for link, (F, T_lv) in visuais_urdf().items():
            it = gl.GLMeshItem(vertexes=F, smooth=False, shader="shaded", color=(0.70, 0.73, 0.80, 1.0), glOptions="opaque")
            self.gl.addItem(it)
            self.robo[link] = (it, T_lv)
        # pontos e linhas com teste de PROFUNDIDADE (o "additive" desenhava por cima do robô)
        # 10/11: lidar AO VIVO em laranja forte, o mapa salvo em tons frios: onde o laranja cai em cima do mapa, a localização bate
        self.lidar = gl.GLScatterPlotItem(size=2, pxMode=True, color=(1.0, 0.50, 0.12, 1.0), glOptions="opaque")
        self.cam = gl.GLScatterPlotItem(size=3, pxMode=True, glOptions="opaque")
        self.cam_pan = gl.GLScatterPlotItem(size=3, pxMode=True, glOptions="opaque")   # 10/11: a câmera extra (de cima)
        self.rastro = gl.GLLinePlotItem(color=(1.0, 0.82, 0.24, 1.0), width=3, antialias=True, glOptions="opaque")
        self.acumulada = gl.GLScatterPlotItem(size=2, pxMode=True, glOptions="opaque")   # nuvem da sala (LIO-SAM)
        self.slam = gl.GLScatterPlotItem(size=2, pxMode=True, glOptions="opaque")        # 09/11: SLAM da Unitree
        self.slam_rastro = gl.GLLinePlotItem(color=(0.3, 1.0, 0.6, 1.0), width=3, antialias=True, glOptions="opaque")
        for it in (self.lidar, self.cam, self.cam_pan, self.rastro, self.acumulada, self.slam, self.slam_rastro):
            it.setVisible(False)
            self.gl.addItem(it)
        # 13/11: NAVEGAÇÃO no 3D (o que o mapa 2D planejou): caminho tracejado ciano, nós amarelos, destino (poste vermelho
        # com a seta da direção final) e os LUGARES anotados (poste ciano com o nome)
        self.nav = None                            # o PainelNavegacao (o studio liga)
        self.nav_plano = gl.GLLinePlotItem(color=(0.24, 0.86, 1.0, 1.0), width=4, antialias=True, glOptions="opaque")
        self.nav_nos = gl.GLScatterPlotItem(size=12, pxMode=True, color=(1.0, 0.78, 0.24, 1.0), glOptions="opaque")
        self.nav_alvo = gl.GLLinePlotItem(mode="lines", color=(1.0, 0.35, 0.35, 1.0), width=5, antialias=True,
                                          glOptions="opaque")
        self.nav_lug = gl.GLLinePlotItem(mode="lines", color=(0.24, 0.86, 1.0, 1.0), width=4, antialias=True,
                                         glOptions="opaque")
        for it in (self.nav_plano, self.nav_nos, self.nav_alvo, self.nav_lug):
            it.setVisible(False)
            self.gl.addItem(it)
        self.nav_txt, self._nav_sig = [], None
        self.sala = None                           # a malha só nasce quando chega (malha vazia quebra o desenho)
        self.caixas = {}                           # id do objeto -> (linhas, texto)
        self.tam_pontos = 2
        # barra: camadas, referencial, câmera
        barra = QtWidgets.QToolBar()
        self.acoes = {}
        for nome, padrao in CAMADAS:
            a = barra.addAction(nome)
            a.setCheckable(True)
            a.setChecked(padrao)
            self.acoes[nome] = a
        barra.addSeparator()
        barra.addWidget(QtWidgets.QLabel(" referencial "))
        self.ref = QtWidgets.QComboBox()
        self.ref.addItems(REFERENCIAIS)
        self.ref.setToolTip("robô: o G1 parado e a sala em volta · sala: a sala parada e o G1 andando dentro dela")
        barra.addWidget(self.ref)
        barra.addWidget(QtWidgets.QLabel(" câmera "))
        self.modo = QtWidgets.QComboBox()
        self.modo.addItems(MODOS_CAMERA)
        self.modo.setToolTip("órbita: girar com o mouse · seguir: acompanha o robô · atrás do robô: terceira pessoa · "
                             "livre: W A S D anda, Q/E sobe/desce (clique na vista antes)")
        self.modo.currentTextChanged.connect(self._modo)
        barra.addWidget(self.modo)
        barra.addSeparator()
        barra.addAction("⟲ padrão", self.padrao)
        barra.addAction("⬇ de cima", lambda: self.gl.setCameraPosition(distance=6.0, elevation=89, azimuth=-90))
        barra.addAction("salvar imagem", self.salva_imagem)
        self.info = QtWidgets.QLabel()
        self.info.setObjectName("sutil")
        # 09/11: nem a barra nem a linha de informação podem forçar a largura da janela (com a barra inteira o mínimo
        # passava de 2200 px e a janela não maximizava na tela do notebook, 2880 px lógicos com escala 133%)
        self.info.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        rola = QtWidgets.QScrollArea()
        rola.setWidget(barra)
        rola.setWidgetResizable(True)
        rola.setFrameShape(QtWidgets.QFrame.NoFrame)
        rola.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        rola.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        rola.setFixedHeight(barra.sizeHint().height() + 12)
        self.aviso = QtWidgets.QLabel("ROBÔ DESLIGADO OU SEM CONEXÃO\n(as juntas não chegam — o resto continua)", self.gl)
        self.aviso.setAlignment(QtCore.Qt.AlignCenter)
        self.aviso.setStyleSheet("background:rgba(20,10,12,190);color:#f0868a;border:1px solid #5a2228;"
                                 "border-radius:10px;padding:14px 22px;font-weight:700")
        self.aviso.adjustSize()
        self.aviso.hide()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(rola)
        lay.addWidget(self.gl, 1)
        lay.addWidget(self.info)
        self.padrao()
        self._vistos, self._chave, self._base_ant = {}, None, None
        self._t_quadros, self.fps = [], 0

    # ── controles ──
    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.aviso.move((self.gl.width() - self.aviso.width()) // 2, 40)

    def estado(self):
        return {"camadas": {n: a.isChecked() for n, a in self.acoes.items()}, "ref": self.ref.currentText(),
                "modo": self.modo.currentText()}

    def aplica(self, d):
        d = d or {}
        for n, v in (d.get("camadas") or {}).items():
            if n in self.acoes and n not in DESLIGADAS:
                self.acoes[n].setChecked(bool(v))
        if d.get("ref") in REFERENCIAIS:
            self.ref.setCurrentText(d["ref"])
        if d.get("modo") in MODOS_CAMERA:
            self.modo.setCurrentText(d["modo"])

    def _modo(self, m):
        self.gl.livre = m == "livre"
        if m == "livre":
            self.gl.setFocus()

    def padrao(self):
        self.gl.setCameraPosition(distance=2.8, elevation=22, azimuth=-135)
        self.gl.opts["center"] = pg.Vector(0.35, 0, -0.2)

    def ver(self, nome):
        nome = {"SLAM Unitree": "mapa do robô"}.get(nome, nome)
        return nome in self.acoes and self.acoes[nome].isChecked()

    def salva_imagem(self):
        h = Path.home()
        pasta = next((p for p in (h / "Imagens", h / "Pictures") if p.exists()), h)
        arq = pasta / time.strftime("prometheus_3d_%Y%m%d_%H%M%S.png")
        self.gl.grabFramebuffer().save(str(arq))
        self.info.setText(f"  imagem salva: {arq}")
        return arq

    def tamanho_pontos(self, n):
        self.tam_pontos = int(n)
        self.lidar.setData(size=self.tam_pontos)
        self.cam.setData(size=self.tam_pontos + 1)
        self.acumulada.setData(size=self.tam_pontos)

    def _objetos(self, sala_na_tela, mapa_na_tela, novo):
        """09/11: as caixas 3D dos objetos que o ER-1 marcou (objetos_sala.py), com o nome, paradas no quadro delas:
        "unitree" (o mapa da localização da Unitree, o padrão agora) ou "sala" (o mapa_sala.py antigo)."""
        f = self.f
        lista = ((f.http.get("objetos") or {}).get("objetos") or []) if f.fresco("objetos", 5) else []
        quadro = {o["id"]: o.get("quadro", "sala") for o in lista}
        if novo("objetos"):
            ids = {o["id"] for o in lista}
            for i in list(self.caixas):
                if i not in ids:
                    for it in self.caixas.pop(i):
                        self.gl.removeItem(it)
            for o in lista:
                cor = CORES_OBJ[o["id"] % len(CORES_OBJ)]
                pts = arestas_caixa(o["centro"], o["tamanho"], o["yaw"])
                topo = np.array(o["centro"]) + [0, 0, o["tamanho"][2] / 2 + 0.04]
                if o["id"] not in self.caixas:
                    li = gl.GLLinePlotItem(pos=pts, mode="lines", color=cor, width=2.5, antialias=True, glOptions="opaque")
                    tx = gl.GLTextItem(pos=topo, text=o.get("pt") or o["nome"], color=tuple(int(255 * c) for c in cor))
                    for it in (li, tx):
                        self.gl.addItem(it)
                    self.caixas[o["id"]] = (li, tx)
                else:
                    li, tx = self.caixas[o["id"]]
                    li.setData(pos=pts)
                    tx.setData(pos=topo, text=o.get("pt") or o["nome"])
        for i, (li, tx) in self.caixas.items():
            T = mapa_na_tela if quadro.get(i) == "unitree" else sala_na_tela
            ver = self.ver("objetos") and T is not None
            li.setVisible(ver)
            tx.setVisible(ver)
            if ver:
                li.setTransform(tr(T))
                tx.setTransform(tr(T))

    def _navegacao(self, T_tela_mapa, Ts):
        """13/11: o caminho/destino planejado no mapa 2D e os lugares anotados, no mapa da Unitree (no chão)."""
        nav = self.nav
        ver = self.ver("navegação") and nav is not None and T_tela_mapa is not None
        for it in (self.nav_plano, self.nav_nos, self.nav_alvo, self.nav_lug, *self.nav_txt):
            it.setVisible(False)
        if not ver:
            return
        z = float(Ts[2, 3]) - 0.74 + 0.03                     # chão (0,74 m abaixo da pelve), um pouco acima
        d = nav.destino
        lug = [(g["nome"], g["x"], g["y"], g["yaw"]) for g in nav.lugares]
        sig = (id(d), None if d is None else (d["x"], d["y"], d["yaw"]), tuple(lug), round(z, 2))
        if sig != self._nav_sig:
            self._nav_sig = sig
            if d is not None and d.get("caminho") is not None and len(d["caminho"]) > 1:
                c = np.asarray(d["caminho"], np.float32)
                self.nav_plano.setData(pos=np.c_[c, np.full(len(c), z, np.float32)])
                self.nav_nos.setData(pos=np.array([[n[0], n[1], z + 0.02] for n in d["nos"]], np.float32))
                x, y, yw = d["x"], d["y"], d["yaw"]
                ponta = [x + 0.45 * np.cos(yw), y + 0.45 * np.sin(yw)]
                self.nav_alvo.setData(pos=np.array([[x, y, z], [x, y, z + 0.9],                       # poste
                                                    [x, y, z + 0.05], [*ponta, z + 0.05],              # direção final
                                                    [*ponta, z + 0.05], [x + 0.32 * np.cos(yw + 0.35), y + 0.32 * np.sin(yw + 0.35), z + 0.05],
                                                    [*ponta, z + 0.05], [x + 0.32 * np.cos(yw - 0.35), y + 0.32 * np.sin(yw - 0.35), z + 0.05]],
                                                   np.float32))
            for t in self.nav_txt:
                self.gl.removeItem(t)
            self.nav_txt = []
            seg = []
            for nome, x, y, yw in lug:
                seg += [[x, y, z], [x, y, z + 1.1]]
                if yw is not None:
                    seg += [[x, y, z + 0.05], [x + 0.35 * np.cos(yw), y + 0.35 * np.sin(yw), z + 0.05]]
                tx = gl.GLTextItem(pos=(x, y, z + 1.18), text=nome, color=(60, 220, 255, 255))
                self.gl.addItem(tx)
                self.nav_txt.append(tx)
            if d is not None:
                tx = gl.GLTextItem(pos=(d["x"], d["y"], z + 0.98), text=f"destino: {d['nome']}", color=(255, 110, 110, 255))
                self.gl.addItem(tx)
                self.nav_txt.append(tx)
            if seg:
                self.nav_lug.setData(pos=np.array(seg, np.float32))
        tem_cam = d is not None and d.get("caminho") is not None and len(d["caminho"]) > 1
        T = tr(T_tela_mapa)
        for it, vis in ((self.nav_plano, tem_cam), (self.nav_nos, tem_cam), (self.nav_alvo, tem_cam),
                        (self.nav_lug, bool(lug))):
            it.setVisible(vis)
            if vis:
                it.setTransform(T)
        for t in self.nav_txt:
            t.setVisible(True)
            t.setTransform(T)

    # ── desenho ──
    def atualiza(self):
        """Só o que mudou vai para a placa de vídeo; o que ficou velho (> 2 s) some da tela."""
        f, vist = self.f, self._vistos

        def novo(k):
            v = f.v.get(k, 0)
            if vist.get(k) == v:
                return False
            vist[k] = v
            return True

        agora = time.time()
        self._t_quadros = [t for t in self._t_quadros if agora - t < 1.0] + [agora]
        self.fps = len(self._t_quadros)
        # a pose do robô na sala (quando o mapa da sala está vivo)
        Ps = f.sala_pose if f.fresco("sala", 3) else None
        T_ps = np.array(Ps["T_pelve_sala"]) if Ps and Ps.get("T_pelve_sala") and Ps.get("lio_vivo") else None
        # 09/11: sem pose nova (PGX fora, FAST-LIO parado) a sala NÃO some: fica com a última pose conhecida
        if T_ps is not None:
            self._T_ult, self._t_ult = T_ps, agora
        velha = T_ps is None and getattr(self, "_T_ult", None) is not None and agora - self._t_ult < 30
        if velha:
            T_ps = self._T_ult
        na_sala = self.ref.currentText() == "sala" and T_ps is not None
        Ts = f.slam_T if f.fresco("slam", 3) else None               # 09/11: a pose do robô no mapa da Unitree
        if Ts is not None:
            # a pose da Unitree é a do LIDAR (na cabeça, ~1,3 m do chão, alinhada à gravidade): vira a da PELVE pela
            # cinemática das juntas (lidar na pelve); sem juntas, só desce a altura típica
            T_pl = f.T_pelve_lidar()
            Ts = Ts @ np.linalg.inv(T_pl) if T_pl is not None else Ts @ T44(np.eye(3), np.array([0.0, 0.0, -0.55]))
        if self.ref.currentText() == "mapa do robô" and Ts is not None:
            base = Ts                                                 # pelve -> mapa da Unitree (parado na tela)
        else:
            base = np.linalg.inv(T_ps) if na_sala else np.eye(4)    # pelve -> tela
        sala_na_tela = np.eye(4) if na_sala else T_ps                # sala  -> tela
        if not na_sala and Ts is not None and Ps and Ps.get("quadro") == "unitree":
            sala_na_tela = base @ np.linalg.inv(Ts)    # 09/11: a sala (mapa_sala --pose unitree) É o mapa da Unitree
        elif not na_sala and sala_na_tela is not None:
            sala_na_tela = base @ sala_na_tela
        mudou_base = self._base_ant is None or not np.allclose(base, self._base_ant, atol=1e-4)
        self._base_ant = base
        # robô com os dedos
        q, vivo = f.robo.q29()
        juntas = {n: float(v) for n, v in zip(NOMES, q)} if vivo else {}
        juntas.update(f.maos.juntas_urdf())
        chave = tuple(round(v, 3) for v in juntas.values())
        if self.ver("robô") and (chave != self._chave or mudou_base):
            self._chave = chave
            P = poses_links(f.fk, juntas)
            for link, (it, T_lv) in self.robo.items():
                if link in P:
                    it.setTransform(tr(base @ P[link] @ T_lv))
        for it, _ in self.robo.values():
            it.setVisible(self.ver("robô"))
        self.aviso.setVisible(not vivo)
        self.grade.setVisible(self.ver("grade"))
        if mudou_base:
            for it in (self.eixos, self.lidar, self.cam, self.cam_pan):   # 10/11: a câmera extra também segue o robô
                it.setTransform(tr(base))
            # a grade é o chão sob os pés (0,74 m abaixo da pelve), no referencial que estiver na tela (só o yaw)
            yaw = np.arctan2(base[1, 0], base[0, 0])
            Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            self.grade.setTransform(tr(T44(Rz, base[:3, 3] + np.array([0.0, 0.0, -0.74]))))
        # nuvens (no referencial da pelve: só a transformação muda)
        ok_l = self.ver("lidar") and f.lidar is not None and f.fresco("lidar")
        if ok_l and novo("lidar"):
            self.lidar.setData(pos=f.lidar, size=self.tam_pontos)
        self.lidar.setVisible(ok_l)
        ok_c = self.ver("câmera RGB") and f.nuvem_cam is not None and f.fresco("nuvem")
        if ok_c and novo("nuvem"):
            self.cam.setData(pos=f.nuvem_cam[0], color=f.nuvem_cam[1], size=self.tam_pontos + 1)
        self.cam.setVisible(ok_c)
        ok_p = self.ver("câmera extra") and getattr(f, "nuvem_pan", None) is not None and f.fresco("nuvem_pan")
        if ok_p and novo("nuvem_pan"):
            self.cam_pan.setData(pos=f.nuvem_pan[0], color=f.nuvem_pan[1], size=self.tam_pontos + 1)
        self.cam_pan.setVisible(ok_p)
        # sala e rastro
        if f.sala is not None and novo("malha"):
            V, F, C = f.sala
            if self.sala is None:
                self.sala = gl.GLMeshItem(vertexes=V, faces=F, vertexColors=C, smooth=False, glOptions="opaque")
                self.gl.addItem(self.sala)
            else:
                self.sala.setMeshData(vertexes=V, faces=F, vertexColors=C)
        if self.sala is not None:
            self.sala.setVisible(self.ver("sala") and sala_na_tela is not None)
        ok_n = self.ver("nuvem da sala") and f.nuvem_sala is not None and sala_na_tela is not None
        if f.nuvem_sala is not None and novo("nuvem_sala"):
            self.acumulada.setData(pos=f.nuvem_sala[0], color=f.nuvem_sala[1], size=self.tam_pontos)
        self.acumulada.setVisible(ok_n)
        if sala_na_tela is not None:
            self.acumulada.setTransform(tr(sala_na_tela))
        self._objetos(sala_na_tela, None if Ts is None else base @ np.linalg.inv(Ts), novo)
        # 09/11: o SLAM DA UNITREE: a nuvem dele no referencial do mapa dele; em volta do robô pela pose dele
        ok_s = self.ver("SLAM Unitree") and Ts is not None and f.slam_nuvem is not None
        if f.slam_nuvem is not None and novo("slam_nuvem"):
            self.slam.setData(pos=f.slam_nuvem[0], color=f.slam_nuvem[1], size=self.tam_pontos)
        self.slam.setVisible(ok_s)
        self.slam_rastro.setVisible(self.ver("trajeto") and Ts is not None and len(f.slam_rastro) > 1)
        if Ts is not None:
            T_tela_mapa = base @ np.linalg.inv(Ts)       # mapa da Unitree -> pelve -> tela (a pose dele ~ a pelve)
            self.slam.setTransform(tr(T_tela_mapa))
            self.slam_rastro.setTransform(tr(T_tela_mapa))
            if len(f.slam_rastro) > 1:
                self.slam_rastro.setData(pos=np.array(f.slam_rastro, np.float32))
        self._navegacao(None if Ts is None else base @ np.linalg.inv(Ts), Ts)
        rastro = (Ps or {}).get("rastro") or []
        self.rastro.setVisible(self.ver("rastro") and sala_na_tela is not None and len(rastro) > 1)
        if sala_na_tela is not None:
            t_ = tr(sala_na_tela)
            if self.sala is not None:
                self.sala.setTransform(t_)
            self.rastro.setTransform(t_)
            if len(rastro) > 1 and novo("sala"):
                self.rastro.setData(pos=np.array(rastro, np.float32))
        # câmera virtual
        m = self.modo.currentText()
        if m in ("seguir", "atrás do robô"):
            p = base[:3, 3]
            self.gl.opts["center"] = pg.Vector(p[0], p[1], p[2] - 0.2)
            if m == "atrás do robô":
                self.gl.opts["azimuth"] = float(np.degrees(np.arctan2(base[1, 0], base[0, 0]))) + 180.0
            self.gl.update()
        n_lidar = len(f.lidar) if ok_l else 0
        n_cam = len(f.nuvem_cam[0]) if ok_c else 0
        tri = 0 if f.sala is None else len(f.sala[1])
        n_sala = 0 if f.nuvem_sala is None else len(f.nuvem_sala[0])
        extra = ""   # 10/11: o mapa da sala (FAST-LIO/nvblox) saiu do app; o aviso dele só confundia
        if self.ref.currentText() == "sala" and T_ps is None:
            extra = " · referencial da sala indisponível agora (sem pose): mostrando no do robô"
        if self.ref.currentText() == "mapa do robô" and Ts is None:
            extra = " · mapa da Unitree sem pose (SLAM dela desligado?): mostrando no do robô"
        n_slam = 0 if f.slam_nuvem is None else len(f.slam_nuvem[0])
        extra += f" · SLAM Unitree {n_slam // 1000} mil pts" if n_slam else ""
        self.info.setText(f"  lidar {n_lidar // 1000} mil pts · câmera {n_cam // 1000} mil pts{extra} · {self.fps} quadros/s")
