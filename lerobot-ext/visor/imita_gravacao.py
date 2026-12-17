#!/usr/bin/env python
"""O ROBÔ TE IMITA (13/11/2026): uma gravação do óculos (assistente_ar.py --modo gravar) já processada
(processa_gravacao_ar.py -> video_30fps.mp4 + robo.npz [+ head_depth_30fps.mp4, rotulos_er1.jsonl]) tocada lado a lado:
o vídeo do óculos e a profundidade | o G1 do URDF (o do Prometheus Studio, com os dedos da Dex3) fazendo a ação
convertida das suas mãos | a legenda do ER-1 e uma linha do tempo colorida pelos passos do café.

    bash abre_imita.sh ~/assistente_ar/gravacoes/<sessão>            # espaço = pausa, ← → = quadro a quadro
    bash abre_imita.sh ~/assistente_ar/gravacoes/<sessão> --salvar   # também grava imita.mp4 na pasta da sessão
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PyQt5 import QtCore, QtGui, QtWidgets

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent / "wla"))
from fk_g1 import FK, NOMES  # noqa: E402
from vista3d import poses_links, tr, visuais_urdf  # noqa: E402

MAO_URDF = {"left": ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"],
            "right": ["thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"]}
PASSOS = {1: "pegar a caneca", 2: "caneca embaixo do coador", 3: "caneca no X", 4: "pegar a caneca do coador",
          5: "abrir o pote", 6: "ligar a chaleira", 7: "pegar a chaleira", 8: "derramar a água",
          9: "chaleira na base", 10: "fechar o pote"}
CORES = {0: "#3a4150", 1: "#4c8dff", 2: "#22b8a6", 3: "#8a6cff", 4: "#3fa7d6", 5: "#e0a03a", 6: "#ef6b5b",
         7: "#d9534f", 8: "#f08c2e", 9: "#b56cd9", 10: "#c9a227"}
ESTILO = """
QWidget#imita { background:#0d1016; color:#e6e9ef; font-size:13px; }
QFrame.cartao { background:#151a23; border:1px solid #232a37; border-radius:12px; }
QLabel.titulo { color:#8b95a7; font-size:11px; font-weight:600; letter-spacing:1px; }
QLabel#legenda { color:#f2f4f8; font-size:19px; font-weight:500; }
QLabel#legenda_meta { color:#8b95a7; font-size:12px; }
QLabel.chip { border-radius:10px; padding:3px 10px; font-weight:600; color:#0d1016; }
QPushButton { background:#1e2532; color:#e6e9ef; border:1px solid #2c3546; border-radius:8px; padding:6px 14px; }
QPushButton:hover { background:#273042; }
QComboBox { background:#1e2532; color:#e6e9ef; border:1px solid #2c3546; border-radius:8px; padding:4px 8px; }
"""


def suaviza_passos(rot, janela=5):
    """O passo escolhido a cada segundo pelo ER-1 pula muito: vale o mais votado numa janela (~5 s)."""
    ps = [r["passo"] for r in rot]
    out = []
    for k in range(len(ps)):
        viz = ps[max(0, k - janela // 2):k + janela // 2 + 1]
        out.append(Counter(viz).most_common(1)[0][0])
    return out


class LinhaDoTempo(QtWidgets.QWidget):
    """Faixa colorida pelos passos (suavizados) + a posição atual; clique = ir para lá."""
    pula = QtCore.pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(30)
        self.n, self.i, self.trechos = 1, 0, []
        self.setCursor(QtCore.Qt.PointingHandCursor)

    def define(self, n, trechos):
        self.n, self.trechos = max(1, n), trechos
        self.update()

    def posicao(self, i):
        self.i = i
        self.update()

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        caminho = QtGui.QPainterPath()
        caminho.addRoundedRect(QtCore.QRectF(0, 6, w, h - 12), 6, 6)
        p.setClipPath(caminho)
        p.fillRect(0, 0, w, h, QtGui.QColor("#1b212c"))
        for a, b, passo in self.trechos:
            p.fillRect(QtCore.QRectF(a / self.n * w, 0, (b - a) / self.n * w + 1, h), QtGui.QColor(CORES.get(passo, "#3a4150")))
        p.setClipping(False)
        x = self.i / self.n * w
        p.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 2))
        p.drawLine(QtCore.QPointF(x, 0), QtCore.QPointF(x, h))

    def mousePressEvent(self, e):
        self.pula.emit(int(np.clip(e.x() / max(1, self.width()) * self.n, 0, self.n - 1)))

    mouseMoveEvent = mousePressEvent


def cartao(titulo, *widgets):
    f = QtWidgets.QFrame()
    f.setProperty("class", "cartao")
    lay = QtWidgets.QVBoxLayout(f)
    lay.setContentsMargins(10, 8, 10, 10)
    lay.setSpacing(6)
    t = QtWidgets.QLabel(titulo.upper())
    t.setProperty("class", "titulo")
    lay.addWidget(t)
    for w in widgets:
        lay.addWidget(w, 1)
    return f


class Imita(QtWidgets.QWidget):
    def __init__(self, pasta=None, salvar=False):
        super().__init__()
        self.setObjectName("imita")
        self.setStyleSheet(ESTILO)
        self.d, self.cap, self.prof, self.rot, self.passos_s, self.n = None, None, None, [], [], 1
        self.fk, self.i, self.rodando, self.vel = FK(), 0, True, 1.0
        self.prox, self.prox_prof, self.t_ini, self.i_ini = 0, 0, None, 0
        # vídeo e profundidade
        self.video = QtWidgets.QLabel("escolha uma gravação")
        self.video.setAlignment(QtCore.Qt.AlignCenter)
        self.video.setMinimumSize(420, 315)
        self.video_prof = QtWidgets.QLabel()
        self.video_prof.setAlignment(QtCore.Qt.AlignCenter)
        self.video_prof.setMinimumSize(210, 158)
        # robô
        self.gl = gl.GLViewWidget()
        self.gl.setBackgroundColor((21, 26, 35))
        self.gl.setMinimumSize(420, 315)
        self.gl.setCameraPosition(distance=1.6, elevation=20, azimuth=0)   # atrás do robô, por cima do ombro
        self.gl.opts["center"] = pg.Vector(0.15, 0, 0.12)
        grade = gl.GLGridItem(size=QtGui.QVector3D(3, 3, 1))
        grade.setSpacing(0.25, 0.25, 0.25)
        grade.setColor((60, 72, 96, 90))
        grade.translate(0, 0, -0.74)
        self.gl.addItem(grade)
        self.links = {}
        for link, (F, T_lv) in visuais_urdf().items():
            mao = "hand" in link
            it = gl.GLMeshItem(vertexes=F, smooth=False, shader="shaded", glOptions="opaque",
                               color=(0.95, 0.62, 0.30, 1.0) if mao else (0.80, 0.83, 0.90, 1.0))   # mãos em laranja
            self.gl.addItem(it)
            self.links[link] = (it, T_lv)
        # legenda do ER-1 POR CIMA DO ROBÔ (13/11): passo grande + frase, fundo semitransparente
        self.sobre = QtWidgets.QFrame(self.gl)
        self.sobre.setStyleSheet("QFrame{background:rgba(10,13,19,165);border-radius:14px}")
        sv = QtWidgets.QVBoxLayout(self.sobre)
        sv.setContentsMargins(16, 12, 16, 14)
        sv.setSpacing(6)
        self.chip = QtWidgets.QLabel()
        self.chip.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self.chip.setSizePolicy(QtWidgets.QSizePolicy.Maximum, QtWidgets.QSizePolicy.Fixed)   # selo do tamanho do texto
        self.chip.hide()
        self.legenda = QtWidgets.QLabel("—")
        self.legenda.setWordWrap(True)
        self.legenda.setStyleSheet("background:transparent;color:#ffffff;font-size:24px;font-weight:600")
        self.legenda_meta = QtWidgets.QLabel("o que o ER-1 viu neste momento")
        self.legenda_meta.setStyleSheet("background:transparent;color:#aab3c2;font-size:13px")
        sv.addWidget(self.chip)
        sv.addWidget(self.legenda)
        sv.addWidget(self.legenda_meta)
        self.gl.installEventFilter(self)
        # controles
        self.bt_play = QtWidgets.QPushButton("❚❚")
        self.bt_play.setFixedWidth(52)
        self.bt_play.clicked.connect(self.alterna)
        self.vel_box = QtWidgets.QComboBox()
        self.vel_box.addItems(["0,5×", "1×", "2×"])
        self.vel_box.setCurrentIndex(1)
        self.vel_box.currentIndexChanged.connect(lambda k: self._muda_vel([0.5, 1.0, 2.0][k]))
        self.tempo = QtWidgets.QLabel("0:00 / 0:00")
        self.tempo.setStyleSheet("color:#e6e9ef;font-size:14px;font-weight:600")
        self.maos = QtWidgets.QLabel()
        self.maos.setTextFormat(QtCore.Qt.RichText)
        self.nome = QtWidgets.QLabel()
        self.nome.setStyleSheet("color:#8b95a7")
        self.linha = LinhaDoTempo()
        self.linha.pula.connect(self.vai)
        barra = QtWidgets.QHBoxLayout()
        barra.addWidget(self.bt_play)
        barra.addWidget(self.vel_box)
        barra.addWidget(self.tempo)
        barra.addSpacing(16)
        barra.addWidget(self.maos)
        barra.addStretch(1)
        barra.addWidget(self.nome)
        # montagem
        esq = QtWidgets.QVBoxLayout()
        esq.addWidget(cartao("Óculos (sua visão)", self.video), 3)
        esq.addWidget(cartao("Profundidade (0,3–1,2 m, como a cabeça do robô)", self.video_prof), 2)
        topo = QtWidgets.QHBoxLayout()
        topo.addLayout(esq, 1)
        topo.addWidget(cartao("Robô G1 (sua ação convertida · mãos Dex3 em laranja)", self.gl), 1)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)
        lay.addLayout(topo, 1)
        lay.addWidget(self.linha)
        lay.addLayout(barra)
        self.saida, self.salvar = None, salvar
        self.relogio = QtCore.QTimer(self)
        self.relogio.timeout.connect(self.passo)
        self.relogio.start(15)
        if pasta is not None:
            self.carrega(pasta)

    # ── dados ──
    def carrega(self, pasta):
        pasta = Path(pasta)
        self.setWindowTitle(f"O robô te imita — {pasta.name}")
        with np.load(pasta / "robo.npz") as z:              # tudo na memória (reprocessar não quebra o player)
            self.d = {k: z[k] for k in z.files}
        self.cap = cv2.VideoCapture(str(pasta / "video_30fps.mp4"))
        pr = pasta / "head_depth_30fps.mp4"
        self.prof = cv2.VideoCapture(str(pr)) if pr.exists() else None
        self.video_prof.setText("" if self.prof else "sem profundidade ainda")
        ro = pasta / "rotulos_er1.jsonl"
        self.rot = [json.loads(l) for l in open(ro)] if ro.exists() else []
        self.passos_s = suaviza_passos(self.rot) if self.rot else []
        self.n = min(len(self.d["t"]), int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        trechos = []
        for k, r in enumerate(self.rot):                     # trechos contínuos do mesmo passo (suavizado)
            a = r["quadro"] - 15
            b = (self.rot[k + 1]["quadro"] - 15) if k + 1 < len(self.rot) else self.n
            p = self.passos_s[k]
            if trechos and trechos[-1][2] == p:
                trechos[-1][1] = b
            else:
                trechos.append([max(0, a), b, p])
        self.linha.define(self.n, trechos)
        self.nome.setText(pasta.name)
        self.legenda.setText("sem rótulos do ER-1 ainda" if not self.rot else "—")
        self.i, self.prox, self.prox_prof, self.t_ini = 0, 0, 0, None
        if self.salvar:
            self.saida = cv2.VideoWriter(str(pasta / "imita.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 480))
        self.mostra()

    def eventFilter(self, obj, ev):
        if obj is self.gl and ev.type() == QtCore.QEvent.Resize:
            self._posiciona_sobre()
        return False

    def _posiciona_sobre(self):
        w = self.gl.width()
        self.sobre.setFixedWidth(max(200, w - 24))
        self.sobre.adjustSize()
        self.sobre.move(12, 12)

    # ── controles ──
    def alterna(self):
        self.rodando = not self.rodando
        self.t_ini = None
        self.bt_play.setText("❚❚" if self.rodando else "▶")

    def _muda_vel(self, v):
        self.vel, self.t_ini = v, None

    def keyPressEvent(self, e):
        if e.key() == QtCore.Qt.Key_Space:
            self.alterna()
        elif e.key() == QtCore.Qt.Key_Right:
            self.vai(min(self.n - 1, self.i + 1))
        elif e.key() == QtCore.Qt.Key_Left:
            self.vai(max(0, self.i - 1))

    def vai(self, i):
        self.i, self.t_ini = int(i), None
        self.mostra()

    def passo(self):
        try:
            self._passo()
        except Exception as e:  # noqa: BLE001
            self.rodando = False
            self.bt_play.setText("▶")
            self.legenda_meta.setText(f"⚠️ {e} — escolha a gravação de novo")

    def _passo(self):
        if self.d is None or not self.isVisible():
            self.t_ini = None
            return
        if not self.rodando:
            self.t_ini = None
            return
        if self.saida is None:                               # tocando: segue o relógio (descarta quadros se atrasar)
            agora = time.perf_counter()
            if self.t_ini is None:
                self.t_ini, self.i_ini = agora, self.i
            alvo = self.i_ini + int((agora - self.t_ini) * 30 * self.vel)
            if alvo >= self.n:
                self.i, self.t_ini = 0, None
                return
            if alvo != self.i:
                self.i = alvo
                self.mostra()
            return
        self.mostra()
        self.grava()
        self.i += 1
        if self.i >= self.n:
            self.saida.release()
            print("🎬 imita.mp4 salvo", flush=True)
            QtWidgets.QApplication.quit()

    # ── desenho ──
    @staticmethod
    def _le(cap, i, prox):
        if i < prox or i > prox + 60:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            prox = i
        while prox < i:
            cap.grab()
            prox += 1
        ok, q = cap.read()
        return (q if ok else None), i + 1

    def _pixmap(self, rgb, alvo):
        h, w = rgb.shape[:2]
        qi = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
        alvo.setPixmap(QtGui.QPixmap.fromImage(qi).scaled(alvo.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def mostra(self):
        if self.d is None:
            return
        d, i = self.d, self.i
        q, self.prox = self._le(self.cap, i, self.prox)
        if q is not None:
            self.quadro = cv2.resize(q, (640, 480))
            self._pixmap(cv2.cvtColor(self.quadro, cv2.COLOR_BGR2RGB), self.video)
        if self.prof is not None:
            qp, self.prox_prof = self._le(self.prof, i, self.prox_prof)
            if qp is not None:
                self._pixmap(cv2.cvtColor(cv2.resize(qp, (320, 240)), cv2.COLOR_BGR2RGB), self.video_prof)
        if self.rot:
            k = min(range(len(self.rot)), key=lambda j: abs(self.rot[j]["quadro"] - i))
            r, p = self.rot[k], self.passos_s[k]
            self.legenda.setText(r["descricao"])
            self.legenda_meta.setText(f"ER-1 · {r['s']:.0f} s")
            if p:
                self.chip.setText(f"PASSO {p} · {PASSOS.get(p, '').upper()}")
                self.chip.setStyleSheet(f"background:{CORES.get(p, '#3a4150')};color:#0d1016;font-size:26px;"
                                        "font-weight:800;border-radius:10px;padding:6px 14px")
                self.chip.show()
            else:
                self.chip.hide()
            self._posiciona_sobre()
        juntas = {n: float(v) for n, v in zip(NOMES[15:29], d["q_bracos"][i])}
        if "cintura_yaw" in d:
            juntas["waist_yaw_joint"] = float(d["cintura_yaw"][i])
        for lado, k in (("left", "q_mao_esq"), ("right", "q_mao_dir")):
            juntas.update({f"{lado}_hand_{n}_joint": float(v) for n, v in zip(MAO_URDF[lado], d[k][i])})
        P = poses_links(self.fk, juntas)
        for link, (it, T_lv) in self.links.items():
            if link in P:
                it.setTransform(tr(P[link] @ T_lv))
        self.linha.posicao(i)
        s, tot = i / 30, self.n / 30
        self.tempo.setText(f"{int(s // 60)}:{int(s % 60):02d} / {int(tot // 60)}:{int(tot % 60):02d}")
        ok = bool(d["valido"][i])
        cor, txt = ("#3ccf7a", "mãos rastreadas") if ok else ("#f2a33a", "sem mãos (mantém a última pose)")
        self.maos.setText(f"<span style='color:{cor};font-size:16px'>●</span> <span style='color:#c8cfdb'>{txt}</span>")

    def grava(self):
        g = self.gl.grabFramebuffer().convertToFormat(QtGui.QImage.Format_RGB888)
        a = np.frombuffer(g.constBits().asstring(g.byteCount()), np.uint8).reshape(g.height(), g.bytesPerLine())
        a = a[:, :g.width() * 3].reshape(g.height(), g.width(), 3)
        a = cv2.resize(cv2.cvtColor(a, cv2.COLOR_RGB2BGR), (640, 480))
        esq = self.quadro if hasattr(self, "quadro") else np.zeros((480, 640, 3), np.uint8)
        self.saida.write(np.hstack([esq, a]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pasta")
    ap.add_argument("--salvar", action="store_true", help="grava imita.mp4 (vídeo | robô) e fecha no fim")
    a = ap.parse_args()
    import signal
    signal.signal(signal.SIGINT, signal.SIG_DFL)            # Ctrl+C fecha
    app = QtWidgets.QApplication(sys.argv)
    w = Imita(Path(a.pasta).expanduser(), a.salvar)
    w.resize(1500, 900)
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
