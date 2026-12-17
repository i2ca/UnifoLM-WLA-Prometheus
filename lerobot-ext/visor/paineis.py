"""Prometheus Studio — os PAINÉIS encaixáveis (09/11/2026)."""
import html
import json
import os
import re
from pathlib import Path
import time

import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtGui, QtWidgets

from fontes import CAMERAS, RAIZ
from tato_dex3 import NOMES_ALMOFADAS

FOTO_TATO = RAIZ / "pontes" / "cabine" / "static" / "dex3_tato.jpg"
ALMOFADAS = [(0.186, 0.339), (0.141, 0.134), (0.655, 0.592), (0.859, 0.720), (0.463, 0.765), (0.667, 0.893),
             (0.397, 0.470), (0.322, 0.536), (0.244, 0.608)]
FRASES = ["Pick up the white mug.",
          "Turn on the electric kettle by pressing its power switch with the right hand.",
          "Place the white mug under the coffee strainer.",
          "Pick up the apple.", "Pick up the apple and place it on the black X."]


def titulo(txt):
    l = QtWidgets.QLabel(txt.upper())
    l.setObjectName("titulo")
    return l


def para_pixmap(img, tam):
    h, w = img.shape[:2]
    qi = QtGui.QImage(np.ascontiguousarray(img).data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
    return QtGui.QPixmap.fromImage(qi).scaled(tam, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)


# ── câmeras ─────────────────────────────────────────────────────────────
class Camera(QtWidgets.QFrame):
    duplo = QtCore.pyqtSignal()

    def mouseDoubleClickEvent(self, _):
        self.duplo.emit()

    def __init__(self, nome):
        super().__init__()
        self.setToolTip("duplo clique: abrir grande numa janela")
        self.setObjectName("cartao")
        self.img = QtWidgets.QLabel("sem imagem")
        self.img.setAlignment(QtCore.Qt.AlignCenter)
        self.img.setMinimumSize(200, 150)
        self.img.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.img.setObjectName("tela")
        self.rot = QtWidgets.QLabel(nome)
        self.rot.setObjectName("sutil")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(self.img, 1)
        lay.addWidget(self.rot)


class CameraGrande(QtWidgets.QWidget):
    """Uma câmera numa janela própria (duplo clique no painel)."""

    def __init__(self, f, chave, nome):
        super().__init__(None, QtCore.Qt.Window)
        self.f, self.k, self.v = f, chave, None
        self.setWindowTitle(f"Prometheus · câmera {nome}")
        self.resize(960, 720)
        self.img = QtWidgets.QLabel("sem imagem")
        self.img.setAlignment(QtCore.Qt.AlignCenter)
        self.img.setObjectName("tela")
        self.img.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.img)
        t = QtCore.QTimer(self)
        t.timeout.connect(self.atualiza)
        t.start(60)

    def atualiza(self):
        img = self.f.imgs.get(self.k)
        v = (self.f.v.get("img_" + self.k), self.img.width(), self.img.height())
        if img is not None and time.time() - self.f.t_img.get(self.k, 0) < 2 and v != self.v:
            self.v = v
            self.img.setPixmap(para_pixmap(img, self.img.size()))


class PainelCameras(QtWidgets.QWidget):
    def __init__(self, f):
        super().__init__()
        self.f = f
        self.janelas = []
        self.cams = {k: Camera(nome) for k, nome in CAMERAS}
        for k, nome in CAMERAS:
            self.cams[k].duplo.connect(lambda k=k, nome=nome: self._abre(k, nome))
        g = QtWidgets.QGridLayout(self)
        g.setContentsMargins(6, 6, 6, 6)
        for i, (k, _) in enumerate(CAMERAS):
            g.addWidget(self.cams[k], i // 2, i % 2)

    def _abre(self, k, nome):
        j = CameraGrande(self.f, k, nome)
        j.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        j.destroyed.connect(lambda *_: self.janelas.remove(j) if j in self.janelas else None)
        self.janelas.append(j)
        j.show()

    def atualiza(self):
        vist = self.__dict__.setdefault("_vistos", {})
        for k, nome in CAMERAS:
            c, img = self.cams[k], self.f.imgs.get(k)
            idade = time.time() - self.f.t_img.get(k, 0)
            if img is not None and idade < 2:
                v = (self.f.v.get("img_" + k), c.img.width(), c.img.height())
                if vist.get(k) != v:   # só redesenha quadro novo (ou se o painel mudou de tamanho)
                    vist[k] = v
                    c.img.setPixmap(para_pixmap(img, c.img.size()))
                    c.rot.setText(f"{nome} · {img.shape[1]}x{img.shape[0]}")
            elif vist.get(k) != "parada":
                vist[k] = "parada"
                c.img.clear()
                c.img.setText("sem imagem")
                c.rot.setText(f"{nome} · parada")


# ── 12/11: as DUAS câmeras da cabeça + girar a cintura + foto panorâmica ──
class JanelaCabeca(QtWidgets.QWidget):
    """Janela própria: câmera de CIMA (D435i panorâmica, a do ER-1) e de BAIXO (a da mesa, a do WLA), botões para girar
    a cintura e a FOTO PANORÂMICA: o painel do init gira a cintura parando em cada ângulo e o app fotografa as duas
    câmeras em cada parada. Salva em ~/Prometheus_panoramas/<data>/ (fotos soltas + as montagens)."""
    CAMS = (("head_panoramica", "cima"), ("head_stereo_left", "baixo"))
    PASSO = 0.3                                   # rad por clique nos botões de girar
    VARRE = (0.9, 0.45, 0.0, -0.45, -0.9)         # rad: esquerda -> direita (yaw + = esquerda)
    fim = QtCore.pyqtSignal(str)

    def __init__(self, f, evento):
        super().__init__(None, QtCore.Qt.Window)
        self.f, self.evento, self.vist, self.ocupada = f, evento, {}, False
        self.setWindowTitle("Prometheus · cabeça (câmera de cima e de baixo)")
        self.resize(760, 900)
        lay = QtWidgets.QVBoxLayout(self)
        self.tela = {}
        for k, nome in self.CAMS:
            lay.addWidget(titulo(f"câmera de {nome}"))
            t = QtWidgets.QLabel("sem imagem")
            t.setAlignment(QtCore.Qt.AlignCenter)
            t.setObjectName("tela")
            t.setMinimumSize(320, 180)
            t.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
            lay.addWidget(t, 1)
            self.tela[k] = t
        linha = QtWidgets.QHBoxLayout()
        for txt, fn, dica in (("◀ Girar esquerda", lambda: self._passo(+1), "gira a cintura ~17° para a esquerda"),
                              ("Centro", lambda: self._gira([0.0]), "cintura reta"),
                              ("Girar direita ▶", lambda: self._passo(-1), "gira a cintura ~17° para a direita"),
                              ("📷 Foto panorâmica", self._panoramica,
                               "varre a cintura de ~50° à esquerda a ~50° à direita e fotografa as duas câmeras"),
                              ("Ver última", self._ultima, "abre a última foto panorâmica salva")):
            b = QtWidgets.QPushButton(txt)
            b.setToolTip(dica)
            b.clicked.connect(fn)
            linha.addWidget(b)
        lay.addLayout(linha)
        self.rot = QtWidgets.QLabel("")
        self.rot.setObjectName("sutil")
        self.rot.setWordWrap(True)
        lay.addWidget(self.rot)
        self.fim.connect(self._acabou)
        t = QtCore.QTimer(self)
        t.timeout.connect(self.atualiza)
        t.start(80)

    def atualiza(self):
        for k, _ in self.CAMS:
            img, t = self.f.imgs.get(k), self.tela[k]
            v = (self.f.v.get("img_" + k), t.width(), t.height())
            if img is not None and time.time() - self.f.t_img.get(k, 0) < 2 and self.vist.get(k) != v:
                self.vist[k] = v
                t.setPixmap(para_pixmap(img, t.size()))

    def _url(self):
        return self.f.url("robo", "painel")

    def _yaw(self):
        import json
        import urllib.request
        return json.loads(urllib.request.urlopen(self._url() + "/cintura.json", timeout=2).read())

    def _pede(self, yaws, pausa):
        import json
        import urllib.request
        req = urllib.request.Request(self._url() + "/cintura?yaws=" + ",".join(f"{y:.3f}" for y in yaws)
                                     + f"&pausa={pausa}", data=b"{}", method="POST")
        r = json.loads(urllib.request.urlopen(req, timeout=5).read())
        return r.get("ok", False), r.get("msg", "?")

    def _passo(self, sinal):
        try:
            y = self._yaw().get("yaw") or 0.0
        except Exception as e:  # noqa: BLE001
            return self.rot.setText(f"sem o painel do init: {e}")
        self._gira([float(np.clip(round((y + sinal * self.PASSO) / self.PASSO) * self.PASSO, -0.9, 0.9))])

    def _gira(self, yaws):
        try:
            ok, msg = self._pede(yaws, 0.0)
        except Exception as e:  # noqa: BLE001
            ok, msg = False, str(e)
        self.rot.setText(f"cintura: {msg}")
        self.evento(f"cintura: {msg}")

    def _panoramica(self):
        if self.ocupada:
            return
        if QtWidgets.QMessageBox.question(self, "Foto panorâmica", "O robô vai GIRAR A CINTURA ~50° para a esquerda e "
                                          "para a direita (uns 30 s) e voltar ao centro.\nOs braços giram junto: confira "
                                          "que não há nada nem ninguém ao alcance deles.") != QtWidgets.QMessageBox.Yes:
            return
        self.ocupada = True
        self.rot.setText("foto panorâmica: pedindo o giro…")
        import threading
        threading.Thread(target=self._varre, daemon=True).start()

    def _varre(self):
        import cv2
        try:
            ok, msg = self._pede(list(self.VARRE) + [0.0], 1.6)
            if not ok:
                return self.fim.emit(f"foto panorâmica: {msg}")
            fotos, t0 = {}, time.time()
            while time.time() - t0 < 90:
                e = self._yaw()
                ft = e.get("foto")
                if ft and ft["k"] < len(self.VARRE) and ft["k"] not in fotos:
                    time.sleep(0.6)                       # o tronco assenta e chega quadro novo
                    fotos[ft["k"]] = {k: self.f.imgs[k].copy() for k, _ in self.CAMS if self.f.imgs.get(k) is not None
                                      and time.time() - self.f.t_img.get(k, 0) < 1.0}
                if not e.get("rodando"):
                    if len(fotos) < len(self.VARRE):
                        return self.fim.emit(f"foto panorâmica interrompida ({len(fotos)}/{len(self.VARRE)} fotos): {e.get('estado')}")
                    break
                time.sleep(0.1)
            pasta = Path("~/Prometheus_panoramas").expanduser() / time.strftime("%Y-%m-%d_%H%M%S")
            pasta.mkdir(parents=True, exist_ok=True)
            for k, nome in self.CAMS:
                ims = []
                for i, y in enumerate(self.VARRE):
                    im = fotos.get(i, {}).get(k)
                    if im is None:
                        continue
                    im = np.ascontiguousarray(im[:, :, ::-1])            # o servidor publica RGB; o arquivo é BGR
                    cv2.imwrite(str(pasta / f"{nome}_{i + 1}_{np.degrees(y):+04.0f}graus.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    ims.append((y, im))
                if not ims:
                    continue
                cv2.imwrite(str(pasta / f"tira_{nome}.jpg"), np.hstack([im for _, im in ims]))
                if k == "head_stereo_left":
                    try:   # a de baixo olha para a mesa: a panorâmica dela é a mesa VISTA DE CIMA (projeção no tampo)
                        import panorama_mesa
                        cv2.imwrite(str(pasta / "panorama_baixo.jpg"), panorama_mesa.vista_de_cima(ims))
                    except Exception as e:  # noqa: BLE001
                        self.evento(f"panorâmica da câmera de baixo: {e}")
                if k == "head_panoramica" and len(ims) == len(self.VARRE):
                    # montagem: de cada foto, a faixa central que corresponde ao passo do giro (fx ~0,714 x largura)
                    w = ims[0][1].shape[1]
                    m = int(0.714 * w * np.tan(abs(self.VARRE[0] - self.VARRE[1]) / 2))
                    faixas = [im[:, (0 if i == 0 else w // 2 - m):(w if i == len(ims) - 1 else w // 2 + m)]
                              for i, (_, im) in enumerate(ims)]
                    cv2.imwrite(str(pasta / "panorama_cima.jpg"), np.hstack(faixas))
            self.fim.emit(f"foto panorâmica salva em {pasta}")
        except Exception as e:  # noqa: BLE001
            self.fim.emit(f"foto panorâmica: erro ({e})")

    def _acabou(self, msg):
        self.ocupada = False
        self.rot.setText(msg)
        self.evento(msg)
        if "salva em " in msg:                       # mostra a panorâmica numa janela (cima) + a tira da de baixo
            self._mostra(Path(msg.split("salva em ", 1)[1]))

    def _ultima(self):
        ps = sorted(Path("~/Prometheus_panoramas").expanduser().glob("*/panorama_cima.jpg"))
        if ps:
            self._mostra(ps[-1].parent)
        else:
            self.rot.setText("ainda não há foto panorâmica salva")

    def _mostra(self, pasta):
        j = QtWidgets.QWidget(None, QtCore.Qt.Window)
        j.setWindowTitle(f"Prometheus · foto panorâmica · {pasta.name}")
        lay = QtWidgets.QVBoxLayout(j)
        larg = min(1700, QtWidgets.QApplication.primaryScreen().availableGeometry().width() - 60)
        for arq, nome in (("panorama_cima.jpg", "câmera de cima (montagem)"), ("panorama_baixo.jpg", "câmera de baixo (mesa vista de cima; o robô fica embaixo)")):
            pm = QtGui.QPixmap(str(pasta / arq))
            if pm.isNull():
                continue
            lay.addWidget(titulo(nome))
            l = QtWidgets.QLabel()
            l.setPixmap(pm.scaledToWidth(larg, QtCore.Qt.SmoothTransformation))
            lay.addWidget(l)
        rod = QtWidgets.QLabel(f"arquivos em {pasta}")
        rod.setObjectName("sutil")
        rod.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        lay.addWidget(rod)
        j.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.janela_foto = j
        j.show()
        j.raise_()


# ── tato ────────────────────────────────────────────────────────────────
class Mao(QtWidgets.QWidget):
    def __init__(self, lado):
        super().__init__()
        self.lado, self.v = lado, None
        import cv2   # em cinza de verdade (o azul da foto não pode parecer pressão)
        g = cv2.imread(str(FOTO_TATO), cv2.IMREAD_GRAYSCALE)
        g = np.ascontiguousarray(g[:, ::-1] if lado == "left" else g)
        self._g = g   # o QImage não copia: segura o array
        self.foto = QtGui.QImage(g.data, g.shape[1], g.shape[0], g.shape[1], QtGui.QImage.Format_Grayscale8)
        self.setMinimumSize(150, 150)

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        W, H = self.width(), self.height()
        s = min(W / self.foto.width(), H / self.foto.height())
        w, h = self.foto.width() * s, self.foto.height() * s
        ox, oy = (W - w) / 2, (H - h) / 2
        p.setOpacity(0.55)
        p.drawImage(QtCore.QRectF(ox, oy, w, h), self.foto)
        p.setOpacity(1.0)
        for k, (fx, fy) in enumerate(ALMOFADAS):
            x, y = ox + (1 - fx if self.lado == "left" else fx) * w, oy + fy * h
            kpa = float(self.v[k]) if self.v is not None else 0.0
            t = min(1.0, kpa / 8)
            cor = QtGui.QColor.fromHsvF(0.62 * (1 - t), 0.85, 1.0, 0.92 if self.v is not None else 0.2)
            r = w * (0.045 + 0.05 * t)
            g = QtGui.QRadialGradient(x, y, r * 1.7)
            g.setColorAt(0, cor)
            c2 = QtGui.QColor(cor)
            c2.setAlphaF(0)
            g.setColorAt(1, c2)
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QBrush(g))
            p.drawEllipse(QtCore.QPointF(x, y), r * 1.7, r * 1.7)
            if kpa >= 0.3:
                p.setPen(QtGui.QColor("white"))
                p.drawText(QtCore.QRectF(x - 30, y - 9, 60, 18), QtCore.Qt.AlignCenter, f"{kpa:.1f}")
        p.end()


class PainelTato(QtWidgets.QWidget):
    def __init__(self, f):
        super().__init__()
        self.f = f
        self.maos = {"left": Mao("left"), "right": Mao("right")}
        self.txt = {l: QtWidgets.QLabel() for l in self.maos}
        self.uso = QtWidgets.QLabel()
        self.uso.setWordWrap(True)
        g = QtWidgets.QGridLayout(self)
        for i, (l, nome) in enumerate((("left", "mão esquerda"), ("right", "mão direita"))):
            g.addWidget(titulo(nome), 0, i)
            g.addWidget(self.maos[l], 1, i)
            g.addWidget(self.txt[l], 2, i)
            self.txt[l].setObjectName("sutil")
        g.addWidget(self.uso, 3, 0, 1, 2)
        g.setRowStretch(1, 1)

    def atualiza(self):
        tt = self.f.maos.tato()
        for l, m in self.maos.items():
            m.v = tt.get(l)
            m.update()
            if m.v is None:
                self.txt[l].setText("sem tato")
            else:
                k = int(np.argmax(m.v))
                self.txt[l].setText(f"total {sum(m.v):.1f} kPa · " + (f"mais forte: {NOMES_ALMOFADAS[k]}" if m.v[k] >= 0.3 else "solta"))
        S = (self.f.http.get("atencao") or {}).get("tato_sens")
        if not S or S.get("erro"):
            self.uso.setText("O modelo usa o tato? — esperando o servidor do WLA (v9) medir")
            return
        toque = max(S["pressao"].values()) > 0.15
        usa = max(S["mao_cm"].values()) >= 0.5 or max(S["dedos"].values()) >= 0.03
        cor = "#8b93a1" if not toque else "#3fb950" if usa else "#e3b341"
        self.uso.setText(f"<b style='color:{cor}'>O modelo usa o tato? {'sem contato agora' if not toque else 'SIM' if usa else 'quase nada'}</b>"
                         f" · tirar o tato muda a mão {S['mao_cm']['left']:.1f}/{S['mao_cm']['right']:.1f} cm e os dedos "
                         f"{S['dedos']['left']:.2f}/{S['dedos']['right']:.2f} (esq/dir)")


# ── estado do robô (painel do init) ─────────────────────────────────────
class PainelEstado(QtWidgets.QWidget):
    def __init__(self, f):
        super().__init__()
        self.f = f
        self.bat = QtWidgets.QProgressBar()
        self.bat.setFormat("bateria %p%")
        self.bat_txt = QtWidgets.QLabel()
        self.panico = QtWidgets.QLabel()
        self.imu = QtWidgets.QLabel()
        self.tab = QtWidgets.QTableWidget(0, 3)
        self.tab.setHorizontalHeaderLabels(["motor", "temp (°C)", "erro"])
        self.tab.verticalHeader().setVisible(False)
        self.tab.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.tab.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        lay = QtWidgets.QVBoxLayout(self)
        for w in (titulo("bateria"), self.bat, self.bat_txt, titulo("segurança"), self.panico, titulo("IMU da pelve"),
                  self.imu, titulo("motores mais quentes")):
            lay.addWidget(w)
        lay.addWidget(self.tab, 1)

    def atualiza(self):
        d = self.f.http.get("painel")
        if not d or not self.f.vivo("painel", 5):
            self.bat_txt.setText("painel do init sem resposta")
            return
        b = d.get("bateria") or {}
        if b:
            self.bat.setValue(int(b.get("soc", 0)))
            self.bat.setProperty("baixa", b.get("soc", 100) < 25)
            self.bat.style().polish(self.bat)
            self.bat_txt.setText(f"{b.get('tensao_v', 0):.1f} V · {b.get('corrente_a', 0):+.1f} A · saúde {b.get('soh')}% · "
                                 f"{b.get('ciclos')} ciclos · {max(b.get('temps') or [0])} °C")
        pn = d.get("panico") or {}
        self.panico.setText(f"<b style='color:{'#f85149' if pn.get('panico') else '#3fb950'}'>"
                            f"{'PÂNICO: ' + pn.get('motivo', '') if pn.get('panico') else 'sem pânico'}</b> · botão "
                            f"{'ok' if pn.get('botao_ok') else 'SOLTO'} · modo {d.get('modo', '?')}")
        imu = ((d.get("corpo") or {}).get("imu") or {})
        if imu:
            r = imu.get("rpy_graus", [0, 0, 0])
            self.imu.setText(f"roll {r[0]:+.1f}° · pitch {r[1]:+.1f}° · yaw {r[2]:+.1f}° · {imu.get('temp', 0):.0f} °C")
        js = sorted(((d.get("corpo") or {}).get("juntas") or []), key=lambda j: -max(j.get("temp") or [0]))[:10]
        self.tab.setRowCount(len(js))
        for i, j in enumerate(js):
            t = max(j.get("temp") or [0])
            for c, v in enumerate((j["nome"], f"{t:.0f}", str(j.get("erro", 0)))):
                it = QtWidgets.QTableWidgetItem(v)
                if c == 1:
                    it.setForeground(QtGui.QColor("#f85149" if t >= 70 else "#e3b341" if t >= 55 else "#e4e6eb"))
                self.tab.setItem(i, c, it)


# ── WLA ─────────────────────────────────────────────────────────────────
class PainelWLA(QtWidgets.QWidget):
    def __init__(self, f, evento):
        super().__init__()
        self.f, self.evento = f, evento
        self.tarefa = QtWidgets.QComboBox()
        self.tarefa.setEditable(True)
        self.tarefa.addItems(FRASES)
        b_env, b_parar, b_ini = (QtWidgets.QPushButton(t) for t in ("▶ enviar tarefa", "■ PARAR", "⟲ pose inicial"))
        b_env.setObjectName("primario")
        b_parar.setObjectName("perigo")
        b_env.clicked.connect(lambda: self._post("/tarefa", {"texto": self.tarefa.currentText()}, "tarefa enviada"))
        b_parar.clicked.connect(lambda: self._post("/parar", None, "PARAR enviado ao WLA"))
        b_ini.clicked.connect(lambda: self._post("/inicial", None, "pose inicial pedida"))
        self.estado = QtWidgets.QLabel()
        self.estado.setWordWrap(True)
        self.barras = {}
        caixa = QtWidgets.QFormLayout()
        for n in ("cabeça", "profundidade", "punho E", "punho D", "frase", "estado", "resto"):
            b = QtWidgets.QProgressBar()
            b.setRange(0, 1000)
            b.setTextVisible(True)
            self.barras[n] = b
            caixa.addRow(n, b)
        self.frase = QtWidgets.QLabel()
        self.frase.setWordWrap(True)
        self.frase.setObjectName("sutil")
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(titulo("tarefa"))
        lay.addWidget(self.tarefa)
        bl = QtWidgets.QHBoxLayout()
        for b in (b_env, b_ini, b_parar):
            bl.addWidget(b)
        lay.addLayout(bl)
        lay.addWidget(self.estado)
        lay.addWidget(titulo("onde o modelo olha (atenção)"))
        lay.addLayout(caixa)
        lay.addWidget(self.frase)
        lay.addStretch(1)

    def _post(self, rota, corpo, msg):
        self.f.post(self.f.url("pgx", "cabine") + rota, corpo, lambda ok, r: self.evento(f"{msg}" if ok else f"falhou ({rota}): {r}"))

    def atualiza(self):
        E = self.f.http.get("cabine") if self.f.vivo("cabine", 3) else None
        if not E:
            self.estado.setText("<span style='color:#8b93a1'>cabine do robô (executor) desligada</span>")
        else:
            p = E.get("plano") or {}
            idade = time.time() - p.get("t", 0) if p else 1e9
            self.estado.setText(f"tarefa: <b>{html.escape(E.get('tarefa') or '— (segurando)')}</b> · "
                                + (f"WLA {p.get('ms', '?')} ms por consulta" if idade < 3 else "WLA sem plano novo"))
        A = self.f.http.get("atencao") if self.f.vivo("atencao", 4) else None
        pt = (A or {}).get("partes") or {}
        for n, b in self.barras.items():
            v = pt.get(n)
            b.setValue(int((v or 0) * 1000))
            b.setFormat(f"{v * 100:.1f}%" if v is not None else "—")
        self.frase.setText(f"frase que o modelo recebeu: {html.escape(A.get('frase_modelo', ''))}" if A else "")


# ── ER-1 ────────────────────────────────────────────────────────────────
def pedido_de_ir(texto):
    """13/11: a frase é um pedido para o robô ANDAR até um lugar? ("vai até o centro da sala", "Prometheus, anda pra mesa
    do café", "volta para a porta")."""
    import re
    import unicodedata
    t = "".join(c for c in unicodedata.normalize("NFD", texto.lower()) if unicodedata.category(c) != "Mn")
    return bool(re.search(r"\b(vai|va|vá|ir|anda|ande|andar|caminha|caminhe|siga|segue|volta|volte|desloca)\b"
                          r"[\w\s,]{0,12}?\b(ate|pra|para|pro|ao|na|no)\b", t))


class PainelER1(QtWidgets.QWidget):
    _ultimo_audio = None          # compartilhado: o painel e a janela de conversa não tocam a mesma fala duas vezes
    VOZES = [("robô", "robo"), ("PC", "pagina"), ("os dois", "ambos")]

    def __init__(self, f, evento):
        super().__init__()
        self.f, self.evento, self.n = f, evento, -1
        self.chat = QtWidgets.QTextBrowser()
        self.chat.setOpenExternalLinks(False)
        self.entrada = QtWidgets.QLineEdit()
        self.entrada.setPlaceholderText("pergunte algo… ou escreva um objetivo (ex.: pegue a caneca e coloque no coador)")
        self.entrada.returnPressed.connect(lambda: self._envia("/conversa"))
        bts = QtWidgets.QHBoxLayout()
        for txt, rota, nome in (("Perguntar", "/conversa", "primario"), ("Planejar", "/objetivo", ""), ("Falar", "/falar", ""),
                                ("Nova conversa", "/reset", "")):
            b = QtWidgets.QPushButton(txt)
            if nome:
                b.setObjectName(nome)
            b.clicked.connect(lambda _, r=rota: self._envia(r))
            bts.addWidget(b)
        self.liberado = QtWidgets.QCheckBox("pode fazer ações (robô liberado)")
        self.liberado.setToolTip("Liga: o ER-1 pode mandar tarefas ao robô (sempre depois de CONFIRMAR). Trava sozinho em 10 min.")
        self.liberado.clicked.connect(lambda v: self.f.post(self.f.url("pgx", "cabine_er1") + "/libera", {"sim": bool(v)}))
        # 10/11: voz — responder pela voz, só quando chamar "Prometheus", e se a voz também pode executar
        cab = lambda rota: (lambda v: self.f.post(self.f.url("pgx", "cabine_er1") + rota, {"sim": bool(v)}))  # noqa: E731
        self.ch_ouvir = QtWidgets.QCheckBox("🎤 responder pela voz")
        self.ch_ouvir.setToolTip("O microfone do robô ouve e o ER-1 responde (padrão: ligado)")
        self.ch_ouvir.clicked.connect(cab("/ouvido"))
        self.ch_nome = QtWidgets.QCheckBox("só quando chamar \"Prometheus\"")
        self.ch_nome.setToolTip("Ligado: só responde ao que começa com 'Prometheus'. Desligado: responde a qualquer fala.")
        self.ch_nome.clicked.connect(cab("/exige_nome"))
        self.ch_vozexe = QtWidgets.QCheckBox("voz pode executar")
        self.ch_vozexe.setToolTip("A voz também pode mandar tarefas ao robô ('Prometheus, pega a caneca' + 'sim')")
        self.ch_vozexe.clicked.connect(cab("/libera_voz"))
        self.confirma = QtWidgets.QPushButton("✔ confirmar plano")
        self.confirma.clicked.connect(self._confirma)
        self.plano = QtWidgets.QLabel()
        self.plano.setWordWrap(True)
        # 09/11: onde a voz do ER-1 sai (robô / este PC / os dois)
        self.voz = QtWidgets.QComboBox()
        for rot, _ in self.VOZES:
            self.voz.addItem(rot)
        self.voz.setToolTip("Onde o ER-1 fala: no alto-falante do robô, neste PC, ou nos dois")
        self.voz.activated.connect(self._muda_voz)
        lay = QtWidgets.QVBoxLayout(self)
        lv = QtWidgets.QHBoxLayout()
        lv.addWidget(QtWidgets.QLabel("voz sai em"))
        lv.addWidget(self.voz)
        lv.addStretch(1)
        lay.addLayout(lv)
        lo = QtWidgets.QHBoxLayout()
        for w in (self.ch_ouvir, self.ch_nome, self.ch_vozexe):
            lo.addWidget(w)
        lo.addStretch(1)
        lay.addLayout(lo)
        lay.addWidget(self.chat, 1)
        lay.addWidget(self.entrada)
        lay.addLayout(bts)
        ll = QtWidgets.QHBoxLayout()
        ll.addWidget(self.liberado)
        ll.addStretch(1)
        ll.addWidget(self.confirma)
        lay.addLayout(ll)
        lay.addWidget(self.plano)

    nav = None                    # 13/11: o PainelNavegacao (o studio liga) — "vai até X" vira caminho no mapa
    _agente = False               # 15/11: a cabine está no modo agente (ela decide andar; o app só executa)
    _pid_visto = None

    def pedidos_agente(self, E=None):
        """16/11: o pedido de ANDAR do agente é lido SEMPRE (o studio chama a cada ciclo, com qualquer aba na frente);
        antes só com a aba da conversa visível, e o agente desistia ("o Studio não respondeu")."""
        if E is None:
            E = self.f.http.get("er1") if self.f.vivo("er1", 4) else None
        if not E or E.get("agente") is None or self.nav is None:
            return
        pi = E.get("pedido_ir")
        if pi and pi.get("id") != PainelER1._pid_visto:
            PainelER1._pid_visto = pi["id"]
            self.f.post(self.f.url("pgx", "cabine_er1") + "/ir_visto", {"id": pi["id"]}, lambda *_: None)
            self.nav.pedido_ia.emit(pi["id"], pi.get("lugar") or "")

    def _envia(self, rota):
        t = self.entrada.text().strip()
        if rota not in ("/reset",) and not t:
            return
        if rota == "/conversa" and self.nav is not None and pedido_de_ir(t) and not self._agente:
            self.evento(f"ER-1: \"{t}\" é um pedido de ir a um lugar → mapa 2D (com confirmação)")
            self.chat.append(f"<p style='color:#3cdcff'>🧭 você: {html.escape(t)} → planejando o caminho no mapa 2D…</p>")
            self.nav.pedido_voz.emit(t)
            self.entrada.clear()
            return
        self.f.post(self.f.url("pgx", "cabine_er1") + rota, {"texto": t} if t else None,
                    lambda ok, r: self.evento(f"ER-1 {rota}: {'ok' if ok else r}"))
        if rota == "/reset":
            self.chat.clear()
            self.n = -1
        self.entrada.clear()

    def _muda_voz(self, i):
        saida = self.VOZES[i][1]
        self.f.post(self.f.url("pgx", "cabine_er1") + "/saida_voz", {"saida": saida},
                    lambda ok, r: self.evento(f"voz do ER-1 sai em: {self.VOZES[i][0]}" if ok else f"falhou: {r}"))

    _fila_voz, _tocadas = None, set()

    def _toca(self, n):
        """A fala n do ER-1 neste PC (aplay; o PyQt5 daqui não tem QtMultimedia). 09/11: UMA fila, em ordem, cada
        número uma vez só (antes cada frase tinha a sua thread e as falas saíam umas por cima das outras)."""
        import queue
        import subprocess
        import tempfile
        import threading
        import urllib.request
        if n in PainelER1._tocadas:
            return
        PainelER1._tocadas.add(n)
        if PainelER1._fila_voz is None:
            PainelER1._fila_voz = queue.Queue()
            f = self.f

            def toca_fila():
                while True:
                    k = PainelER1._fila_voz.get()
                    try:
                        b = urllib.request.urlopen(f.url("pgx", "cabine_er1") + f"/voz.wav?n={k}", timeout=10).read()
                        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as t:
                            t.write(b)
                        subprocess.run(["aplay", "-q", t.name], timeout=120)
                        Path(t.name).unlink(missing_ok=True)
                    except Exception:  # noqa: BLE001
                        pass
            threading.Thread(target=toca_fila, daemon=True, name="voz_er1").start()
        PainelER1._fila_voz.put(n)

    def _confirma(self):
        if QtWidgets.QMessageBox.question(self, "Executar no robô?", "O ER-1 vai executar o plano no robô. Confirmar?") \
                == QtWidgets.QMessageBox.Yes:
            self.f.post(self.f.url("pgx", "cabine_er1") + "/confirma", None, lambda ok, r: self.evento(f"plano confirmado: {ok}"))

    def atualiza(self):
        E = self.f.http.get("er1") if self.f.vivo("er1", 4) else None
        if not E:
            self.plano.setText("<span style='color:#8b93a1'>cabine do ER-1 sem resposta</span>")
            return
        msgs = E.get("msgs") or []
        # 15/11: MODO AGENTE — quem decide ir é o ER-1; o pedido chega em "pedido_ir" e o mapa 2D executa
        ag = E.get("agente") is not None
        if ag != self._agente:
            self._agente = ag
            for b in self.findChildren(QtWidgets.QPushButton):
                if b.text() in ("Planejar", "✔ confirmar plano"):
                    b.setVisible(not ag)
            self.entrada.setPlaceholderText("fale com o Prometheus: pergunte ou peça (ex.: vai para a mesa do café e "
                                            "localiza a caneca)" if ag else "pergunte algo… ou escreva um objetivo")
        self.pedidos_agente(E)
        # 13/11: "Prometheus, vai até o centro da sala" pelo MICROFONE DO ROBÔ (a cabine registra "🎤 ...") vira caminho
        if self.nav is not None and not ag:
            vistas = getattr(self, "_msgs_vistas", None)
            if vistas is None or vistas > len(msgs):
                self._msgs_vistas = len(msgs)                 # ao abrir (ou cabine reiniciada): não age no passado
            else:
                for m in msgs[vistas:]:
                    txt = m.get("texto", "")
                    if m.get("quem", "").startswith("você") and txt.startswith("🎤") and pedido_de_ir(txt):
                        self.evento(f"voz do robô: \"{txt}\" → caminho no mapa 2D (com confirmação)")
                        self.nav.pedido_voz.emit(txt.lstrip("🎤 "))
                self._msgs_vistas = len(msgs)
        if len(msgs) != self.n:
            partes = []
            for m in msgs[-120:]:
                quem = m.get("quem", "")
                if quem.startswith("ER-1 · pens") or quem in ("ação", "cena"):   # 15/11: agente — linha discreta
                    cor = {"ação": "#e0b860", "cena": "#7fd3a8"}.get(quem, "#9aa3b5")
                    txt_ = html.escape(re.sub(r"^[^\w\s]+\s*", "", m.get("texto", "")))
                    rot = {"ação": "▸ ", "cena": "◉ "}.get(quem, "… ")
                    partes.append(f"<div style='color:{cor};font-size:9pt;margin:0 0 4px 6px'>"
                                  f"{'<i>' if rot == '… ' else ''}{rot}{txt_}{'</i>' if rot == '… ' else ''}</div>")
                    continue
                eu, er1 = quem.startswith("você"), quem.startswith("ER-1")
                fundo = "#1d3a6b" if eu else "#1a202b" if er1 else "#121620"
                alinha = "right" if eu else "left"
                extra = f" · {m['ms']} ms" if m.get("ms") else ""
                fontes = ("<br><span style='color:#6b7385;font-size:8pt'>fontes: " + html.escape(", ".join(m["fontes"]))
                          + "</span>") if m.get("fontes") else ""
                texto = html.escape(m.get("texto", "")).replace("\n", "<br>")
                partes.append(f"<table width='100%' cellspacing='0' cellpadding='0'><tr><td align='{alinha}'>"
                              f"<table cellpadding='8' style='background:{fundo};border-radius:8px'><tr><td>"
                              f"<span style='color:#8b93a1;font-size:8pt'>{html.escape(quem)} · {m.get('t', '')}{extra}</span>"
                              f"<br>{texto}{fontes}</td></tr></table></td></tr></table><div style='height:6px'></div>")
            self.chat.setHtml("".join(partes))
            self.chat.verticalScrollBar().setValue(self.chat.verticalScrollBar().maximum())
            self.n = len(msgs)
        if not self.liberado.hasFocus():
            self.liberado.setChecked(bool(E.get("liberado")))
        ov = E.get("ouvido") or {}
        for w, v in ((self.ch_ouvir, ov.get("ligado")), (self.ch_nome, ov.get("exige_nome", True)), (self.ch_vozexe, E.get("voz_executa"))):
            if not w.hasFocus():
                w.setChecked(bool(v))
        self.ch_ouvir.setEnabled(bool(ov))
        self.ch_nome.setEnabled(bool(ov))
        sv = E.get("saida_voz")
        idx = next((i for i, (_, v) in enumerate(self.VOZES) if v == sv), None)
        if idx is not None and not self.voz.view().isVisible() and self.voz.currentIndex() != idx:
            self.voz.setCurrentIndex(idx)
        # a fala vai para este PC quando a saída inclui o PC (a cabine guarda os últimos áudios)
        n = E.get("audio_n")
        if n is not None:
            if PainelER1._ultimo_audio is None:
                PainelER1._ultimo_audio = n                       # ao abrir: não toca o que já passou
            elif n > PainelER1._ultimo_audio:
                if sv in ("pagina", "ambos"):
                    for k in range(PainelER1._ultimo_audio + 1, n + 1):
                        self._toca(k)
                PainelER1._ultimo_audio = n
        pl = E.get("plano") or []
        self.confirma.setEnabled(bool(E.get("pendente")))
        self.plano.setText(("plano: " + " → ".join(f"<b>{html.escape(p)}</b>" if i == E.get("passo") else html.escape(p)
                                                      for i, p in enumerate(pl))) if pl else "sem plano")


# ── objetos (o ER-1 acha e marca na sala) ─────────────────────────────
class PainelObjetos(QtWidgets.QWidget):
    def __init__(self, f, evento):
        super().__init__()
        self.f, self.evento, self.v = f, evento, None
        self.nome = QtWidgets.QComboBox()
        self.nome.setEditable(True)
        self.nome.addItems(["white mug", "electric kettle", "apple", "coffee strainer", "table", "chair", "person"])
        b = QtWidgets.QPushButton("Localizar")
        b.setObjectName("primario")
        b.setToolTip("O ER-1 acha o objeto na câmera da cabeça e a profundidade marca a caixa 3D na sala")
        b.clicked.connect(self._localiza)
        self.estado = QtWidgets.QLabel()
        self.estado.setObjectName("sutil")
        self.estado.setWordWrap(True)
        self.tab = QtWidgets.QTableWidget(0, 5)
        self.tab.setHorizontalHeaderLabels(["objeto", "posição na sala (m)", "tamanho (cm)", "visto há", ""])
        self.tab.verticalHeader().setVisible(False)
        self.tab.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.tab.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(titulo("pedir ao ER-1"))
        l = QtWidgets.QHBoxLayout()
        l.addWidget(self.nome, 1)
        l.addWidget(b)
        lay.addLayout(l)
        lay.addWidget(self.estado)
        lay.addWidget(titulo("objetos marcados (somem do mapa quando saem do lugar)"))
        lay.addWidget(self.tab, 1)

    def _localiza(self):
        nome = self.nome.currentText().strip()
        if not nome:
            return
        self.estado.setText(f"perguntando ao ER-1 onde está '{nome}'…")
        import urllib.parse
        url = self.f.url("pgx", "objetos") + "/localiza?" + urllib.parse.urlencode({"nome": nome})

        def fim(ok, r):
            import json
            try:
                d = json.loads(r) if ok else {"erro": r}
            except Exception:  # noqa: BLE001
                d = {"erro": r}
            o = d.get("objeto")
            self.evento(f"{nome}: " + (f"marcado em {o['centro']} m" if o else f"não achei ({d.get('erro')})"))
        self.f.post(url, None, fim, metodo="GET")

    def _apaga(self, oid):
        self.f.post(self.f.url("pgx", "objetos") + f"/apaga?id={oid}", None,
                    lambda ok, r: self.evento(f"objeto #{oid} apagado" if ok else f"falhou: {r}"), metodo="GET")

    def atualiza(self):
        if not self.f.vivo("objetos", 5):
            self.estado.setText("serviço de objetos (objetos_sala.py :8606) sem resposta")
            return
        lista = (self.f.http.get("objetos") or {}).get("objetos") or []
        if self.estado.text().startswith("serviço"):
            self.estado.setText("")
        v = [(o["id"], round(o["visto"])) for o in lista]
        if v == self.v and int(time.time()) % 5:
            return
        self.v = v
        self.tab.setRowCount(len(lista))
        for i, o in enumerate(lista):
            c, t = o["centro"], o["tamanho"]
            for j, txt in enumerate((o.get("pt") or o["nome"], f"{c[0]:+.2f}, {c[1]:+.2f}, {c[2]:+.2f}",
                                     f"{t[0] * 100:.0f} × {t[1] * 100:.0f} × {t[2] * 100:.0f}",
                                     f"{time.time() - o['visto']:.0f} s")):
                self.tab.setItem(i, j, QtWidgets.QTableWidgetItem(txt))
            b = QtWidgets.QPushButton("apagar")
            b.clicked.connect(lambda _, oid=o["id"]: self._apaga(oid))
            self.tab.setCellWidget(i, 4, b)


# ── navegação: o mapa 2D (a partir da nuvem do SLAM da Unitree) ──────────
class PainelNavegacao(QtWidgets.QWidget):
    """09/11: mapa de ocupação 2D visto de cima, feito da nuvem do mapa da Unitree (o rt/global_map dela só sai no
    modo navegação): chão visto = livre (claro), 10 cm a 1,8 m acima do chão = obstáculo (escuro), resto = nunca
    visto. Robô (seta), caminho e clique para ler a coordenada (ainda NÃO manda o robô andar)."""
    CEL = 0.05
    MARGEM = 0.40        # m: raio do corpo (+ braços) — nenhuma célula do caminho mais perto que isto de um obstáculo
    FOLGA_BOA = 0.90     # m: a partir daqui, longe o bastante (custo normal)
    PESO_FOLGA = 8.0     # célula colada na margem custa 1 + 8 = 9x uma célula com folga boa
    pedido_voz = QtCore.pyqtSignal(str)      # 13/11: frase ouvida -> lugar -> caminho (na thread da interface)
    fim_rota = QtCore.pyqtSignal()           # 13/11: a rota acabou (chegou/cancelou) -> apaga o plano velho
    pedido_ia = QtCore.pyqtSignal(object, str)   # 15/11: o AGENTE do ER-1 decidiu ir a um lugar (id, nome)

    def __init__(self, f, evento):
        super().__init__()
        self.f, self.evento, self.v = f, evento, None
        self.pedido_voz.connect(self._voz_para_lugar)
        self.fim_rota.connect(self._limpa_plano)
        self.pedido_ia.connect(self._ia_vai)
        self._ia_pid = None
        self._pedido = None                   # 13/11: o último pedido de caminho (para REPLANEJAR da pose atual no "Ir")
        self.vista = pg.PlotWidget()
        self.vista.setBackground((12, 15, 22))
        self.vista.setAspectLocked(True)
        self.vista.showGrid(x=True, y=True, alpha=0.15)
        self.vista.setLabel("bottom", "x no mapa (m)")
        self.vista.setLabel("left", "y no mapa (m)")
        self.img = pg.ImageItem()
        self.vista.addItem(self.img)
        self.caminho = self.vista.plot(pen=pg.mkPen((80, 255, 150), width=2))
        self.robo = pg.ArrowItem(angle=0, headLen=22, tipAngle=35, brush=(62, 139, 255), pen=pg.mkPen("w", width=1))
        self.vista.addItem(self.robo)
        self.alvo = self.vista.plot(symbol="x", symbolSize=16, symbolPen=pg.mkPen((255, 90, 90), width=3), pen=None)
        self.vista.scene().sigMouseClicked.connect(self._clique)
        self.obj_itens, self.v_obj = [], -1       # os objetos marcados pelo ER-1 (quadro "unitree")
        # 12/11: LUGARES anotados à mão (ex.: "mesa do café") — ficam neste PC e são copiados para o serviço de
        # objetos da PGX (a IA lê de lá); botão direito no mapa, ou o botão "anotar onde o robô está"
        self.vista.plotItem.setMenuEnabled(False)
        self.vista.plotItem.vb.setMenuEnabled(False)
        self.arq_lug = os.path.expanduser("~/.config/LCAD/lugares_mapa.json")
        try:
            with open(self.arq_lug) as fh:
                self.lugares = json.load(fh)
        except Exception:  # noqa: BLE001
            self.lugares = []
        self._t_sinc = 0.0
        # 09/11: o que o lidar vê AGORA (localizado): pontos vermelhos que somem — pessoa passando não vira parede
        self.vivo = pg.ScatterPlotItem(size=4, pen=None, brush=pg.mkBrush(255, 80, 90, 200))
        self.vista.addItem(self.vivo)
        self.vista.setBackground((9, 11, 16))
        self.info = QtWidgets.QLabel()
        self.info.setObjectName("sutil")
        self.info.setWordWrap(True)
        b = QtWidgets.QPushButton("centralizar no robô")
        b.clicked.connect(self._centraliza)
        b_rastro = QtWidgets.QPushButton("🧹 limpar rastro")       # 13/11
        b_rastro.setToolTip("apaga o rastro verde do caminho já andado (2D e 3D)")
        b_rastro.clicked.connect(self._limpa_rastro)
        lay = QtWidgets.QVBoxLayout(self)
        l = QtWidgets.QHBoxLayout()
        l.addWidget(titulo("mapa 2D · branco = parede/móvel · vermelho = o que o lidar vê agora"))
        l.addStretch(1)
        l.addWidget(b_rastro)
        l.addWidget(b)
        lay.addLayout(l)
        # 09/11: mapa à esquerda; à direita os objetos (distância/direção a partir do robô) e o caminho planejado
        meio = QtWidgets.QHBoxLayout()
        meio.addWidget(self.vista, 1)
        lado = QtWidgets.QVBoxLayout()
        lado.addWidget(titulo("objetos no mapa"))
        self.lista_obj = QtWidgets.QListWidget()
        self.lista_obj.setMinimumWidth(260)
        self.lista_obj.setMaximumWidth(340)
        self.lista_obj.itemDoubleClicked.connect(self._planeja_obj)
        self.lista_obj.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.lista_obj.customContextMenuRequested.connect(self._menu_lista)
        lado.addWidget(self.lista_obj, 1)
        bt_lug = QtWidgets.QPushButton("📍 Anotar onde o robô está")
        bt_lug.setToolTip("salva a posição E a direção do robô com um nome (ex.: mesa do café); "
                          "para anotar outro ponto: botão direito no mapa")
        bt_lug.clicked.connect(self._anota_robo)
        lado.addWidget(bt_lug)
        # 13/11: IR POR VOZ — fala o lugar ("vai para a mesa do café"), o Whisper da PGX transcreve, o lugar anotado vira
        # o caminho e o "Ir até lá" pede a confirmação de sempre (a IA só propõe; quem confirma é a pessoa)
        self.bt_voz = QtWidgets.QPushButton("🎤 Ir por voz (fale o lugar)")
        self.bt_voz.setToolTip("grava 4 s do microfone deste PC: \"vai para a mesa do café\", \"centro da sala\"...")
        self.bt_voz.clicked.connect(self._ouve_lugar)
        lado.addWidget(self.bt_voz)
        lado.addWidget(titulo("caminho"))
        self.txt_cam = QtWidgets.QLabel("clique no mapa (ou duplo clique num objeto/lugar) para planejar o caminho · "
                                        "botão direito no mapa: anotar um lugar")
        self.txt_cam.setWordWrap(True)
        self.txt_cam.setObjectName("sutil")
        lado.addWidget(self.txt_cam)
        # 10/11: NAVEGAÇÃO da Unitree (anda sozinha até a pose, <= 10 m) — sempre com confirmação e PARAR à mão
        self.destino = None
        self.bt_ir = QtWidgets.QPushButton("▶ Ir até lá")
        self.bt_ir.setEnabled(False)
        self.bt_ir.clicked.connect(self._ir)
        self.bt_parar = QtWidgets.QPushButton("■ PARAR navegação")
        self.bt_parar.setObjectName("perigo")
        self.bt_parar.setMinimumHeight(42)
        self.bt_parar.clicked.connect(lambda: self.nav_cmd("pausar"))
        bt_ret = QtWidgets.QPushButton("Retomar")
        bt_ret.clicked.connect(lambda: self.nav_cmd("retomar"))
        lado.addWidget(self.bt_ir)
        # 15/11: o agente do ER-1 pede para andar ("vai para a mesa do café"): por padrão o app pergunta antes (a mesma
        # janela de sempre); ligado, anda direto — só com o robô LIBERADO na cabine e com o PARAR / pânico à mão
        self.ch_ia_auto = QtWidgets.QCheckBox("🤖 a IA anda sem perguntar")
        self.ch_ia_auto.setToolTip("Quando o ER-1 decide ir a um lugar, o robô anda sem a janela de confirmação.\n"
                                   "Só com o robô LIBERADO na cabine. PARAR aqui, Esc ou o botão de pânico param na hora.")
        lado.addWidget(self.ch_ia_auto)
        # 16/11: CURVA CONTÍNUA — segue o caminho mandando velocidade (vx, giro) a 10 Hz pelo canal de locomoção, sem
        # parar a cada nó; desligado = o modo antigo (um 1102 da Unitree por nó, anda reto e para)
        self.ch_continuo = QtWidgets.QCheckBox("↪ curva contínua (sem parar nos nós)")
        self.ch_continuo.setChecked(True)
        self.ch_continuo.setToolTip("Segue o caminho com comandos de velocidade (pure pursuit, até 0,25 m/s), faz as "
                                    "curvas sem parar e chega devagar na mesa. Desligado: navegação da Unitree nó a nó.")
        lado.addWidget(self.ch_continuo)
        # 16/11: AJUSTE FINO perto da mesa — pulsos curtos comandados pela pessoa + medida da borda da mesa pelo lidar
        # (a localização treme ±5 cm; a borda da mesa medida ao vivo é a referência do último centímetro)
        lado.addWidget(titulo("ajuste fino (perto da mesa)"))
        self.cb_passo = QtWidgets.QComboBox()
        self.cb_passo.addItems(["2 cm / 2°", "5 cm / 5°", "10 cm / 10°", "15 cm / 10°"])
        self.cb_passo.setCurrentIndex(1)
        lado.addWidget(self.cb_passo)
        grade_bt = QtWidgets.QGridLayout()
        for (lin, col, txt, dica, cmd) in ((0, 0, "⟲", "girar para a esquerda", (0, 0, 1)), (0, 1, "↑", "para a frente", (1, 0, 0)),
                                           (0, 2, "⟳", "girar para a direita", (0, 0, -1)), (1, 0, "←", "passo para a esquerda", (0, 1, 0)),
                                           (1, 1, "↓", "para trás", (-1, 0, 0)), (1, 2, "→", "passo para a direita", (0, -1, 0))):
            bt = QtWidgets.QPushButton(txt)
            bt.setToolTip(dica + " (anda até MEDIR o tamanho escolhido e para)")
            bt.clicked.connect(lambda _, c_=cmd: self._ajuste(*c_))
            grade_bt.addWidget(bt, lin, col)
        lado.addLayout(grade_bt)
        self.lbl_mesa = QtWidgets.QLabel("mesa: —")
        self.lbl_mesa.setObjectName("sutil")
        self.lbl_mesa.setWordWrap(True)
        lado.addWidget(self.lbl_mesa)
        lin_ref = QtWidgets.QHBoxLayout()
        bt_ref = QtWidgets.QPushButton("📌 Guardar referência")
        bt_ref.setToolTip("Com o robô EXATAMENTE na pose das gravações (dataset): guarda a distância e o ângulo da borda da mesa")
        bt_ref.clicked.connect(self._guarda_ref_mesa)
        bt_ali = QtWidgets.QPushButton("🎯 Alinhar")
        bt_ali.setToolTip("Movimentos medidos até a distância e o ângulo da borda ficarem a 1,5 cm / 1,5° da referência "
                          "(o lado você ajusta com ← →). PARAR interrompe.")
        bt_ali.clicked.connect(self._alinha_ref_mesa)
        lin_ref.addWidget(bt_ref)
        lin_ref.addWidget(bt_ali)
        lado.addLayout(lin_ref)
        self.arq_ref_mesa = os.path.expanduser("~/.config/LCAD/referencia_mesa.json")
        self._ajuste_ocupado = False
        self._t_mesa = QtCore.QTimer(self)
        self._t_mesa.timeout.connect(self._mostra_mesa)
        self._t_mesa.start(400)
        lado.addWidget(self.bt_parar)
        lado.addWidget(bt_ret)
        meio.addLayout(lado)
        lay.addLayout(meio, 1)
        self.plano = self.vista.plot(pen=pg.mkPen((60, 220, 255), width=3, style=QtCore.Qt.DashLine))
        self.nos_plot = self.vista.plot(pen=None, symbol="o", symbolSize=11, symbolBrush=(255, 200, 60),
                                        symbolPen=pg.mkPen("k", width=1))     # os nós da rota (12/11)
        self._seq = {"rodando": False, "parar": False}
        self.grade = None
        lay.addWidget(self.info)
        self._centrar = True

    def _pose(self):
        """A pelve no mapa (x, y, yaw) — a pose da Unitree é a do lidar; a cinemática leva para a pelve."""
        T = self.f.slam_T if self.f.fresco("slam", 3) else None
        if T is None:
            return None
        T_pl = self.f.T_pelve_lidar()
        if T_pl is not None:
            T = T @ np.linalg.inv(T_pl)
        return T[0, 3], T[1, 3], np.degrees(np.arctan2(T[1, 0], T[0, 0]))

    def nav_cmd(self, acao, pose=None):
        """Comando para a ponte do SLAM no robô (:5573): navegar / pausar / retomar."""
        import json as _j
        import threading
        import zmq
        if acao == "pausar":
            self._seq["parar"] = True      # PARAR cancela também a fila de nós

        def vai():
            s = zmq.Context.instance().socket(zmq.REQ)
            s.setsockopt(zmq.RCVTIMEO, 15000)
            s.setsockopt(zmq.LINGER, 0)
            s.connect(f"tcp://{self.f.cfg['robo']}:5573")
            try:
                s.send_string(_j.dumps({"acao": acao, "pose": pose}))
                r = _j.loads(s.recv())
                self.evento(f"navegação {acao}: {'ok' if r.get('ok') else 'FALHOU ' + str(r.get('erro') or r)}")
            except Exception as e:  # noqa: BLE001
                self.evento(f"navegação {acao}: sem resposta da ponte no robô ({e})")
            finally:
                s.close()
        threading.Thread(target=vai, daemon=True).start()

    def _limpa_plano(self):
        self.destino = None
        self.bt_ir.setEnabled(False)
        self.plano.setData([], [])
        self.nos_plot.setData([], [])

    def _ia_vai(self, pid, lugar):
        """15/11: pedido do agente do ER-1 -> caminho no mapa -> anda (com ou sem a janela) -> responde /chegou."""
        if self._seq["rodando"]:
            return self._ia_responde(pid, False, "já estou andando para outro lugar")
        if self.grade is None:                    # 16/11: a aba do mapa nunca foi aberta: monta a grade agora
            try:
                self.atualiza()
            except Exception as e:  # noqa: BLE001
                self.evento(f"navegação (agente): não consegui montar o mapa ({e})")
        alvo = None
        for i in range(self.lista_obj.count()):
            g = self.lista_obj.item(i).data(QtCore.Qt.UserRole)
            if g and g.get("lugar") and g["nome"].lower() == (lugar or "").lower():
                alvo = self.lista_obj.item(i)
        if alvo is None:                          # 16/11: lista ainda vazia: usa os lugares anotados direto
            g = next((x for x in self.lugares if x["nome"].lower() == (lugar or "").lower()), None)
            if g is not None:
                alvo = QtWidgets.QListWidgetItem(g["nome"])
                alvo.setData(QtCore.Qt.UserRole, {**g, "lugar": True})
        if alvo is None:
            return self._ia_responde(pid, False, f"não achei '{lugar}' nos lugares do mapa do app")
        self.evento(f"ER-1 (agente) quer ir até {lugar} → caminho no mapa 2D")
        g_ = alvo.data(QtCore.Qt.UserRole) or {}
        p_ = self._pose()
        if p_ is not None and "x" in g_ and np.hypot(p_[0] - g_["x"], p_[1] - g_["y"]) < 0.25:
            return self._ia_responde(pid, True, "já estou aqui")
        self._planeja_obj(alvo)
        if self.destino is None:                  # 16/11: o motivo de verdade (sem pose, fora do mapa, sem caminho...)
            motivo = re.sub(r"<[^>]+>", " ", self.txt_cam.text()).strip() or "não achei um caminho livre até lá no mapa"
            return self._ia_responde(pid, False, motivo)
        self._ia_pid = pid
        if not self._ir(auto=self.ch_ia_auto.isChecked()) and self._ia_pid == pid:
            self._ia_pid = None
            self._ia_responde(pid, False, "a pessoa não confirmou no app (ou estou sem localização)")

    def _ia_responde(self, pid, ok, msg):
        self.evento(f"navegação (agente): {'chegou' if ok else 'não foi'} — {msg}")
        self.f.post(self.f.url("pgx", "cabine_er1") + "/chegou", {"id": pid, "ok": bool(ok), "msg": msg}, lambda *_: None)

    def _fim_nav(self, msg):
        self._nav_msg = msg
        self.evento(msg)

    def _ir(self, auto=False):
        # 13/11: SEMPRE replaneja da pose ATUAL antes de andar — antes, apertar "Ir" de novo reusava os nós planejados
        # de onde o robô estava antes e ele voltava para um lugar sem nada a ver
        if self._pedido is not None:
            self._planeja(*self._pedido)
        d = self.destino
        bruto = getattr(self.f, "slam_bruto", None)
        if d is None or bruto is None or not self.f.fresco("slam", 3):
            self.evento("ir até lá: sem destino ou sem localização")
            return False
        aviso = (f"O ROBÔ VAI ANDAR sozinho até {d['nome']} ({d['dist']:.1f} m pelo caminho).\n\n"
                 + ("O destino passa de 10 m: ele vai até um ponto no meio do caminho (~9 m); depois mande de novo.\n\n" if d["parcial"] else "")
                 + (f"Ele está DE FRENTE para um móvel: antes de virar, vai ANDAR DE RÉ {d['recuo']:.2f} m devagar.\n\n"
                    if d.get("recuo") else "")
                 + "Antes de confirmar:\n• área livre, sem pessoas no caminho\n• alguém perto do PARAR (aqui no app, Esc, ou o botão de pânico)\n"
                 "• robô em pé e equilibrado\n\nConfirma?")
        if not auto and QtWidgets.QMessageBox.warning(
                self, "Navegação", aviso, QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
            return False
        if self._seq["rodando"]:
            self.evento("navegação: já há uma rota em andamento (PARAR para cancelar)")
            return False
        import threading
        self._seq.update(rodando=True, parar=False)
        self.evento(f"navegação: indo até {d['nome']} por {len(d['nos'])} nó(s)")
        if self.ch_continuo.isChecked():
            self.evento(f"navegação: curva contínua até {d['nome']} ({d['dist']:.1f} m)")
            threading.Thread(target=self._segue_caminho, args=(np.array(d["caminho"], float), float(d["yaw"]), d["nome"],
                                                               d.get("recuo", 0.0), bool(d.get("final")),
                                                               bool(d.get("yaw_anotado"))), daemon=True).start()
        else:
            threading.Thread(target=self._segue_nos, args=(list(d["nos"]), float(bruto[2]), d["nome"], d.get("recuo", 0.0)),
                             daemon=True).start()
        return True

    @staticmethod
    def _folga(obst, kmax, cel):
        """Distância (m) até o obstáculo mais perto, por dilatações (octogonal: vizinhança 4 e 8 alternadas), até kmax
        células; além disso fica kmax*cel. Sem scipy (o env do Studio não tem)."""
        dist = np.full(obst.shape, kmax * cel, float)
        dist[obst] = 0.0
        cur = obst.copy()
        for k in range(1, kmax + 1):
            nb = cur.copy()
            nb[1:, :] |= cur[:-1, :]
            nb[:-1, :] |= cur[1:, :]
            nb[:, 1:] |= cur[:, :-1]
            nb[:, :-1] |= cur[:, 1:]
            if k % 2 == 0:
                nb[1:, 1:] |= cur[:-1, :-1]
                nb[:-1, :-1] |= cur[1:, 1:]
                nb[1:, :-1] |= cur[:-1, 1:]
                nb[:-1, 1:] |= cur[1:, :-1]
            dist[nb & ~cur] = k * cel
            cur = nb
        return dist

    @staticmethod
    def _nos_livres(nos, p, inf, cel, tem_final):
        """As retas entre os nós (a Unitree anda em linha reta até cada um) ficam fora da margem? A reta FINAL até a
        pose da mesa é dispensada (ela entra na margem de propósito)."""
        pts = [(p[0], p[1])] + [(x, y) for x, y, _ in nos]
        W, H = inf.shape
        for k, (a_, b_) in enumerate(zip(pts[:-1], pts[1:])):
            if tem_final and k == len(pts) - 2:
                continue
            n_ = max(2, int(np.hypot(b_[0] - a_[0], b_[1] - a_[1]) / 0.025))
            for t in np.linspace(0, 1, n_):
                i, j = cel(a_[0] + (b_[0] - a_[0]) * t, a_[1] + (b_[1] - a_[1]) * t)
                if 0 <= i < W and 0 <= j < H and inf[i, j] and k > 0:
                    return False
        return True

    @staticmethod
    def _nos(c, yaw_fim, tol=0.06, max_trecho=3.0):
        """Caminho (N,2) -> nós [(x, y, yaw)]: cantos do caminho (Douglas-Peucker, 6 cm) e trechos de no máx. 3 m.
        O yaw de cada nó é o do trecho que chega nele; o do último é o do destino."""
        def dp(i, j):
            if j <= i + 1:
                return []
            a, b = c[i], c[j]
            v = b - a
            n = np.hypot(*v) or 1e-9
            d = np.abs(v[0] * (c[i + 1:j, 1] - a[1]) - v[1] * (c[i + 1:j, 0] - a[0])) / n
            m = int(np.argmax(d))
            return dp(i, i + 1 + m) + [i + 1 + m] + dp(i + 1 + m, j) if d[m] > tol else []
        if len(c) < 2:
            return [(float(c[-1][0]), float(c[-1][1]), float(yaw_fim))]
        idx = [0] + dp(0, len(c) - 1) + [len(c) - 1]
        pts = [c[idx[0]]]
        for i in idx[1:]:
            a, b = pts[-1], c[i]
            n = int(np.ceil(np.hypot(*(b - a)) / max_trecho))
            pts += [a + (b - a) * k / n for k in range(1, n + 1)]
        nos = []
        for a, b in zip(pts[:-1], pts[1:]):
            nos.append((float(b[0]), float(b[1]), float(np.arctan2(b[1] - a[1], b[0] - a[0]))))
        nos[-1] = (nos[-1][0], nos[-1][1], float(yaw_fim))
        return nos

    def _nav_req(self, acao, pose=None):
        """Pedido à ponte do SLAM e ESPERA a resposta: (ok, erro)."""
        import json as _j
        import zmq
        s = zmq.Context.instance().socket(zmq.REQ)
        s.setsockopt(zmq.RCVTIMEO, 15000)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(f"tcp://{self.f.cfg['robo']}:5573")
        try:
            s.send_string(_j.dumps({"acao": acao, "pose": pose}))
            r = _j.loads(s.recv())
            return bool(r.get("ok")), str(r.get("erro") or "")
        except Exception as e:  # noqa: BLE001
            return False, f"sem resposta da ponte no robô ({e})"
        finally:
            s.close()

    def _recua(self, dist, vel=0.12):
        """13/11: anda de RÉ em linha reta `dist` m (velocidade pelo canal de locomoção 6005 da ponte no robô, a mesma do
        teleop; o pânico recusa). Para no PARAR, sem pose, ou se não estiver andando (ponte sem --loco). True = recuou."""
        import json as _j
        import zmq
        s = zmq.Context.instance().socket(zmq.PUSH)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(f"tcp://{self.f.cfg['robo']}:6005")
        p0, t0, ok = self._pose(), time.time(), False
        try:
            if p0 is None:
                return False
            while time.time() - t0 < dist / vel + 4:
                if self._seq["parar"]:
                    break
                p = self._pose()
                if p is None:
                    break
                andou = float(np.hypot(p[0] - p0[0], p[1] - p0[1]))
                if andou >= dist:
                    ok = True
                    break
                if time.time() - t0 > 3.0 and andou < 0.04:
                    self.evento("navegação: o robô não andou de ré (a ponte no robô está com --loco?) — rota cancelada")
                    break
                s.send_string(_j.dumps({"vx": -vel, "vy": 0.0, "vyaw": 0.0}))
                time.sleep(0.1)
        finally:
            for _ in range(5):
                s.send_string(_j.dumps({"vx": 0.0, "vy": 0.0, "vyaw": 0.0}))
                time.sleep(0.05)
            s.close()
        return ok

    def _segue_nos(self, nos, z, nome, recuo=0.0):
        """Manda os nós um de cada vez (1102) e só manda o próximo quando o robô CHEGOU (perto do nó e parado)."""
        self._nav_msg, chegou = "", False
        try:
            if recuo > 0:
                self.evento(f"navegação: andando de ré {recuo:.2f} m para sair da frente do móvel")
                if not self._recua(recuo):
                    return self._fim_nav("navegação: ré interrompida — rota cancelada")
                time.sleep(0.8)
            for i, (x, y, yaw) in enumerate(nos):
                if self._seq["parar"]:
                    return self._fim_nav(f"navegação: rota cancelada no nó {i + 1}/{len(nos)}")
                ok, erro = self._nav_req("navegar", [x, y, z, 0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))])
                if not ok:
                    return self._fim_nav(f"navegação: a Unitree recusou o nó {i + 1}/{len(nos)} ({x:+.2f}, {y:+.2f}): {erro}")
                self.evento(f"navegação: nó {i + 1}/{len(nos)} ({x:+.2f}, {y:+.2f}) aceito")
                p0 = self._pose()
                dist0 = 3.0 if p0 is None else float(np.hypot(p0[0] - x, p0[1] - y))
                t0, parado, ult = time.time(), 0.0, (p0, time.time())
                while True:
                    time.sleep(0.2)
                    if self._seq["parar"]:
                        return self._fim_nav(f"navegação: rota cancelada indo ao nó {i + 1}/{len(nos)}")
                    p = self._pose()
                    if p is None:
                        self._nav_req("pausar")
                        return self._fim_nav("navegação: perdi a localização — navegação PAUSADA")
                    if ult[0] is not None:
                        v = np.hypot(p[0] - ult[0][0], p[1] - ult[0][1]) / max(1e-3, time.time() - ult[1])
                        parado = parado + 0.2 if v < 0.04 else 0.0
                    ult = (p, time.time())
                    if np.hypot(p[0] - x, p[1] - y) < 0.35 and parado >= 0.8:
                        break
                    if time.time() - t0 > dist0 / 0.15 + 25:
                        self._nav_req("pausar")
                        return self._fim_nav(f"navegação: não chegou ao nó {i + 1}/{len(nos)} a tempo — PAUSADA")
            self.evento(f"navegação: chegou em {nome}")
            chegou = True
        except Exception as e:  # noqa: BLE001
            self._fim_nav(f"navegação: erro na rota ({e})")
        finally:
            self._seq["rodando"] = False
            self.fim_rota.emit()
            if self._ia_pid is not None:          # 15/11: o agente do ER-1 espera a resposta
                pid, self._ia_pid = self._ia_pid, None
                self._ia_responde(pid, chegou, "cheguei" if chegou else (self._nav_msg or "a rota parou"))

    # ── 16/11: AJUSTE FINO ──────────────────────────────────────────────────────────────────────────────────────
    PULSO_V, PULSO_W = 0.10, 0.20       # m/s e rad/s dos pulsos (abaixo disso a locomoção só marca passo)

    def _mede_mesa(self, p=None):
        """Borda da mesa à frente, no referencial do robô: {dist (m, da pelve à borda, na linha do robô), ang (°;
        + = robô girado para a esquerda), alt, n, fonte}. 16/11: primeiro o LIDAR CRU (porta 5558, já na pelve e SEM o
        corte de perto do SLAM da Unitree — colado na mesa a borda sumia); senão, os pontos ao vivo do SLAM."""
        P = getattr(self.f, "lidar", None)
        if P is not None and len(P) > 50 and self.f.fresco("lidar", 1.5):
            xr, yl, z = P[:, 0], P[:, 1], P[:, 2]
            fonte = "lidar"
            sel = (xr > 0.10) & (xr < 1.2) & (np.abs(yl) < 0.6) & (z > -0.35) & (z < 0.35)   # tampo perto da pelve
            bins = np.arange(-0.35, 0.37, 0.02)
        else:
            vv = getattr(self.f, "slam_vivo", None)
            p = p or self._pose()
            if vv is None or p is None or time.time() - vv[0] > 1.5 or len(vv[1]) < 50:
                return None
            Q = vv[1]
            chao = float(np.percentile(Q[:, 2], 3))
            yr = np.radians(p[2])
            dx, dy = Q[:, 0] - p[0], Q[:, 1] - p[1]
            xr, yl, z = dx * np.cos(yr) + dy * np.sin(yr), -dx * np.sin(yr) + dy * np.cos(yr), Q[:, 2] - chao
            fonte = "slam"
            sel = (xr > 0.10) & (xr < 1.2) & (np.abs(yl) < 0.6) & (z > 0.5) & (z < 1.1)
            bins = np.arange(0.5, 1.12, 0.02)
        if sel.sum() < 30:
            return None
        hist, ed = np.histogram(z[sel], bins=bins)
        zt = float(ed[np.argmax(hist)] + 0.01)                      # o plano do tampo (a faixa com mais pontos)
        tam = sel & (np.abs(z - zt) < 0.025)
        Y, X = [], []
        for y0 in np.arange(-0.40, 0.40, 0.05):
            m = tam & (yl >= y0) & (yl < y0 + 0.05)
            if m.sum() >= 3:
                Y.append(y0 + 0.025)
                xs = np.sort(xr[m])                                 # a borda: o começo do tampo nesta faixa
                X.append(float(np.percentile(xs, 3)) if len(xs) >= 20 else float(xs[:3].mean()))
        if len(Y) < 4:
            return None
        Y, X = np.array(Y), np.array(X)
        for lim in (0.03, 0.015, 0.015):                            # reta robusta: tira mão/braço (pontos mais perto)
            bb, aa = np.polyfit(Y, X, 1)
            res = X - (aa + bb * Y)
            ok = np.abs(res - np.median(res)) < lim
            if ok.sum() < 4:
                break
            Y, X = Y[ok], X[ok]
        bb, aa = np.polyfit(Y, X, 1)
        return {"dist": float(aa), "ang": float(np.degrees(np.arctan(bb))), "alt": zt, "n": int(len(Y)), "fonte": fonte}

    def _mede_mesa_media(self, n=5):
        ms = []
        for _ in range(n * 3):
            m = self._mede_mesa()
            if m:
                ms.append(m)
            if len(ms) >= n:
                break
            time.sleep(0.12)
        if len(ms) < 3:
            return None
        out = {k: float(np.median([m[k] for m in ms])) for k in ("dist", "ang", "alt")}
        out["fonte"] = ms[-1].get("fonte", "?")
        return out

    def _ref_mesa(self):
        try:
            with open(self.arq_ref_mesa) as fh:
                return json.load(fh)
        except Exception:  # noqa: BLE001
            return None

    def _mostra_mesa(self):
        if not self.isVisible():
            return
        m = self._mede_mesa()
        ref = self._ref_mesa()
        if not m:
            self.lbl_mesa.setText("mesa: não vejo a borda à frente (perto da mesa e localizado)")
            return
        t = f"borda a <b>{m['dist'] * 100:.1f} cm</b>, ângulo <b>{m['ang']:+.1f}°</b> (tampo {m['alt']:.2f} m)"
        t += f" · {m.get('fonte', '')}"
        if ref and "dist" in ref:
            t += (f"<br>referência {ref['dist'] * 100:.1f} cm / {ref['ang']:+.1f}° → falta "
                  f"<b>{(m['dist'] - ref['dist']) * 100:+.1f} cm</b>, <b>{m['ang'] - ref['ang']:+.1f}°</b>")
        self.lbl_mesa.setText(t)

    def _guarda_ref_mesa(self):
        import threading

        def vai():
            m = self._mede_mesa_media(8)
            ps = [q for q in (self._pose() for _ in range(5)) if q is not None]
            if not m and not ps:
                return self.evento("ajuste fino: sem borda da mesa e sem localização — referência NÃO guardada")
            if not m:
                self.evento("ajuste fino: não vejo a borda da mesa — guardo só a POSE (o alinhamento usa a localização)")
            os.makedirs(os.path.dirname(self.arq_ref_mesa), exist_ok=True)
            p_ = self._pose()
            pose = None
            if ps:                                # 16/11: a pose também (mediana de 5 leituras): lado + reserva da borda
                pose = [float(np.median([q[0] for q in ps])), float(np.median([q[1] for q in ps])),
                        float(np.median([q[2] for q in ps]))]
            lugar = None
            if p_ is not None and self.lugares:      # 16/11: a referência é DESTE lugar (o anotado mais perto, até 1,5 m)
                g = min(self.lugares, key=lambda g_: np.hypot(g_["x"] - p_[0], g_["y"] - p_[1]))
                if np.hypot(g["x"] - p_[0], g["y"] - p_[1]) < 1.5:
                    lugar = g["nome"]
            ref = {**(m or {}), "pose": pose, "lugar": lugar, "quando": time.strftime("%d/%m/%Y %H:%M")}
            if os.path.exists(self.arq_ref_mesa):          # guarda a anterior (não perde uma referência boa)
                os.replace(self.arq_ref_mesa, self.arq_ref_mesa.replace(".json", time.strftime("_%Y%m%d-%H%M%S.json")))
            with open(self.arq_ref_mesa, "w") as fh:
                json.dump(ref, fh, indent=1)
            self.evento(f"ajuste fino: referência guardada{' para ' + lugar if lugar else ''} — "
                        + (f"borda a {m['dist'] * 100:.1f} cm, ângulo {m['ang']:+.1f}° ({m['fonte']}); " if m else "")
                        + (f"pose ({pose[0]:+.3f}, {pose[1]:+.3f}, {pose[2]:+.1f}°)" if pose else "")
                        + ". A navegação até lá alinha sozinha no fim.")
        threading.Thread(target=vai, daemon=True).start()

    def _pulso(self, vx, vy, w, dur):
        """Manda (vx, vy, vyaw) por dur s a 10 Hz e para. Respeita o PARAR."""
        import json as _j
        import zmq
        s = zmq.Context.instance().socket(zmq.PUSH)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(f"tcp://{self.f.cfg['robo']}:6005")
        try:
            t0 = time.time()
            while time.time() - t0 < dur and not self._seq["parar"]:
                s.send_string(_j.dumps({"vx": float(vx), "vy": float(vy), "vyaw": float(w)}))
                time.sleep(0.1)
        finally:
            for _ in range(5):
                s.send_string(_j.dumps({"vx": 0.0, "vy": 0.0, "vyaw": 0.0}))
                time.sleep(0.05)
            s.close()

    BORDA_MIN = 0.18      # m da pelve à borda da mesa: não avança mais perto que isto

    def _anda_medido(self, fr, la, gi, alvo, usar_borda=True):
        """16/11: anda até MEDIR o deslocamento pedido (pulso de tempo fixo não tirava o G1 do lugar: a marcha
        precisa de comando sustentado). Frente/trás pela borda da mesa no lidar (se vê) ou pela localização; lado
        pela localização; giro pelo ângulo. Para em ~85% (o robô ainda anda um pouco depois do zero). -> (andou, unidade)"""
        import json as _j
        import zmq
        ang = lambda a_: (a_ + np.pi) % (2 * np.pi) - np.pi  # noqa: E731
        ps = [q for q in (self._pose() for _ in range(3)) if q is not None]
        if not ps:
            self.evento("ajuste fino: sem localização")
            return None
        x0, y0, yaw0 = np.median([q[0] for q in ps]), np.median([q[1] for q in ps]), np.radians(ps[-1][2])
        borda0 = self._mede_mesa_media(3) if (fr and usar_borda) else None
        if fr > 0 and borda0 and borda0["dist"] - alvo < self.BORDA_MIN:
            alvo = max(0.0, borda0["dist"] - self.BORDA_MIN)
            self.evento(f"ajuste fino: limitei o avanço a {alvo * 100:.0f} cm (borda a {borda0['dist'] * 100:.0f} cm da pelve)")
            if alvo < 0.01:
                return 0.0, "cm"
        vx, vy, w = fr * 0.15, la * 0.20, gi * 0.30     # 16/11: lado 0,12 não tirava o G1 do lugar
        s = zmq.Context.instance().socket(zmq.PUSH)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(f"tcp://{self.f.cfg['robo']}:6005")
        manda = lambda a_, b_, c_: s.send_string(_j.dumps({"vx": float(a_), "vy": float(b_), "vyaw": float(c_)}))  # noqa: E731

        def andou():
            q = self._pose()
            if q is None:
                return None
            if gi:
                return abs(ang(np.radians(q[2]) - yaw0))
            if fr and borda0:
                m = self._mede_mesa()
                if m:
                    return abs(borda0["dist"] - m["dist"])
            dx, dy = q[0] - x0, q[1] - y0
            return abs(dx * np.cos(yaw0) + dy * np.sin(yaw0)) if fr else abs(-dx * np.sin(yaw0) + dy * np.cos(yaw0))
        meta = np.radians(alvo) if gi else alvo
        vel = abs(w) if gi else abs(vx or vy)
        t0, sem_pose = time.time(), 0.0
        try:
            while not self._seq["parar"]:
                d = andou()
                if d is None:
                    sem_pose += 0.1
                    if sem_pose > 1.0:
                        self.evento("ajuste fino: perdi a localização — parei")
                        break
                elif d >= 0.85 * meta:
                    break
                if fr > 0:                         # trava da borda em TODO avanço (mesmo medindo pela pose)
                    m = self._mede_mesa()
                    if m and m.get("n", 0) >= 5 and m["dist"] < self.BORDA_MIN:
                        self.evento("ajuste fino: borda da mesa perto demais — parei")
                        break
                if time.time() - t0 > max(3.0, 3.0 * meta / vel):
                    self.evento("ajuste fino: o robô não andou o pedido a tempo — parei")
                    break
                manda(vx, vy, w)
                time.sleep(0.1)
        finally:
            for _ in range(5):
                manda(0, 0, 0)
                time.sleep(0.05)
            s.close()
        time.sleep(0.8)
        d = andou()
        if d is None:
            return None
        return (float(np.degrees(d)), "°") if gi else (float(d * 100), "cm")

    def _ajuste(self, fr, la, gi):
        """Um movimento medido do tamanho escolhido (fr/la/gi = -1, 0, +1)."""
        import threading
        if self._seq["rodando"] or self._ajuste_ocupado:
            return self.evento("ajuste fino: espere — o robô está andando")
        i = self.cb_passo.currentIndex()
        passo, graus = (0.02, 0.05, 0.10, 0.15)[i], (2.0, 5.0, 10.0, 10.0)[i]

        def vai():
            self._ajuste_ocupado, self._seq["parar"] = True, False
            try:
                nome = "giro" if gi else ("frente" if fr > 0 else "trás" if fr < 0 else "lado")
                r = self._anda_medido(fr, la, gi, graus if gi else passo)
                m = self._mede_mesa_media(3)
                txt = f"ajuste fino ({nome}, pedido {graus:.0f}°)" if gi else f"ajuste fino ({nome}, pedido {passo * 100:.0f} cm)"
                txt += f": andou {r[0]:.1f} {r[1]}" if r else ": sem medida"
                if m:
                    txt += f" · borda a {m['dist'] * 100:.1f} cm, ângulo {m['ang']:+.1f}°"
                self.evento(txt)
            finally:
                self._ajuste_ocupado = False
        threading.Thread(target=vai, daemon=True).start()

    def _alinha_pose(self, ref, max_it=12, tol_cm=2.0, tol_graus=2.0):
        """16/11: alinha pela POSE (mediana de 5 leituras; giro, depois lado, depois frente)."""
        ang = lambda a_: (a_ + 180) % 360 - 180  # noqa: E731
        for _ in range(max_it):
            if self._seq["parar"]:
                return False, "interrompido (PARAR)"
            ps = [q for q in (self._pose() for _ in range(5)) if q is not None]
            if len(ps) < 3:
                return False, "sem localização"
            x, y, yaw = (float(np.median([q[i] for q in ps])) for i in range(3))
            gx, gy, gyaw = ref["pose"]
            yr = np.radians(yaw)
            dx, dy = gx - x, gy - y
            e_fr, e_la = dx * np.cos(yr) + dy * np.sin(yr), -dx * np.sin(yr) + dy * np.cos(yr)
            e_ya = ang(gyaw - yaw)
            tc = tol_cm / 100
            if abs(e_fr) < tc and abs(e_la) < tc and abs(e_ya) < tol_graus:
                return True, f"ALINHADO pela pose — frente {e_fr * 100:+.1f} cm, lado {e_la * 100:+.1f} cm, {e_ya:+.1f}°"
            if abs(e_ya) >= tol_graus:
                self._anda_medido(0, 0, int(np.sign(e_ya)), min(5.0, abs(e_ya)))
            elif abs(e_la) >= tc:
                self._anda_medido(0, int(np.sign(e_la)), 0, min(0.15, abs(e_la)))
            else:
                self._anda_medido(int(np.sign(e_fr)), 0, 0, min(0.15, abs(e_fr)), usar_borda=False)
            time.sleep(0.6)
        return False, f"{max_it} movimentos sem fechar pela pose"

    def _alinha_sync(self, ref, max_it=25):
        """Movimentos medidos até a borda da mesa bater com a referência (1,5 cm / 1,5°); sem borda (ou referência
        sem borda), pela pose guardada. -> (ok, texto)"""
        if "dist" not in ref:
            return self._alinha_pose(ref) if ref.get("pose") else (False, "referência sem borda e sem pose")
        # 16/11: primeiro a POSE (acerta o lado: deslocado de lado, o lidar pegava a quina como "borda"); depois a
        # borda só para o último centímetro, e só se a medida for plausível (perto da referência)
        if ref.get("pose"):
            ok_p, txt_p = self._alinha_pose(ref, tol_cm=3.0, tol_graus=3.0)
            self.evento("ajuste fino (pose): " + txt_p)
            if not ok_p and self._seq["parar"]:
                return False, txt_p
        for _ in range(max_it):
            if self._seq["parar"]:
                return False, "interrompido (PARAR)"
            m = self._mede_mesa_media(5)
            if not m or abs(m["dist"] - ref["dist"]) > 0.25 or abs(m["ang"] - ref["ang"]) > 15:
                if ref.get("pose"):                   # borda ausente ou implausível: fica com a pose
                    return True, "alinhado pela pose (a borda da mesa não deu uma medida confiável)"
                return False, "sem uma medida confiável da borda da mesa"
            e_d, e_a = m["dist"] - ref["dist"], m["ang"] - ref["ang"]
            if abs(e_d) < 0.015 and abs(e_a) < 1.5:
                return True, (f"ALINHADO — borda {m['dist'] * 100:.1f} cm ({e_d * 100:+.1f}), "
                              f"ângulo {m['ang']:+.1f}° ({e_a:+.1f}°)")
            if abs(e_a) >= 1.5:          # primeiro o ângulo (giros medidos de até 5°)
                g = float(np.clip(-e_a, -5, 5))
                self._anda_medido(0, 0, int(np.sign(g)), abs(g))
            else:                        # depois a distância (até 15 cm por vez: o ponto de espera fica longe)
                d = float(np.clip(e_d, -0.15, 0.15))
                self._anda_medido(int(np.sign(d)), 0, 0, max(0.02, abs(d)))
            time.sleep(0.6)
        return False, f"{max_it} movimentos sem fechar (confira a referência)"

    def _alinha_ref_mesa(self):
        """Botão 🎯: alinha com a referência (o lado é com os botões)."""
        import threading
        ref = self._ref_mesa()
        if not ref:
            return self.evento("ajuste fino: guarde a referência primeiro (robô na pose do dataset → 📌)")
        if self._seq["rodando"] or self._ajuste_ocupado:
            return self.evento("ajuste fino: espere — o robô está andando")

        def vai():
            self._ajuste_ocupado, self._seq["parar"] = True, False
            try:
                ok, txt = self._alinha_sync(ref)
                self.evento("ajuste fino: " + txt)
            finally:
                self._ajuste_ocupado = False
        threading.Thread(target=vai, daemon=True).start()

    # 16/11: SEGUIDOR CONTÍNUO (pure pursuit) — velocidade a 10 Hz no canal de locomoção (o mesmo do teleop e da ré)
    V_MAX, W_MAX, OLHA = 0.25, 0.45, 0.45          # m/s, rad/s, m à frente no caminho
    V_MIN_FINO = 0.10                              # m/s: abaixo disso a locomoção da Unitree só marca passo

    @staticmethod
    def _fino(erro, tol, ganho, minimo, maximo):
        """Comando de um eixo na chegada fina: 0 dentro da tolerância; fora, ganho*erro com piso e teto."""
        if abs(erro) < tol:
            return 0.0
        return float(np.sign(erro) * np.clip(abs(ganho * erro), minimo, maximo))

    def _obstaculo_na_frente(self, p, dist=0.45, meia_largura=0.30):
        """O lidar vê AGORA algo na frente do robô (fora do chão)? (p = x, y, yaw°)"""
        vv = getattr(self.f, "slam_vivo", None)
        if vv is None or time.time() - vv[0] > 1.5 or len(vv[1]) == 0:
            return False
        P = vv[1]
        P = P[P[:, 2] > float(np.percentile(P[:, 2], 3)) + 0.12]
        yr = np.radians(p[2])
        dx, dy = P[:, 0] - p[0], P[:, 1] - p[1]
        xr, yr_ = dx * np.cos(yr) + dy * np.sin(yr), -dx * np.sin(yr) + dy * np.cos(yr)
        return bool(np.any((xr > 0.12) & (xr < dist) & (np.abs(yr_) < meia_largura)))

    def _segue_caminho(self, c, yaw_fim, nome, recuo=0.0, tem_final=False, alinhar=False):
        """16/11: segue o caminho com velocidade a 10 Hz (sem parar nos nós). Lugar com direção anotada (a mesa):
        caminho até o PONTO DE ESPERA (0,6 m antes) -> GIRA parado até ficar reto para a mesa -> AVANÇA em linha reta
        devagar, corrigindo o lado com passo lateral (vy) e a direção travada — chega alinhado, sem o braço bater."""
        import json as _j
        import zmq
        s = zmq.Context.instance().socket(zmq.PUSH)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(f"tcp://{self.f.cfg['robo']}:6005")
        manda = lambda vx, w, vy=0.0: s.send_string(_j.dumps({"vx": float(vx), "vy": float(vy), "vyaw": float(w)}))  # noqa: E731
        ang = lambda a_: (a_ + np.pi) % (2 * np.pi) - np.pi  # noqa: E731
        self._nav_msg, chegou = "", False
        try:
            if recuo > 0:
                self.evento(f"navegação: andando de ré {recuo:.2f} m para sair da frente do móvel")
                if not self._recua(recuo):
                    return self._fim_nav("navegação: ré interrompida — rota cancelada")
                time.sleep(0.5)
            goal = c[-1].copy()
            cam = c[:-1] if (tem_final and len(c) > 2) else c         # com chegada reta: o caminho vai até a espera
            seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cam, axis=0), axis=1))]
            L = float(seg[-1])
            k_perto, t0, parado_obst, t_pose = 0, time.time(), 0.0, time.time()
            self._giro_hist, fase, filt, t_fase, ok_desde = [], "caminho", None, time.time(), None
            while True:
                if self._seq["parar"]:
                    return self._fim_nav("navegação: cancelada (PARAR)")
                if time.time() - t0 > L / 0.08 + 90:
                    return self._fim_nav("navegação: demorou demais — parei")
                p = self._pose()
                if p is None:
                    manda(0, 0)
                    if time.time() - t_pose > 1.0:
                        return self._fim_nav("navegação: perdi a localização — parei")
                    time.sleep(0.1)
                    continue
                t_pose = time.time()
                xy, yr = np.array(p[:2]), np.radians(p[2])
                # filtro (suaviza o tremor ±5 cm da localização) nas fases finas
                if filt is None:
                    filt = [xy.copy(), yr]
                else:
                    filt[0] = 0.7 * filt[0] + 0.3 * xy
                    filt[1] = filt[1] + 0.3 * ang(yr - filt[1])
                if fase == "caminho":
                    j1 = min(len(cam), k_perto + 40)
                    k_perto = k_perto + int(np.argmin(np.linalg.norm(cam[k_perto:j1] - xy, axis=1)))
                    s_atual = seg[k_perto]
                    resta = float(np.linalg.norm(cam[-1] - xy))
                    if resta < (0.12 if tem_final else 0.15) or (s_atual >= L - 0.05 and resta < 0.25):
                        manda(0, 0)
                        if not tem_final and not alinhar:
                            chegou = True
                            break
                        fase, t_fase = "alinha", time.time()
                        self.evento(f"navegação: no ponto de espera — alinhando com {nome}")
                        time.sleep(0.3)
                        continue
                    alvo = cam[int(np.searchsorted(seg, s_atual + self.OLHA))] if s_atual + self.OLHA < L else cam[-1]
                    d = alvo - xy
                    alfa = ang(float(np.arctan2(d[1], d[0]) - yr))
                    if self._obstaculo_na_frente(p):
                        manda(0, 0)
                        parado_obst += 0.1
                        if parado_obst > 6.0:
                            return self._fim_nav("navegação: obstáculo na frente há 6 s — parei")
                        time.sleep(0.1)
                        continue
                    parado_obst = 0.0
                    w = float(np.clip(1.6 * alfa, -self.W_MAX, self.W_MAX))
                    if abs(w) > 0.2 and resta > 0.6:      # guarda do sentido do giro (só no meio do caminho)
                        hist = [h for h in self._giro_hist if time.time() - h[0] < 2.0 and np.sign(h[1]) == np.sign(w)]
                        hist.append((time.time(), w, abs(alfa)))
                        self._giro_hist = hist
                        if time.time() - hist[0][0] > 1.8 and hist[-1][2] - hist[0][2] > np.radians(25):
                            manda(0, 0)
                            return self._fim_nav("navegação: o erro de direção CRESCEU girando — sentido do giro invertido? parei")
                    else:
                        self._giro_hist = []
                    vx = 0.0 if abs(alfa) > 1.0 else self.V_MAX * max(0.0, np.cos(alfa)) ** 2
                    vx *= float(np.clip((L - s_atual) / 0.6, 0.35, 1.0))
                    manda(vx, w)
                elif fase == "alinha":                    # gira PARADO até ficar reto para a mesa
                    e = ang(yaw_fim - filt[1])
                    if abs(e) < np.radians(4):
                        manda(0, 0)
                        if tem_final:
                            # 16/11: o avanço lento (0,08–0,10 m/s) não tirava o G1 do lugar (parava a 7–9 cm). Agora é o
                            # ANDAR MEDIDO do ajuste fino (0,15 m/s sustentado até medir), que funcionou no robô: primeiro
                            # o lado, depois a frente; o resto fecha o alinhamento com a referência (logo abaixo)
                            time.sleep(0.5)
                            ps_ = [q for q in (self._pose() for _ in range(5)) if q is not None]
                            if ps_:
                                cx, cy = np.median([q[0] for q in ps_]), np.median([q[1] for q in ps_])
                                yfm = np.radians(np.median([q[2] for q in ps_]))
                                d = goal - np.array([cx, cy])
                                e_fr = float(d[0] * np.cos(yfm) + d[1] * np.sin(yfm))
                                e_la = float(-d[0] * np.sin(yfm) + d[1] * np.cos(yfm))
                                self.evento(f"navegação: alinhado — falta {e_fr * 100:.0f} cm à frente, {e_la * 100:+.0f} cm de lado")
                                # 16/11: o giro parado desloca o G1; antes de avançar, corrige LADO e DIREÇÃO no ponto
                                # de espera pela pose (andar medido) — chegar deslocado levava ao canto da mesa
                                yd = float(yaw_fim)
                                px, py = goal[0] - 0.6 * np.cos(yd), goal[1] - 0.6 * np.sin(yd)
                                espera = {"pose": [float(px), float(py), float(np.degrees(yd))]}
                                ok_e, txt_e = self._alinha_pose(espera, tol_cm=3.0, tol_graus=3.0)
                                self.evento("navegação (ponto de espera): " + txt_e)
                                if self._seq["parar"]:
                                    return self._fim_nav("navegação: cancelada (PARAR)")
                                ps_ = [q for q in (self._pose() for _ in range(5)) if q is not None]
                                if ps_:
                                    cx, cy = np.median([q[0] for q in ps_]), np.median([q[1] for q in ps_])
                                    yfm = np.radians(np.median([q[2] for q in ps_]))
                                    d = goal - np.array([cx, cy])
                                    e_fr = float(d[0] * np.cos(yfm) + d[1] * np.sin(yfm))
                                    if e_fr > 0.03 and not self._seq["parar"]:
                                        self.evento(f"navegação: avançando reto {e_fr * 100:.0f} cm (medido pela pose)")
                                        self._anda_medido(1, 0, 0, min(0.80, e_fr), usar_borda=False)
                        if self._seq["parar"]:
                            return self._fim_nav("navegação: cancelada (PARAR)")
                        chegou = True
                        break
                    if time.time() - t_fase > 25:
                        return self._fim_nav("navegação: não consegui alinhar com a mesa — parei")
                    manda(0, self._fino(e, np.radians(4), 1.2, 0.18, 0.30))
                else:                                     # "aproxima": reta, direção travada, lado com passo lateral
                    d = goal - filt[0]
                    yf = filt[1]
                    e_fr = float(d[0] * np.cos(yf) + d[1] * np.sin(yf))      # para a frente do robô
                    e_la = float(-d[0] * np.sin(yf) + d[1] * np.cos(yf))     # para a esquerda do robô
                    e_ya = ang(yaw_fim - yf)
                    if abs(e_fr) < 0.03 and abs(e_la) < 0.03 and abs(e_ya) < np.radians(4):
                        ok_desde = ok_desde or time.time()
                        manda(0, 0)
                        if time.time() - ok_desde > 0.5:
                            chegou = True
                            break
                        time.sleep(0.1)
                        continue
                    ok_desde = None
                    if time.time() - t_fase > 40:
                        manda(0, 0)
                        if abs(e_fr) < 0.06 and abs(e_la) < 0.08:
                            self.evento(f"navegação: chegada fina parcial (frente {e_fr*100:.0f} cm, lado {e_la*100:.0f} cm)")
                            chegou = True
                            break
                        return self._fim_nav(f"navegação: não fechei a chegada (frente {e_fr*100:.0f} cm, lado {e_la*100:.0f} cm)")
                    # 16/11: a locomoção da Unitree ignora velocidade muito pequena (marca passo no lugar): com erro,
                    # manda pelo menos V_MIN_FINO; sem erro naquele eixo, zero
                    vx = self._fino(e_fr, 0.03, 0.8, self.V_MIN_FINO, 0.12)
                    vy = self._fino(e_la, 0.03, 1.0, 0.08, 0.10)
                    w = self._fino(e_ya, np.radians(4), 1.5, 0.15, 0.25)
                    manda(vx, w, vy)
                time.sleep(0.1)
            self.evento(f"navegação: chegou em {nome}")
            # 16/11: ALINHAMENTO AUTOMÁTICO — havendo referência guardada para este lugar (📌), faz o mesmo ajuste fino
            # do painel (movimentos medidos pela borda da mesa no lidar) antes de avisar que chegou
            ref = self._ref_mesa()
            if chegou and ref and (ref.get("lugar") or nome).lower() == nome.lower():
                manda(0, 0)
                self.evento(f"navegação: alinhando com a referência de {nome}")
                ok_, txt_ = self._alinha_sync(ref)
                self.evento("navegação: " + txt_)
                if not ok_:
                    self._nav_msg = f"cheguei perto, mas o alinhamento fino falhou: {txt_}"
                    chegou = False
        except Exception as e:  # noqa: BLE001
            self._fim_nav(f"navegação: erro na rota ({e})")
        finally:
            for _ in range(5):
                try:
                    manda(0, 0)
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(0.05)
            s.close()
            self._seq["rodando"] = False
            self.fim_rota.emit()
            if self._ia_pid is not None:
                pid, self._ia_pid = self._ia_pid, None
                self._ia_responde(pid, chegou, "cheguei" if chegou else (self._nav_msg or "a rota parou"))

    def _limpa_vivo(self, P, o):
        """09/11: LIMPEZA AO VIVO do 2D: os raios do lidar (localizado) que atravessam uma célula de "obstáculo" do
        mapa salvo mostram que ali está vazio (rastro de gente na hora de mapear): com >= 5 raios livres e 3x mais
        livres que batidas, ela some do 2D e do planejador. O mapa da Unitree não muda."""
        obst, i0, j0 = self.grade
        W, H = obst.shape
        P = P[::3]
        d = P[:, :2] - o[:2]
        L = np.linalg.norm(d, axis=1)
        ok = (L > 0.4) & (L < 8.0)
        d, L, Pk = d[ok], L[ok], P[ok]
        if not len(L):
            return
        t = np.arange(0.0, 8.0, self.CEL)
        frac = t[None, :] / L[:, None]
        val = frac < (1 - 1.5 * self.CEL / L[:, None])          # para antes da batida
        X = o[0] + d[:, 0:1] * frac
        Y = o[1] + d[:, 1:2] * frac
        ii = np.floor(X[val] / self.CEL).astype(int) - i0
        jj = np.floor(Y[val] / self.CEL).astype(int) - j0
        k = (ii >= 0) & (ii < W) & (jj >= 0) & (jj < H)
        np.add.at(self.livre_n, (ii[k], jj[k]), 1)
        hb = Pk[:, 2] > float(np.percentile(Pk[:, 2], 3)) + 0.10
        bi = np.floor(Pk[hb, 0] / self.CEL).astype(int) - i0
        bj = np.floor(Pk[hb, 1] / self.CEL).astype(int) - j0
        k = (bi >= 0) & (bi < W) & (bj >= 0) & (bj < H)
        np.add.at(self.bate_n, (bi[k], bj[k]), 1)
        limpo = self.base_obst & (self.livre_n >= 5) & (self.livre_n > 3 * self.bate_n)
        obst_novo = self.base_obst & ~limpo
        img = np.full((W, H, 3), (9, 11, 16), np.uint8)
        img[self.base_livre | limpo] = (38, 48, 66)
        mg = obst_novo.copy()
        mg[1:] |= obst_novo[:-1]
        mg[:-1] |= obst_novo[1:]
        mg[:, 1:] |= obst_novo[:, :-1]
        mg[:, :-1] |= obst_novo[:, 1:]
        img[mg & ~obst_novo] = (70, 110, 160)
        img[obst_novo] = (226, 234, 245)
        self.img.setImage(img, levels=(0, 255))
        self.grade = (obst_novo, i0, j0)
        self.n_limpo = int(limpo.sum())

    def _limpa_rastro(self):
        self.f.slam_rastro = []
        self.caminho.setData([], [])
        self.evento("rastro do caminho apagado")

    def _ouve_lugar(self):
        import subprocess
        import tempfile
        import threading
        import urllib.request
        if not self.lugares:
            self.evento("ir por voz: nenhum lugar anotado no mapa ainda")
            return
        self.bt_voz.setEnabled(False)
        self.bt_voz.setText("🎤 ouvindo… (4 s)")

        def vai():
            texto = ""
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav") as fh:
                    subprocess.run(["arecord", "-q", "-d", "4", "-f", "S16_LE", "-r", "16000", "-c", "1", fh.name],
                                   check=True, timeout=10)
                    wav = open(fh.name, "rb").read()
                r = urllib.request.urlopen(urllib.request.Request(f"http://{self.f.cfg['pgx']}:8097/transcreve", data=wav),
                                           timeout=30).read()
                texto = json.loads(r).get("texto", "")
            except Exception as e:  # noqa: BLE001
                self.evento(f"ir por voz: não consegui ouvir/transcrever ({e}) — o ouvido_http.py está no ar na PGX?")
            self.pedido_voz.emit(texto)
        threading.Thread(target=vai, daemon=True).start()

    def _voz_para_lugar(self, texto):
        import difflib
        import re
        import unicodedata
        import urllib.parse
        import urllib.request
        self.bt_voz.setEnabled(True)
        self.bt_voz.setText("🎤 Ir por voz (fale o lugar)")
        if not texto.strip():
            return
        sa = lambda t: "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")  # noqa: E731
        t = sa(texto)
        nomes = [g["nome"] for g in self.lugares]
        achado = next((n for n in sorted(nomes, key=len, reverse=True) if sa(n) in t), None)
        if achado is None:                    # aproximado: "mesa de café" ~ "mesa do café"
            pal = re.findall(r"\w+", t)
            pedacos = [" ".join(pal[i:j]) for i in range(len(pal)) for j in range(i + 1, min(len(pal), i + 5) + 1)]
            melhor = max(((difflib.SequenceMatcher(None, sa(n), p).ratio(), n) for n in nomes for p in pedacos),
                         default=(0, None))
            achado = melhor[1] if melhor[0] >= 0.75 else None
        if achado is None:                    # a IA decide (ER-1, só texto): "perto da janela", "onde faz café"...
            try:
                q = (f"Lugares anotados no mapa: {'; '.join(nomes)}. A pessoa disse: \"{texto}\". Para qual desses lugares "
                     "ela quer que o robô vá? Responda só com o nome exato do lugar da lista, ou NENHUM.")
                r = json.loads(urllib.request.urlopen(f"http://{self.f.cfg['pgx']}:8098/pergunta?" + urllib.parse.urlencode(
                    {"q": q, "livre": 1, "max": 20, "cam": "", "lora": 0}), timeout=30).read())
                resp = sa(r.get("cru") or "")
                achado = next((n for n in nomes if sa(n) in resp), None)
            except Exception as e:  # noqa: BLE001
                self.evento(f"ir por voz: ER-1 sem resposta ({e})")
        if achado is None:
            self.evento(f"ir por voz: ouvi \"{texto}\", mas não achei esse lugar ({', '.join(nomes)})")
            self.txt_cam.setText(f"ouvi <b>{html.escape(texto)}</b> — não é nenhum lugar anotado")
            return
        self.evento(f"ir por voz: ouvi \"{texto}\" → {achado}")
        for i in range(self.lista_obj.count()):
            it = self.lista_obj.item(i)
            g = it.data(QtCore.Qt.UserRole)
            if g and g.get("lugar") and g["nome"] == achado:
                self._planeja_obj(it)
                if self.destino is not None:
                    self._ir()                # a confirmação de sempre (área livre, PARAR à mão)
                return

    def _centraliza(self):
        p = self._pose()
        if p:
            self.vista.setRange(xRange=(p[0] - 4, p[0] + 4), yRange=(p[1] - 4, p[1] + 4))

    # ── lugares anotados (12/11) ──
    def _salva_lugares(self):
        os.makedirs(os.path.dirname(self.arq_lug), exist_ok=True)
        with open(self.arq_lug, "w") as fh:
            json.dump(self.lugares, fh, ensure_ascii=False, indent=1)
        self.v_obj, self._t_sinc = -1, 0.0        # refaz a lista/desenho e copia para a PGX

    def _anota(self, x, y, yaw=None):
        nome, ok = QtWidgets.QInputDialog.getText(self, "Anotar lugar", "Nome do lugar (ex.: mesa do café):")
        nome = nome.strip()
        if not ok or not nome:
            return
        self.lugares = [g for g in self.lugares if g["nome"].lower() != nome.lower()]      # mesmo nome: substitui
        self.lugares.append({"nome": nome, "x": round(float(x), 3), "y": round(float(y), 3),
                             "yaw": None if yaw is None else round(float(yaw), 3)})
        self._salva_lugares()
        self.evento(f"lugar anotado: {nome} em ({x:+.2f}, {y:+.2f})"
                    + ("" if yaw is None else f", virado {np.degrees(yaw):+.0f}°"))

    def _anota_robo(self):
        p = self._pose()
        if p is None:
            self.evento("anotar lugar: sem a pose do robô (localize primeiro)")
            return
        self._anota(p[0], p[1], np.radians(p[2]))

    def _menu_lista(self, pos):
        it = self.lista_obj.itemAt(pos)
        g = it.data(QtCore.Qt.UserRole) if it else None
        if not g or not g.get("lugar"):
            return
        m = QtWidgets.QMenu(self)
        a_ir = m.addAction("Planejar o caminho até aqui")
        a_del = m.addAction("Apagar este lugar")
        a = m.exec_(self.lista_obj.mapToGlobal(pos))
        if a == a_ir:
            self._planeja_obj(it)
        elif a == a_del:
            self.lugares = [x for x in self.lugares if x["nome"] != g["nome"]]
            self._salva_lugares()
            self.evento(f"lugar apagado: {g['nome']}")

    def _sincroniza_lugares(self, lista):
        """Copia os lugares deste PC para o serviço de objetos da PGX (o que a IA lê): manda os que faltam ou mudaram
        e apaga de lá os que não existem mais aqui."""
        import urllib.parse
        base = self.f.url("pgx", "objetos")
        la = {o["nome"]: o for o in lista if o.get("fixo")}
        for g in self.lugares:
            o = la.pop(g["nome"], None)
            if o and abs(o["centro"][0] - g["x"]) < 2e-3 and abs(o["centro"][1] - g["y"]) < 2e-3 \
                    and o.get("pose_yaw") == g["yaw"]:
                continue
            q = {"nome": g["nome"], "x": g["x"], "y": g["y"]}
            if g["yaw"] is not None:
                q["yaw"] = g["yaw"]
            self.f.post(base + "/anota?" + urllib.parse.urlencode(q), None, None, metodo="GET")
        for o in la.values():
            self.f.post(base + f"/apaga?id={o['id']}", None, None, metodo="GET")

    def _clique(self, ev):
        if ev.button() == QtCore.Qt.RightButton:
            pt = self.vista.plotItem.vb.mapSceneToView(ev.scenePos())
            m = QtWidgets.QMenu(self)
            a_pt = m.addAction(f"📍 Anotar este ponto ({pt.x():+.2f}, {pt.y():+.2f})…")
            a_rb = m.addAction("📍 Anotar onde o robô está (com a direção)…")
            a = m.exec_(QtGui.QCursor.pos())
            if a == a_pt:
                self._anota(pt.x(), pt.y())
            elif a == a_rb:
                self._anota_robo()
            return
        if ev.button() != QtCore.Qt.LeftButton:
            return
        pt = self.vista.plotItem.vb.mapSceneToView(ev.scenePos())
        self._planeja(pt.x(), pt.y(), f"ponto ({pt.x():+.2f}, {pt.y():+.2f})")

    def _planeja_obj(self, item):
        o = item.data(QtCore.Qt.UserRole)
        if o and o.get("lugar"):
            # lugar com direção (anotado com o robô lá): para exatamente naquela pose; ponto solto: se estiver colado
            # num móvel (a própria mesa), chega perto e vira para ele
            perto = 0.0
            if o["yaw"] is None and self.grade is not None:
                obst, i0, j0 = self.grade
                i, j = int(np.floor(o["x"] / self.CEL)) - i0, int(np.floor(o["y"] / self.CEL)) - j0
                if obst[max(0, i - 7):max(0, i + 8), max(0, j - 7):max(0, j + 8)].any():
                    perto = 0.45
            self._planeja(o["x"], o["y"], o["nome"], parar_antes=perto, yaw_fim=o["yaw"])
        elif o:
            self._planeja(o["centro"][0], o["centro"][1], o.get("pt") or o["nome"], parar_antes=0.45)

    def _planeja(self, gx, gy, nome, parar_antes=0.0, yaw_fim=None):
        """A* no mapa 2D com a MARGEM DO CORPO (35 cm): só mostra o caminho — quem anda é a locomoção da Unitree."""
        import heapq
        self._pedido = (gx, gy, nome, parar_antes, yaw_fim)
        self.destino = None
        self.bt_ir.setEnabled(False)
        self.alvo.setData([gx], [gy])
        p = self._pose()
        if p is None or self.grade is None:
            self.txt_cam.setText("sem pose do robô ou sem mapa: não dá para planejar")
            return
        obst, i0, j0 = self.grade
        W, H = obst.shape
        # 16/11: margem do corpo 0,35 -> 0,40 m (o G1 raspou num ventilador seguindo o caminho mais curto)
        r = int(np.ceil(self.MARGEM / self.CEL))
        obst_tudo = obst.copy()
        inf = obst.copy()
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                if di * di + dj * dj <= r * r:
                    inf[max(0, di):W + min(0, di), max(0, dj):H + min(0, dj)] |= \
                        obst[max(0, -di):W + min(0, -di), max(0, -dj):H + min(0, -dj)]
        cel = lambda x, y: (int(np.floor(x / self.CEL)) - i0, int(np.floor(y / self.CEL)) - j0)  # noqa: E731
        # 13/11: DE FRENTE PARA UM MÓVEL (mesa a < 60 cm, num cone de ±35°) e o destino fica para os lados/atrás: virar ali
        # bate o braço na mesa — primeiro anda de RÉ 45 cm (se atrás estiver livre) e o caminho começa de lá
        recuo, yr = 0.0, np.radians(p[2])
        def ocupado(dx, dy):
            i, j = cel(p[0] + dx, p[1] + dy)
            return 0 <= i < W and 0 <= j < H and obst[i, j]
        frente = any(ocupado(d * np.cos(yr + a_), d * np.sin(yr + a_))
                     for d in np.arange(0.15, 0.61, 0.05) for a_ in np.radians(np.arange(-35, 36, 7)))
        ang_alvo = np.degrees(np.arctan2(gy - p[1], gx - p[0])) - p[2]
        ang_alvo = (ang_alvo + 180) % 360 - 180
        if frente and abs(ang_alvo) > 50:
            atras_livre = not any(ocupado(-d * np.cos(yr) - l_ * np.sin(yr), -d * np.sin(yr) + l_ * np.cos(yr))
                                  for d in np.arange(0.15, 0.81, 0.05) for l_ in (-0.25, 0.0, 0.25))
            if atras_livre:
                recuo = 0.45
                p = (p[0] - recuo * np.cos(yr), p[1] - recuo * np.sin(yr), p[2])
            else:
                self.evento("caminho: de frente para o móvel e SEM espaço atrás para dar ré — cuidado ao virar")
        a, b = cel(p[0], p[1]), cel(gx, gy)
        if not (0 <= b[0] < W and 0 <= b[1] < H) or not (0 <= a[0] < W and 0 <= a[1] < H):
            self.txt_cam.setText("o destino (ou o robô) está fora do mapa")
            return
        # 09/11: o que o lidar vê AGORA (pessoa passando) bloqueia o caminho enquanto estiver lá (não fica no mapa)
        vv = getattr(self.f, "slam_vivo", None)
        if vv is not None and time.time() - vv[0] < 1.5:
            Pv = vv[1]
            Pv = Pv[Pv[:, 2] > float(np.percentile(Pv[:, 2], 3)) + 0.12]
            vi = np.floor(Pv[:, 0] / self.CEL).astype(int) - i0
            vj = np.floor(Pv[:, 1] / self.CEL).astype(int) - j0
            k = (vi >= 0) & (vi < W) & (vj >= 0) & (vj < H)
            agora = np.zeros_like(obst)
            agora[vi[k], vj[k]] = True
            obst_tudo |= agora
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    if di * di + dj * dj <= r * r:
                        inf[max(0, di):W + min(0, di), max(0, dj):H + min(0, dj)] |= \
                            agora[max(0, -di):W + min(0, -di), max(0, -dj):H + min(0, -dj)]
        conhecido = getattr(self, "base_livre", np.ones_like(obst)) | (getattr(self, "base_obst", obst) & ~obst)
        # 16/11: o robô parado PERTO da mesa já está dentro da margem: as células em volta do ponto de partida (que
        # não são obstáculo de verdade) ficam livres, senão o A* não sai do lugar ("sem caminho livre")
        ii, jj = np.ogrid[:W, :H]
        bolha = ((ii - a[0]) ** 2 + (jj - a[1]) ** 2 <= (r + 2) ** 2) & ~obst_tudo
        inf[bolha] = False
        inf[a] = False
        if parar_antes > 0:                       # objeto em cima da mesa: o alvo é chegar perto, não entrar nela
            livres = np.argwhere(~inf)
            d = np.hypot(livres[:, 0] - b[0], livres[:, 1] - b[1]) * self.CEL
            ok = livres[d >= parar_antes]
            if len(ok):
                b = tuple(ok[np.argmin(np.hypot(ok[:, 0] - b[0], ok[:, 1] - b[1]))])
        # 16/11: APROXIMAÇÃO FINAL — o lugar anotado onde o robô fica PARA MANIPULAR (a ~20 cm da mesa) cai dentro da
        # margem de 35 cm e o A* recusava ("colado num obstáculo"). Agora: o caminho com a margem vai até a célula livre
        # mais perto (até 1 m) e o ÚLTIMO trecho é uma reta até a pose anotada (a Unitree anda em linha reta até cada
        # pose), conferida só contra os obstáculos REAIS (sem inflar).
        final = None
        if yaw_fim is not None:                   # 16/11: CHEGADA RETA — ponto de espera recuado na direção da mesa
            for dpre in (0.6, 0.7, 0.5, 0.8):
                px, py = gx - dpre * np.cos(yaw_fim), gy - dpre * np.sin(yaw_fim)
                pre = cel(px, py)
                if not (0 <= pre[0] < W and 0 <= pre[1] < H) or inf[pre]:
                    continue
                n_ = int(max(abs(b[0] - pre[0]), abs(b[1] - pre[1]))) + 1
                reta = [(int(round(pre[0] + (b[0] - pre[0]) * t)), int(round(pre[1] + (b[1] - pre[1]) * t)))
                        for t in np.linspace(0, 1, n_ + 1)]
                if not any(obst_tudo[q] for q in reta):
                    final, b = (gx, gy), pre
                    self.evento(f"caminho até {nome}: ponto de espera a {dpre:.1f} m, de frente para a direção anotada")
                    break
        if final is None and inf[b] and yaw_fim is not None:
            livres = np.argwhere(~inf)
            d = np.hypot(livres[:, 0] - b[0], livres[:, 1] - b[1]) * self.CEL
            cand = livres[d <= 1.0]
            for pre in sorted(map(tuple, cand), key=lambda q: np.hypot(q[0] - b[0], q[1] - b[1])):
                n_ = int(max(abs(b[0] - pre[0]), abs(b[1] - pre[1]))) + 1
                reta = [(int(round(pre[0] + (b[0] - pre[0]) * t)), int(round(pre[1] + (b[1] - pre[1]) * t)))
                        for t in np.linspace(0, 1, n_ + 1)]
                if not any(obst[q] for q in reta):
                    final, b = (gx, gy), pre
                    break
        if inf[b]:
            self.txt_cam.setText(f"{nome}: o destino está colado num obstáculo (margem de 35 cm do corpo) e não achei "
                                 "uma reta livre até ele")
            self.plano.setData([], [])
            return
        # 16/11: o MEIO dos corredores — cada célula custa mais quanto mais perto de um obstáculo (até FOLGA_BOA m):
        # o caminho só raspa parede/móvel quando não há outra passagem (antes: o mais curto, colado na margem)
        folga = self._folga(obst_tudo, int(np.ceil(self.FOLGA_BOA / self.CEL)), self.CEL)
        pen = 1.0 + self.PESO_FOLGA * np.clip((self.FOLGA_BOA - folga) / (self.FOLGA_BOA - self.MARGEM), 0, 1) ** 2
        viz = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        g, de, fila = {a: 0.0}, {}, [(0.0, a)]
        while fila:
            _, c = heapq.heappop(fila)
            if c == b:
                break
            for dx, dy, w in viz:
                n = (c[0] + dx, c[1] + dy)
                if 0 <= n[0] < W and 0 <= n[1] < H and not inf[n]:
                    ng = g[c] + w * pen[n] * (1.0 if conhecido[n] else 3.0)   # chão nunca visto: evita, mas não proíbe
                    if ng < g.get(n, 1e18):
                        g[n], de[n] = ng, c
                        heapq.heappush(fila, (ng + np.hypot(n[0] - b[0], n[1] - b[1]), n))
        if b not in g:
            self.txt_cam.setText(f"{nome}: sem caminho livre até lá")
            self.plano.setData([], [])
            self.destino = None
            self.bt_ir.setEnabled(False)
            return
        cam = [b]
        while cam[-1] != a:
            cam.append(de[cam[-1]])
        c = (np.array(cam[::-1], float) + [i0 + 0.5, j0 + 0.5]) * self.CEL
        if final is not None:                     # 16/11: a reta final até a pose anotada (de frente para a mesa)
            c = np.vstack([c, np.array([final], float)])
            self.evento(f"caminho até {nome}: aproximação final em linha reta ({np.hypot(*(c[-1] - c[-2])):.2f} m)")
        self.plano.setData(c[:, 0], c[:, 1])
        L = float(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1)))
        # destino da navegação: o fim do caminho; virado para o objeto (ou na direção do último trecho); a Unitree só
        # aceita até 10 m: além disso, vai até o ponto do caminho a ~9 m e avisa
        acum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        k = len(c) - 1 if acum[-1] <= 9.5 else int(np.searchsorted(acum, 9.0))
        fx, fy = c[k]
        if parar_antes > 0 and k == len(c) - 1:
            yaw_f = float(np.arctan2(gy - fy, gx - fx))
        else:
            j = max(0, k - 6)
            yaw_f = float(np.arctan2(fy - c[j][1], fx - c[j][0])) if k > 0 else 0.0
        if yaw_fim is not None and k == len(c) - 1:
            yaw_f = float(yaw_fim)                # lugar anotado com direção
        self.destino = {"x": float(fx), "y": float(fy), "yaw": yaw_f, "nome": nome, "parcial": k != len(c) - 1,
                        "dist": float(acum[k]), "recuo": recuo, "caminho": c[:k + 1],
                        "final": final is not None and k == len(c) - 1, "yaw_anotado": yaw_fim is not None}
        # 12/11: o "grafo" para a Unitree: ela anda em LINHA RETA até cada pose, então o caminho vira uma fila de nós
        # (os cantos do caminho; trechos de no máx. 3 m) mandados um de cada vez pelo 1102
        nos = self._nos(c[:k + 1], yaw_f)
        if not self._nos_livres(nos, p, inf, cel, final is not None):     # 16/11: a reta entre nós cortava a margem
            nos = self._nos(c[:k + 1], yaw_f, tol=0.02, max_trecho=1.0)
        self.destino["nos"] = nos
        ij = [cel(x_, y_) for x_, y_ in c[:k + 1]]
        fol = [folga[q] for q in ij if 0 <= q[0] < W and 0 <= q[1] < H]
        self.destino["folga_min"] = float(min(fol[:-max(1, int(0.6 / self.CEL))] or fol)) if fol else 0.0
        self.nos_plot.setData([n[0] for n in self.destino["nos"]], [n[1] for n in self.destino["nos"]])
        self.bt_ir.setEnabled(True)
        dyaw = np.degrees(np.arctan2(c[min(5, len(c) - 1), 1] - p[1], c[min(5, len(c) - 1), 0] - p[0])) - p[2]
        dyaw = (dyaw + 180) % 360 - 180
        self.txt_cam.setText(f"<b>{html.escape(nome)}</b><br>{L:.1f} m de caminho · ~{L / 0.4:.0f} s a 0,4 m/s<br>"
                             f"virar {abs(dyaw):.0f}° para a {'esquerda' if dyaw > 0 else 'direita'} no começo<br>"
                             f"{len(self.destino['nos'])} nó(s) em linha reta (pontos amarelos)<br>"
                             f"folga mínima até obstáculos no caminho: {self.destino['folga_min']:.2f} m<br>"
                             + (f"<b>primeiro anda de ré {recuo:.2f} m</b> (está de frente para um móvel)<br>" if recuo else "")
                             + "<i>▶ Ir até lá: a Unitree anda de nó em nó (pede confirmação)</i>")
        self.evento(f"caminho até {nome}: {L:.1f} m")

    def atualiza(self):
        f = self.f
        # 09/11: com o mapa da sala no quadro da Unitree (mapa_sala.py --pose unitree: denso e que se limpa), o 2D sai
        # dele; senão, do mapa ralo da própria Unitree
        # 09/11 (noite): o 2D é o MAPA SALVO do robô (fixo); mapeando, o que está sendo montado
        salvo = getattr(f, "slam_mapa", None)
        densa = False
        fonte = ((salvo,), "slam_mapa") if salvo is not None else (f.slam_nuvem, "slam_nuvem")
        if fonte[0] is not None and (fonte[1], f.v.get(fonte[1])) != self.v:
            self.v = (fonte[1], f.v.get(fonte[1]))
            P = fonte[0][0]
            chao = float(np.percentile(P[:, 2], 3))
            # 09/11: chão LOCAL (blocos de 1 m, preso a ±15 cm do geral): uma inclinação pequena da nuvem não vira
            # "obstáculo" longe do robô
            blo = np.floor(P[:, :2]).astype(np.int64)
            _, ib = np.unique(blo, axis=0, return_inverse=True)
            ib = ib.ravel()
            o = np.lexsort((P[:, 2], ib))
            ini = np.r_[0, np.nonzero(np.diff(ib[o]))[0] + 1]
            n_b = np.diff(np.r_[ini, len(o)])
            chao_b = P[o[ini + (n_b * 0.05).astype(int)], 2]
            chao_b = np.clip(chao_b, chao - 0.15, chao + 0.15)
            h = P[:, 2] - chao_b[ib]
            ij = np.floor(P[:, :2] / self.CEL).astype(int)
            i0, j0 = ij.min(0)
            W, H = ij.max(0) - ij.min(0) + 1
            if W * H < 25_000_000:
                livre = np.zeros((W, H), bool)
                ocup = np.zeros((W, H), np.int32)
                c = ij - [i0, j0]
                m_chao = h < 0.10
                livre[c[m_chao, 0], c[m_chao, 1]] = True
                m_obs = (h >= 0.10) & (h <= 1.8)
                np.add.at(ocup, (c[m_obs, 0], c[m_obs, 1]), 1)
                def fecha(m, r=1):   # preenche buracos de 1 célula (a nuvem do mapa é rala)
                    d = m.copy()
                    for di in range(-r, r + 1):
                        for dj in range(-r, r + 1):
                            d[max(0, di):W + min(0, di), max(0, dj):H + min(0, dj)] |= \
                                m[max(0, -di):W + min(0, -di), max(0, -dj):H + min(0, -dj)]
                    return d
                obst = fecha(ocup >= 2)
                if salvo is not None:
                    # 09/11: o mapa salvo é ralo e tem rastro de gente: obstáculo só com COLUNA de verdade (coluna de
                    # 10 cm com >= 3 pontos e >= 15 cm de altura entre eles), senão a margem do corpo fecha a sala
                    jc = np.floor(c[m_obs] / 2).astype(int)
                    if len(jc):
                        uc, ic, nc = np.unique(jc, axis=0, return_inverse=True, return_counts=True)
                        ic = ic.ravel()
                        zlo, zhi = np.full(len(uc), 9.0), np.full(len(uc), -9.0)
                        np.minimum.at(zlo, ic, h[m_obs])
                        np.maximum.at(zhi, ic, h[m_obs])
                        boa = uc[(nc >= 3) & (zhi - zlo >= 0.15)]
                        ob = np.zeros((W, H), bool)
                        for di in (0, 1):
                            for dj in (0, 1):
                                ii, jj = boa[:, 0] * 2 + di, boa[:, 1] * 2 + dj
                                k = (ii < W) & (jj < H)
                                ob[ii[k], jj[k]] = True
                        obst = ob
                livre = fecha(fecha(livre, 2), 2) & ~obst            # o mapa salvo é ralo: o chão cresce 20 cm
                # 09/11: buraco (chão nunca visto) cercado de chão vira chão: >= 5 dos 8 vizinhos livres, 4 passadas
                for _ in range(4):
                    L = np.pad(livre, 1).astype(np.int8)
                    viz = sum(L[1 + di:W + 1 + di, 1 + dj:H + 1 + dj] for di in (-1, 0, 1) for dj in (-1, 0, 1)
                              if di or dj)
                    livre |= (viz >= 5) & ~obst
                img = np.full((W, H, 3), (9, 11, 16), np.uint8)          # nunca visto
                img[livre] = (38, 48, 66)                                # chão livre
                img[fecha(obst) & ~obst] = (70, 110, 160)                # margem das paredes
                img[obst] = (226, 234, 245)                              # parede / móvel
                self.base_img, self.base_obst, self.base_livre = img, obst, livre
                self.livre_n = np.zeros((W, H), np.int32)     # 09/11: raios do lidar ao vivo que passaram pela célula
                self.bate_n = np.zeros((W, H), np.int32)      #        e batidas nela
                self.img.setImage(img, levels=(0, 255))
                self.grade = (obst, i0, j0)
                self.img.setRect(QtCore.QRectF(i0 * self.CEL, j0 * self.CEL, W * self.CEL, H * self.CEL))
                self.info.setText(f"{'mapa salvo do robô' if salvo is not None else 'mapa sendo montado'} · "
                                  f"{len(P) // 1000} mil pontos · chão a {chao:+.2f} m do lidar · "
                                  f"{int(livre.sum() * self.CEL ** 2)} m² de chão visto · "
                                  f"{int(obst.sum())} células de parede/móvel · clique: coordenada")
        p = self._pose()
        if p:
            self.robo.setPos(p[0], p[1])
            self.robo.setStyle(angle=180 - p[2])      # ArrowItem aponta para a esquerda em 0°
            if self._centrar:
                self._centrar = False
                self._centraliza()
        if f.v.get("objetos") != self.v_obj:
            self.v_obj = f.v.get("objetos")
            dados = f.http.get("objetos") or {}
            self.lista_obj.clear()
            for g in self.lugares:                # 12/11: os lugares anotados primeiro
                txt = "📍 " + g["nome"]
                if p:
                    a = (np.degrees(np.arctan2(g["y"] - p[1], g["x"] - p[0])) - p[2] + 180) % 360 - 180
                    txt += f"   {np.hypot(g['x'] - p[0], g['y'] - p[1]):.1f} m · " + \
                        ("à frente" if abs(a) < 15 else f"{abs(a):.0f}° {'esq' if a > 0 else 'dir'}")
                it = QtWidgets.QListWidgetItem(txt)
                it.setData(QtCore.Qt.UserRole, dict(g, lugar=True))
                it.setToolTip("duplo clique: planejar o caminho · botão direito: apagar")
                self.lista_obj.addItem(it)
            if f.fresco("objetos", 10) and time.time() - self._t_sinc > 5:
                self._t_sinc = time.time()
                self._sincroniza_lugares(dados.get("objetos") or [])
            for o in dados.get("objetos") or []:
                if o.get("quadro") != "unitree" or o.get("fixo"):
                    continue
                txt = o.get("pt") or o["nome"]
                if "dist_m" in o:
                    a = o["ang_graus"]
                    txt += f"   {o['dist_m']:.1f} m · " + ("à frente" if abs(a) < 15 else f"{abs(a):.0f}° {'esq' if a > 0 else 'dir'}")
                it = QtWidgets.QListWidgetItem(txt)
                it.setData(QtCore.Qt.UserRole, o)
                self.lista_obj.addItem(it)
            for it in self.obj_itens:
                self.vista.removeItem(it)
            self.obj_itens = []
            lista = (f.http.get("objetos") or {}).get("objetos") or [] if f.fresco("objetos", 10) else []
            for g in self.lugares:                # lugar: estrela ciano com o nome (e um traço na direção, se tiver)
                li = self.vista.plot([g["x"]], [g["y"]], pen=None, symbol="star", symbolSize=20,
                                     symbolBrush=(60, 220, 255), symbolPen=pg.mkPen("k", width=1))
                tx = pg.TextItem(g["nome"], color=(60, 220, 255), anchor=(0.5, 1.4))
                tx.setPos(g["x"], g["y"])
                self.vista.addItem(tx)
                self.obj_itens += [li, tx]
                if g["yaw"] is not None:
                    self.obj_itens.append(self.vista.plot([g["x"], g["x"] + 0.35 * np.cos(g["yaw"])],
                                                          [g["y"], g["y"] + 0.35 * np.sin(g["yaw"])],
                                                          pen=pg.mkPen((60, 220, 255), width=3)))
            for o in lista:
                if o.get("quadro") != "unitree" or o.get("fixo"):
                    continue
                (cx, cy, _), (sx, sy, _), yaw = o["centro"], o["tamanho"], o["yaw"]
                c, s_ = np.cos(yaw), np.sin(yaw)
                q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * [max(sx, 0.08) / 2, max(sy, 0.08) / 2]
                q = q @ np.array([[c, s_], [-s_, c]]) + [cx, cy]
                li = self.vista.plot(q[:, 0], q[:, 1], pen=pg.mkPen((255, 225, 60), width=2.5))
                tx = pg.TextItem(o.get("pt") or o["nome"], color=(255, 225, 60), anchor=(0.5, 1.2))
                tx.setPos(cx, cy)
                self.vista.addItem(tx)
                self.obj_itens += [li, tx]
        vv = getattr(f, "slam_vivo", None)
        if vv is not None and time.time() - vv[0] < 1.5 and self.grade is not None and f.slam_T is not None \
                and vv[0] != getattr(self, "_t_limpa", 0) and time.time() - getattr(self, "_t_limpa_r", 0) > 0.4:
            self._t_limpa, self._t_limpa_r = vv[0], time.time()
            self._limpa_vivo(vv[1], f.slam_T[:3, 3])
        if vv is not None and time.time() - vv[0] < 1.5:
            P = vv[1]
            m = (P[:, 2] > float(np.percentile(P[:, 2], 3)) + 0.12)          # sem o chão
            self.vivo.setData(P[m, 0][::2], P[m, 1][::2])
        else:
            self.vivo.setData([], [])
        r = np.array(f.slam_rastro, float) if len(f.slam_rastro) > 1 else None
        if r is not None and (len(r), tuple(r[-1][:2])) != getattr(self, "_rastro_v", None):
            self._rastro_v = (len(r), tuple(r[-1][:2]))
            # 13/11: o rastro bruto treme (ruído da localização) e risca o mapa: só um ponto a cada 4 cm, e um salto > 0,5 m
            # (relocalização) quebra a linha em vez de riscar a sala
            xs, ys, ult = [], [], None
            for x, y in r[:, :2]:
                if ult is None or np.hypot(x - ult[0], y - ult[1]) >= 0.04:
                    if ult is not None and np.hypot(x - ult[0], y - ult[1]) > 0.5:
                        xs.append(np.nan)
                        ys.append(np.nan)
                    xs.append(x)
                    ys.append(y)
                    ult = (x, y)
            self.caminho.setData(np.array(xs), np.array(ys), connect="finite")
        if not f.fresco("slam", 3):
            self.info.setText("SLAM da Unitree sem pose (slam_unitree.py mapear/localizar + ponte no robô)")


# ── odometria ───────────────────────────────────────────────────────────
class PainelOdometria(QtWidgets.QWidget):
    def __init__(self, f):
        super().__init__()
        self.f = f
        self.txt = QtWidgets.QLabel()
        self.txt.setWordWrap(True)
        self.plot = pg.PlotWidget()
        self.plot.setBackground((17, 20, 27))
        self.plot.setAspectLocked(True)
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLabel("bottom", "x (m)")
        self.plot.setLabel("left", "y (m)")
        self.curva = self.plot.plot(pen=pg.mkPen((255, 210, 60), width=2))
        self.robo = self.plot.plot(symbol="o", symbolBrush=(62, 139, 255), symbolSize=12, pen=None)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(titulo("caminho na sala (visto de cima)"))
        lay.addWidget(self.plot, 1)
        lay.addWidget(self.txt)

    def atualiza(self):
        P = self.f.sala_pose
        if not P:
            self.txt.setText("mapa da sala (mapa_sala.py) sem resposta")
            return
        r = np.array(P.get("rastro") or [[0, 0, 0]], float)
        self.curva.setData(r[:, 0], r[:, 1])
        T = P.get("T_sala_corpo")
        if T:
            self.robo.setData([T[0][3]], [T[1][3]])
        fu = P.get("fusao") or {}
        dist = float(np.sum(np.linalg.norm(np.diff(r[:, :2], axis=0), axis=1))) if len(r) > 1 else 0.0
        yaw = np.degrees(np.arctan2(T[1][0], T[0][0])) if T else 0.0
        self.txt.setText(f"<b>{P.get('odometria', '?')}</b> · FAST-LIO {'ok' if P.get('lio_vivo') else 'PARADO'} · "
                         f"posição ({T[0][3]:.2f}, {T[1][3]:.2f}) m, yaw {yaw:.1f}° · andou {dist:.2f} m<br>" if T else "")
        if fu:
            self.txt.setText(self.txt.text() + f"fusão: {fu.get('aceitas')} aceitas · {fu.get('recusadas')} recusadas · "
                             f"{fu.get('resets')} resets · última correção {fu.get('inov_cm')} cm / {fu.get('inov_graus')}° · "
                             f"pernas {fu.get('odom_hz')} Hz")


# ── eventos ─────────────────────────────────────────────────────────────
class PainelEventos(QtWidgets.QPlainTextEdit):
    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setMaximumBlockCount(2000)

    def adiciona(self, txt):
        import logging
        logging.getLogger("studio").info("evento: %s", txt)
        self.appendPlainText(f"{time.strftime('%H:%M:%S')}  {txt}")
