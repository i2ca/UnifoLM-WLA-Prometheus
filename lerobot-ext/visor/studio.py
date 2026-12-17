#!/usr/bin/env python
"""PROMETHEUS STUDIO (09/11/2026) — o app de controle e visualização do G1 "Prometheus" para o seu PC.

Qt5 + OpenGL no lugar das cabines no navegador (que engasgavam com as nuvens de pontos). Lê direto do robô (ZMQ) e
conversa com os serviços que já existem (cabine do robô, cabine do ER-1, painel do init, mapa da sala):

  Mundo 3D (centro)  G1 com os dedos, nuvens do lidar e da D435i, sala do nvblox, rastro do FAST-LIO
  Câmeras            cabeça, profundidade e os dois punhos
  Tato               as 9 almofadas de cada mão + "o modelo usa o tato?"
  Estado do robô     bateria, pânico, IMU, motores mais quentes (painel do init)
  WLA                tarefa, PARAR, pose inicial, onde o modelo olha
  ER-1               conversa, planejar, liberar e confirmar plano
  Odometria          caminho visto de cima, fusão FAST-LIO + pernas
  Eventos            o que aconteceu (conexões, comandos)

Os painéis se encaixam, soltam e escondem (menu Exibir); o arranjo fica salvo. Endereços em Arquivo > Conexões.

    bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/visor/abre_studio.sh
"""
import json
import logging
import logging.handlers
import os
import sys
import threading
import time
import traceback
from pathlib import Path

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PyQt5")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402

import fontes as F  # noqa: E402
import paineis as P  # noqa: E402
from vista3d import Vista3D  # noqa: E402

VERSAO = "1.1 · 09/11/2026"
PASTA_LOG = Path.home() / ".local" / "state" / "prometheus_studio"
LOG = logging.getLogger("studio")


def prepara_log():
    """Log em arquivo (gira em 5 x 2 MB) + erros não tratados vão para o log em vez de fechar o app."""
    PASTA_LOG.mkdir(parents=True, exist_ok=True)
    h = logging.handlers.RotatingFileHandler(PASTA_LOG / "studio.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(threadName)s: %(message)s"))
    logging.getLogger().addHandler(h)
    logging.getLogger().setLevel(logging.INFO)

    def sem_fechar(tipo, valor, tb):
        if issubclass(tipo, KeyboardInterrupt):   # Ctrl+C no terminal: fecha de verdade
            QtWidgets.QApplication.quit()
            return
        LOG.error("erro não tratado:\n%s", "".join(traceback.format_exception(tipo, valor, tb)))
    sys.excepthook = sem_fechar
    threading.excepthook = lambda a: sem_fechar(a.exc_type, a.exc_value, a.exc_traceback)
TEMA = """
* { font-family: 'Inter', 'Segoe UI', 'Noto Sans', sans-serif; font-size: 10pt; }
QMainWindow, QWidget { background: #0f1218; color: #e4e6eb; }
QTabWidget#abas_centro::pane { border: none; }
QTabBar::tab { background: #0b0e13; color: #8b93a3; padding: 7px 18px; border: none; border-bottom: 2px solid transparent; font-weight: 600; }
QTabBar::tab:selected { color: #e4e6eb; border-bottom: 2px solid #3e8bff; background: #121722; }
QTabBar::tab:hover { color: #e4e6eb; }
QDockWidget::title { background: #0b0e13; padding: 6px 8px; font-weight: 700; color: #aab2c0; }
QMenuBar { background: #0b0e13; border-bottom: 1px solid #1f2530; padding: 2px; }
QMenuBar::item { padding: 5px 10px; border-radius: 5px; } QMenuBar::item:selected { background: #1c2230; }
QMenu { background: #151a23; border: 1px solid #262d3b; padding: 4px; }
QMenu::item { padding: 6px 22px; border-radius: 4px; } QMenu::item:selected { background: #24406e; }
QMenu::separator { height: 1px; background: #262d3b; margin: 4px 8px; }
QToolBar { background: #0b0e13; border: none; border-bottom: 1px solid #1f2530; spacing: 6px; padding: 4px 8px; }
QToolBar QToolButton { padding: 4px 9px; border-radius: 5px; color: #b8c0d0; }
QToolBar QToolButton:checked { background: #1c2b45; color: #e4e6eb; } QToolBar QToolButton:hover { background: #1a202b; }
QDockWidget { titlebar-close-icon: none; color: #9aa3b8; font-weight: 600; }
QDockWidget::title { background: #121620; padding: 6px 10px; border-bottom: 1px solid #1f2530; text-transform: uppercase; }
QStatusBar { background: #0b0e13; border-top: 1px solid #1f2530; color: #8b93a1; }
QPushButton { background: #1a202b; border: 1px solid #2a3242; border-radius: 6px; padding: 6px 12px; }
QPushButton:hover { background: #222a38; } QPushButton:disabled { color: #545c6b; }
QPushButton#primario { background: #2b6fe0; border-color: #2b6fe0; } QPushButton#primario:hover { background: #3a7cf0; }
QPushButton#perigo { background: #6b2229; border-color: #8a3038; font-weight: 700; }
QLineEdit, QComboBox, QPlainTextEdit, QTextBrowser, QTableWidget { background: #0a0d12; border: 1px solid #262d3b;
  border-radius: 6px; padding: 5px; selection-background-color: #24406e; }
QHeaderView::section { background: #121620; border: none; padding: 4px; color: #9aa3b8; }
QProgressBar { background: #0a0d12; border: 1px solid #262d3b; border-radius: 5px; text-align: center; height: 16px; }
QProgressBar::chunk { background: #2b6fe0; border-radius: 4px; }
QProgressBar[baixa="true"]::chunk { background: #d0473f; }
QLabel#titulo { color: #6f7a90; font-size: 8pt; font-weight: 700; letter-spacing: 1px; margin-top: 6px; }
QLabel#sutil { color: #8b93a1; font-size: 9pt; }
QLabel#tela { background: #05070b; border-radius: 6px; color: #545c6b; }
QFrame#cartao { background: #121620; border: 1px solid #1f2530; border-radius: 8px; }
QLabel#chip { border-radius: 9px; padding: 2px 9px; font-size: 9pt; background: #1a202b; color: #8b93a1; }
QLabel#chip[estado="on"] { background: #12301f; color: #6fdc8c; }
QLabel#chip[estado="off"] { background: #3a1518; color: #f0868a; }
QSplitter::handle { background: #1f2530; }
QScrollBar:vertical { background: transparent; width: 9px; } QScrollBar::handle:vertical { background: #2a3242; border-radius: 4px; }
"""



class JanelaConversa(QtWidgets.QWidget):
    """16/11: a conversa com o ER-1 destacada numa janela própria — é o MESMO painel (sai da aba e volta ao fechar)."""

    def __init__(self, dono):
        super().__init__(None, QtCore.Qt.Window)
        self.dono = dono
        self.setWindowTitle("Prometheus · conversa com o ER-1")
        self.setWindowIcon(dono._icone())
        self.resize(620, 840)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(dono.chat_painel)
        dono.chat_painel.show()
        self.t = QtCore.QTimer(self)                 # fora da aba o laço do studio não atualiza o painel
        self.t.timeout.connect(self._tick)
        self.t.start(300)

    def _tick(self):
        try:
            self.dono.chat_painel.atualiza()
        except Exception:  # noqa: BLE001
            pass

    def closeEvent(self, ev):
        self.t.stop()
        self.layout().removeWidget(self.dono.chat_painel)
        self.dono._devolve_chat()
        ev.accept()

class Sinais(QtCore.QObject):
    evento = QtCore.pyqtSignal(str)


class Conexoes(QtWidgets.QDialog):
    def __init__(self, cfg, pai):
        super().__init__(pai)
        self.setWindowTitle("Conexões")
        self.campos = {}
        form = QtWidgets.QFormLayout(self)
        rot = {"robo": "IP do robô (Jetson)", "pgx": "IP da PGX", "cabine": "cabine do robô (porta, PGX)",
               "objetos": "objetos da sala (porta, PGX)",
               "cabine_er1": "cabine do ER-1 (porta, PGX)", "painel": "painel do init (porta, robô)",
               "atencao": "atenção do WLA (porta, PGX)", "sala": "mapa da sala (porta, PGX)"}
        for k, r in rot.items():
            e = QtWidgets.QLineEdit(str(cfg[k]))
            self.campos[k] = e
            form.addRow(r, e)
        nota = QtWidgets.QLabel("As mudanças valem na próxima vez que o Studio abrir.")
        nota.setObjectName("sutil")
        form.addRow(nota)
        bts = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        bts.accepted.connect(self.accept)
        bts.rejected.connect(self.reject)
        form.addRow(bts)

    def valores(self):
        return {k: (int(e.text()) if k not in ("robo", "pgx") else e.text().strip()) for k, e in self.campos.items()}


class Preferencias(QtWidgets.QDialog):
    def __init__(self, op, fps, pontos, pai):
        super().__init__(pai)
        self.setWindowTitle("Preferências")
        form = QtWidgets.QFormLayout(self)
        self.max_lidar = QtWidgets.QSpinBox()
        self.max_lidar.setRange(5000, 400000)
        self.max_lidar.setSingleStep(5000)
        self.max_lidar.setValue(int(op["max_lidar"]))
        self.passo = QtWidgets.QComboBox()
        self.passo.addItems(["1 (cheia, pesada)", "2 (padrão)", "3", "4 (leve)"])
        self.passo.setCurrentIndex(int(op["nuvem_passo"]) - 1)
        self.max_m = QtWidgets.QDoubleSpinBox()
        self.max_m.setRange(0.5, 8.0)
        self.max_m.setSingleStep(0.5)
        self.max_m.setValue(float(op["nuvem_max_m"]))
        self.fps = QtWidgets.QSpinBox()
        self.fps.setRange(5, 60)
        self.fps.setValue(fps)
        form.addRow("pontos do lidar na tela", self.max_lidar)
        form.addRow("densidade da nuvem da câmera", self.passo)
        form.addRow("nuvem da câmera até (m)", self.max_m)
        form.addRow("quadros por segundo do 3D", self.fps)
        self.pontos = QtWidgets.QSpinBox()
        self.pontos.setRange(1, 8)
        self.pontos.setValue(pontos)
        form.addRow("tamanho dos pontos (px)", self.pontos)
        bts = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        bts.accepted.connect(self.accept)
        bts.rejected.connect(self.reject)
        form.addRow(bts)

    def valores(self):
        return {"max_lidar": self.max_lidar.value(), "nuvem_passo": self.passo.currentIndex() + 1,
                "nuvem_max_m": self.max_m.value()}, self.fps.value(), self.pontos.value()


class Studio(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.cfgs = QtCore.QSettings("LCAD", "PrometheusStudio")
        cfg = {k: self.cfgs.value(f"conexao/{k}", v, type=type(v)) for k, v in F.PADRAO.items()}
        op = {k: self.cfgs.value(f"opcoes/{k}", v, type=type(v)) for k, v in F.OPCOES.items()}
        self.fps = self.cfgs.value("opcoes/fps", 20, type=int)
        self.f = F.Fontes(cfg, op)
        self.sinais = Sinais()
        self.setWindowTitle("Prometheus Studio")
        self.setWindowIcon(self._icone())
        self.resize(1600, 960)
        self.setDockOptions(QtWidgets.QMainWindow.AnimatedDocks | QtWidgets.QMainWindow.AllowTabbedDocks
                            | QtWidgets.QMainWindow.AllowNestedDocks)
        # centro: o mundo 3D
        self.vista = Vista3D(self.f)
        # 09/11 (noite): o centro são ABAS — mundo 3D, mapa 2D e conversa com o ER-1 (antes janelas soltas)
        self.abas = QtWidgets.QTabWidget()
        self.abas.setObjectName("abas_centro")
        self.abas.setDocumentMode(True)
        self.nav = P.PainelNavegacao(self.f, lambda t: self.sinais.evento.emit(t))
        self.vista.nav = self.nav          # 13/11: o 3D mostra o caminho/destino/lugares do mapa 2D
        self.chat_painel = P.PainelER1(self.f, lambda t: self.sinais.evento.emit(t))
        self.chat_painel.nav = self.nav    # 13/11: "vai até X" na conversa com o ER-1 vira caminho no mapa
        self.abas.addTab(self.vista, "  Mundo 3D  ")
        self.abas.addTab(self.nav, "  Mapa 2D  ")
        self.abas.addTab(self.chat_painel, "  Conversa com o ER-1  ")
        bt_destaca = QtWidgets.QToolButton()            # 16/11: ⧉ = conversa numa janela própria
        bt_destaca.setText("⧉ conversa em janela")
        bt_destaca.setToolTip("Destaca a conversa com o ER-1 numa janela própria (Ctrl+T)")
        bt_destaca.clicked.connect(lambda: self._abre_chat())
        self.abas.setCornerWidget(bt_destaca, QtCore.Qt.TopRightCorner)
        try:   # 13/11: gravações do óculos -> o robô te imita (vídeo + profundidade | G1 | ER-1)
            from demos import PainelDemos
            self.demos = PainelDemos(lambda t: self.sinais.evento.emit(t))
            self.abas.addTab(self.demos, "  Demonstrações  ")
        except Exception as e:  # noqa: BLE001
            LOG.warning("aba Demonstrações indisponível: %s", e)
        self.setCentralWidget(self.abas)
        # painéis
        self.eventos = P.PainelEventos()
        self.sinais.evento.connect(self.eventos.adiciona)
        ev = self.sinais.evento.emit
        self.p = {"Câmeras": P.PainelCameras(self.f), "Tato": P.PainelTato(self.f), "Estado do robô": P.PainelEstado(self.f),
                  "WLA": P.PainelWLA(self.f, ev), "Objetos": P.PainelObjetos(self.f, ev),
                  "Odometria": P.PainelOdometria(self.f),
                  "Eventos": self.eventos}
        self.docks = {}
        lugar = {"Câmeras": QtCore.Qt.RightDockWidgetArea, "Tato": QtCore.Qt.RightDockWidgetArea,
                 "Estado do robô": QtCore.Qt.LeftDockWidgetArea, "WLA": QtCore.Qt.LeftDockWidgetArea,
                 "ER-1": QtCore.Qt.LeftDockWidgetArea, "Objetos": QtCore.Qt.LeftDockWidgetArea,
                 "Navegação": QtCore.Qt.RightDockWidgetArea, "Odometria": QtCore.Qt.BottomDockWidgetArea,
                 "Eventos": QtCore.Qt.BottomDockWidgetArea}
        for nome, w in self.p.items():
            d = QtWidgets.QDockWidget(nome, self)
            d.setObjectName("dock_" + nome)
            # 09/11: TODOS os painéis com rolagem (antes Câmeras/ER-1/Objetos/Navegação iam direto e o mínimo deles
            # somado deixava a janela com 3802x1596 de mínimo — não maximizava na tela do notebook)
            if isinstance(w, QtWidgets.QAbstractScrollArea):
                d.setWidget(w)
            else:
                sc = QtWidgets.QScrollArea()
                sc.setWidgetResizable(True)
                sc.setFrameShape(QtWidgets.QFrame.NoFrame)
                sc.setWidget(w)
                d.setWidget(sc)
            self.addDockWidget(lugar[nome], d)
            self.docks[nome] = d
        self.tabifyDockWidget(self.docks["Estado do robô"], self.docks["WLA"])
        self.tabifyDockWidget(self.docks["WLA"], self.docks["Objetos"])
        self.tabifyDockWidget(self.docks["Odometria"], self.docks["Eventos"])
        self.docks["Câmeras"].raise_()
        self.docks["WLA"].raise_()
        self.resizeDocks([self.docks["Câmeras"], self.docks["WLA"]], [560, 380], QtCore.Qt.Horizontal)
        self.resizeDocks([self.docks["Odometria"]], [230], QtCore.Qt.Vertical)
        self._menus()
        self._barra()
        self.estado = QtWidgets.QLabel()
        self.statusBar().addPermanentWidget(self.estado)
        self.statusBar().showMessage("Prometheus Studio pronto", 4000)
        self.padrao_estado = self.saveState()
        st = self.cfgs.value("janela/estado")
        if st is not None:
            self.restoreState(st)
        # 09/11: NÃO usa restoreGeometry: no XWayland ele trazia a geometria de maximizada (maior que a tela) como a
        # "normal", e maximizar/restaurar ficava alternando entre dois tamanhos iguais. Guarda o retângulo normal e a
        # flag de maximizada separados, e o retângulo é sempre recortado para caber na tela.
        self.cfgs.remove("janela/geometria")
        self._abre_maximizada = self.cfgs.value("janela/maximizada", True, type=bool)
        self.setGeometry(self._cabe_na_tela(self.cfgs.value("janela/retangulo", QtCore.QRect(), type=QtCore.QRect)))
        self.anteriores, self.t_abriu = {}, time.time()
        camadas = self.cfgs.value("janela/camadas")
        if camadas:
            try:
                import json as _j
                self.vista.aplica(_j.loads(camadas))
            except Exception:  # noqa: BLE001
                pass
        self.vista.tamanho_pontos(self.cfgs.value("opcoes/pontos", 2, type=int))
        self.chat = None
        self.t3 = QtCore.QTimer(self)
        self.t3.timeout.connect(self._3d)
        self.t3.start(int(1000 / self.fps))
        tp = QtCore.QTimer(self)
        tp.timeout.connect(self._paineis)
        tp.start(150)
        self.eventos.adiciona(f"Studio {VERSAO} · robô {cfg['robo']} · PGX {cfg['pgx']}")

    # ── aparência ──
    def _icone(self):
        pm = QtGui.QPixmap(64, 64)
        pm.fill(QtCore.Qt.transparent)
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setBrush(QtGui.QColor("#2b6fe0"))
        p.setPen(QtCore.Qt.NoPen)
        p.drawRoundedRect(4, 4, 56, 56, 14, 14)
        p.setPen(QtGui.QColor("white"))
        f = p.font()
        f.setPixelSize(34)
        f.setBold(True)
        p.setFont(f)
        p.drawText(pm.rect(), QtCore.Qt.AlignCenter, "P")
        p.end()
        return QtGui.QIcon(pm)

    def _menus(self):
        mb = self.menuBar()
        m = mb.addMenu("&Arquivo")
        m.addAction("Conexões…", self._conexoes, "Ctrl+,")
        m.addAction("Preferências…", self._preferencias)
        m.addAction("Reconectar agora", self._reconecta, "Ctrl+R")
        m.addAction("Abrir a pasta de logs", lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(PASTA_LOG))))
        m.addSeparator()
        m.addAction("Salvar arranjo dos painéis", self._salva_arranjo)
        m.addAction("Restaurar arranjo padrão", lambda: self.restoreState(self.padrao_estado))
        m.addSeparator()
        m.addAction("Sair", self.close, "Ctrl+Q")
        m = mb.addMenu("&Exibir")
        for nome, d in self.docks.items():
            a = d.toggleViewAction()
            a.setText(nome)
            m.addAction(a)
        m.addSeparator()
        m.addAction("Tela cheia", self._tela_cheia, "F11")
        m.addAction("Vista 3D padrão", self.vista.padrao, "Ctrl+0")
        m.addAction("Salvar imagem do 3D", lambda: self.eventos.adiciona(f"imagem: {self.vista.salva_imagem()}"), "Ctrl+S")
        m = mb.addMenu("&Robô")
        m.addAction("■ PARAR (WLA + navegação)", self._parar_tudo, "Esc")
        m.addAction("⟲ Pose inicial", lambda: self._post("cabine", "/inicial", "pose inicial pedida"))
        m.addSeparator()
        m.addAction("⚠ Pânico (amolece e trava)…", self._panico)
        m.addAction("Liberar o robô (rearmar)…", self._rearmar)
        m.addSeparator()
        for tipo, nome in self.POSES:
            m.addAction(f"Assumir a {nome}…", lambda _=False, t=tipo, n=nome: self._pose_painel(t, n))
        m = mb.addMenu("&Mapas")
        # 09/11: SLAM da Unitree (comandos pela ponte no robô, :5573) + o nosso mapa da sala por cima da pose dela
        m.addAction("Mapa 2D", self._mapa_janela, "Ctrl+M")
        m.addAction("1. Novo mapa da Unitree (começar a mapear)…", lambda: self._slam("mapear"))
        m.addAction("2. Terminar e salvar o mapa da Unitree…", lambda: self._slam("salvar"))
        m.addAction("Localizar no mapa salvo (robô no ponto inicial)…", lambda: self._slam("localizar"))
        m.addAction("Localizar de QUALQUER ponto (acha a posição sozinho)…", self._localiza_auto)
        m.addAction("Desligar o SLAM da Unitree…", lambda: self._slam("desligar"))
        m = mb.addMenu("E&R-1")
        m.addAction("Janela de conversa", self._abre_chat, "Ctrl+T")
        m.addAction("Nova conversa", lambda: self._post("cabine_er1", "/reset", "ER-1: nova conversa"))
        m.addAction("Abrir a cabine do ER-1 no navegador",
                    lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl(self.f.url("pgx", "cabine_er1"))))
        m.addAction("Abrir o painel do init no navegador",
                    lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl(self.f.url("robo", "painel"))))
        m = mb.addMenu("&Ferramentas")
        m.addAction("Calibração câmera ↔ lidar…", self._calibracao, "Ctrl+K")
        m.addAction("Calibrar a pinça da Dex3 (gatilho do VR)…", self._pinca, "Ctrl+P")
        m = mb.addMenu("Aj&uda")
        m.addAction("Atalhos do teclado", self._atalhos, "F1")
        m.addAction("Criar atalho no menu de aplicativos", self._atalho)
        m.addAction("Sobre o Prometheus Studio", self._sobre)

    def _barra(self):
        b = QtWidgets.QToolBar("Conexões")
        b.setObjectName("barra_conexoes")
        b.setMovable(False)
        self.addToolBar(b)
        tit = QtWidgets.QLabel("  PROMETHEUS  ")
        tit.setStyleSheet("font-weight:800;letter-spacing:2px;color:#e4e6eb")
        b.addWidget(tit)
        self.chips = {}
        for k, nome in (("juntas", "juntas"), ("maos", "mãos"), ("cameras", "câmeras"), ("lidar", "lidar"),
                        ("painel", "init"), ("cabine", "WLA"), ("atencao", "atenção"), ("er1", "ER-1"),
                        ("objetos", "objetos"), ("slam", "SLAM Unitree")):
            c = QtWidgets.QLabel(nome)
            c.setObjectName("chip")
            b.addWidget(c)
            self.chips[k] = c
        esp = QtWidgets.QWidget()
        esp.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        b.addWidget(esp)
        for txt, fn, dica in (("Subir WLA", self._sobe_wla, "sobe o servidor do WLA na PGX (v9, passo 1000)"),
                              ("Subir ER-1", self._sobe_er1, "sobe o ER-1 e a cabine do ER-1 na PGX"),
                              ("Mapa 2D", self._mapa_janela, "vai para a aba do mapa 2D (Ctrl+M)")):
            bt = QtWidgets.QPushButton(txt)
            bt.setToolTip(dica)
            bt.clicked.connect(fn)
            b.addWidget(bt)
        # 12/11: os botões do painel do init (:8095) aqui no app: assumir posição e liberar o robô
        pose = QtWidgets.QToolButton()
        pose.setText("Assumir posição ▾")
        pose.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        pose.setToolTip("Leva os braços para uma pose pelo painel do init (como os botões da página :8095)")
        mp = QtWidgets.QMenu(pose)
        for tipo, nome in self.POSES:
            mp.addAction(nome[0].upper() + nome[1:], lambda _=False, t=tipo, n=nome: self._pose_painel(t, n))
        pose.setMenu(mp)
        b.addWidget(pose)
        libera = QtWidgets.QPushButton("Liberar robô")
        libera.setToolTip("Rearma a ponte dos braços (o REARMAR do painel do init): o robô volta a aceitar comandos")
        libera.clicked.connect(self._rearmar)
        b.addWidget(libera)
        pinca = QtWidgets.QPushButton("Pinça")
        pinca.setToolTip("Calibrar a posição da pinça da Dex3 (gatilho do VR) — Ctrl+P")
        pinca.clicked.connect(self._pinca)
        b.addWidget(pinca)
        cabeca = QtWidgets.QPushButton("Cabeça")
        cabeca.setToolTip("As duas câmeras da cabeça (cima e baixo), girar a cintura e a foto panorâmica — Ctrl+B")
        cabeca.setShortcut("Ctrl+B")
        cabeca.clicked.connect(self._cabeca)
        b.addWidget(cabeca)
        conversa = QtWidgets.QPushButton("Conversa")
        conversa.setToolTip("Destaca a conversa com o ER-1 numa janela própria (Ctrl+T); fechar a janela devolve à aba")
        conversa.clicked.connect(self._abre_chat)
        b.addWidget(conversa)
        self.bateria = QtWidgets.QLabel()
        b.addWidget(self.bateria)
        parar = QtWidgets.QPushButton("■ PARAR")
        parar.setObjectName("perigo")
        parar.setToolTip("Para o WLA e a navegação (Esc)")
        parar.clicked.connect(self._parar_tudo)
        b.addWidget(parar)

    # ── laço da interface ──
    def _3d(self):
        try:
            self.vista.atualiza()
        except Exception as e:  # noqa: BLE001  (um dado estranho não derruba o 3D)
            LOG.exception("3D")
            self.statusBar().showMessage(f"3D: {e}", 3000)

    def _paineis(self):
        try:                                      # 16/11: pedidos de andar do agente, com qualquer aba na frente
            self.chat_painel.pedidos_agente()
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"agente: {e}", 3000)
        for w in (self.nav, self.chat_painel):
            if self.abas.currentWidget() is w:
                try:
                    w.atualiza()
                except Exception as e:  # noqa: BLE001
                    self.statusBar().showMessage(f"aba: {e}", 3000)
        for nome, w in self.p.items():
            if hasattr(w, "atualiza") and self.docks[nome].isVisible():
                try:
                    w.atualiza()
                except Exception as e:  # noqa: BLE001  (um painel com dado estranho não derruba o app)
                    self.statusBar().showMessage(f"{nome}: {e}", 3000)
        for k, c in self.chips.items():
            on = self.f.vivo(k)
            if self.anteriores.get(k) != on:
                c.setProperty("estado", "on" if on else "off")
                c.style().polish(c)
                if k in self.anteriores and time.time() - self.t_abriu > 5:   # na abertura, sem ruído
                    self.eventos.adiciona(f"{c.text()}: {'conectado' if on else 'SEM RESPOSTA'}")
                self.anteriores[k] = on
        b = (self.f.http.get("painel") or {}).get("bateria") or {}
        if b:
            cor = "#f0868a" if b["soc"] < 25 else "#e3b341" if b["soc"] < 40 else "#6fdc8c"
            self.bateria.setText(f"<span style='color:#8b93a1'>bateria</span> <b style='color:{cor}'>{b['soc']}%</b>  ")
        self.estado.setText(f"3D {self.vista.fps} quadros/s · lidar {self.f.hz['lidar']:.0f} Hz · "
                            f"nuvem da câmera {self.f.hz['cam']:.1f} Hz  ")

    # ── ações ──
    def _abre_chat(self):
        """16/11: DESTACA a conversa numa janela própria (a mesma conversa, com o histórico); fechar a janela devolve
        para a aba. Já destacada: traz a janela para a frente."""
        if getattr(self, "_janela_chat", None) is not None:
            self._janela_chat.show()
            self._janela_chat.raise_()
            self._janela_chat.activateWindow()
            self.chat_painel.entrada.setFocus()
            return
        idx = self.abas.indexOf(self.chat_painel)
        if idx >= 0:
            self.abas.removeTab(idx)
        self._janela_chat = JanelaConversa(self)
        self._janela_chat.show()
        self.chat_painel.entrada.setFocus()
        self.eventos.adiciona("conversa com o ER-1 em janela própria (feche a janela para voltar à aba)")

    def _devolve_chat(self):
        self._janela_chat = None
        if self.abas.indexOf(self.chat_painel) < 0:
            self.abas.insertTab(2, self.chat_painel, "  Conversa com o ER-1  ")

    def _abre_chat_antigo(self):
        if self.chat is None:
            self.chat = QtWidgets.QWidget(None, QtCore.Qt.Window)
            self.chat.setWindowTitle("Prometheus · conversa com o ER-1")
            self.chat.setWindowIcon(self._icone())
            self.chat.resize(560, 760)
            self.chat_painel = P.PainelER1(self.f, self.sinais.evento.emit)
            self.chat_painel.nav = self.nav
            lay = QtWidgets.QVBoxLayout(self.chat)
            lay.addWidget(self.chat_painel)
            t = QtCore.QTimer(self.chat)
            t.timeout.connect(lambda: self.chat.isVisible() and self.chat_painel.atualiza())
            t.start(300)
        self.chat.show()
        self.chat.raise_()
        self.chat.activateWindow()
        self.chat_painel.entrada.setFocus()

    def _atalhos(self):
        QtWidgets.QMessageBox.information(self, "Atalhos", "<table cellpadding='4'>"
            "<tr><td><b>Esc</b></td><td>PARAR o WLA e a navegação</td></tr><tr><td><b>Ctrl+T</b></td><td>janela de conversa com o ER-1</td></tr>"
            "<tr><td><b>Ctrl+R</b></td><td>reconectar</td></tr><tr><td><b>Ctrl+,</b></td><td>conexões</td></tr>"
            "<tr><td><b>F11</b></td><td>tela cheia</td></tr><tr><td><b>Ctrl+0</b></td><td>vista 3D padrão</td></tr>"
            "<tr><td><b>Ctrl+S</b></td><td>salvar imagem do 3D</td></tr>"
            "<tr><td colspan=2><br><b>No 3D</b>: arrastar = girar · roda = zoom · botão do meio = mover<br>"
            "câmera <i>livre</i>: clique na vista e use W A S D (andar), Q/E (subir/descer), Shift = rápido<br>"
            "duplo clique numa câmera: abrir grande</td></tr></table>")

    def _post(self, servico, rota, msg):
        host = "robo" if servico == "painel" else "pgx"
        self.f.post(self.f.url(host, servico) + rota, None,
                    lambda ok, r: self.sinais.evento.emit(msg if ok else f"falhou {servico}{rota}: {r}"))

    WLA_RUN, WLA_PASSO = "prometheus_v9", "1000"
    PGX_WLA = "~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla"

    def _ssh_pgx(self, nome, cmd):
        """09/11: roda um comando na PGX por ssh (chave do notebook), sem travar a tela; o resultado vai para Eventos."""
        import subprocess
        import threading

        def vai():
            self.sinais.evento.emit(f"{nome}: subindo na PGX…")
            try:
                r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", f"mrwlker@{self.f.cfg['pgx']}", cmd],
                                   capture_output=True, text=True, timeout=300)
                fim = (r.stdout.strip().splitlines() or [""])[-1][:160]
                self.sinais.evento.emit(f"{nome}: {'ok' if r.returncode == 0 else 'FALHOU'} {fim}")
            except Exception as e:  # noqa: BLE001
                self.sinais.evento.emit(f"{nome}: falhou ({e})")
        threading.Thread(target=vai, daemon=True).start()

    def _sobe_wla(self):
        if QtWidgets.QMessageBox.question(self, "WLA", f"Subir o servidor do WLA na PGX ({self.WLA_RUN}, passo "
                                          f"{self.WLA_PASSO})? Leva ~2 min para carregar.") != QtWidgets.QMessageBox.Yes:
            return
        self._ssh_pgx("WLA", f"RUN={self.WLA_RUN} bash {self.PGX_WLA}/sobe_wla_servidor_dex3.sh {self.WLA_PASSO}")

    def _sobe_er1(self):
        if QtWidgets.QMessageBox.question(self, "ER-1", "Subir o ER-1 e a cabine do ER-1 na PGX?") != QtWidgets.QMessageBox.Yes:
            return
        D = self.PGX_WLA
        self._ssh_pgx("ER-1", f"bash {D}/sobe_er1_pergunta.sh && (screen -ls | grep -q cabine_er1 || screen -dmS cabine_er1 "
                      f"bash -c 'cd ~/DEV/unifolm-wla && ~/miniforge3/envs/wla/bin/python -u {D}/cabine_er1.py 2>&1 | "
                      f"tee ~/cabine_er1.log; exec bash') && echo cabine no ar")

    def _mapa_janela(self):
        self.abas.setCurrentWidget(self.nav)

    def _slam(self, acao):
        textos = {"mapear": "Começar um mapa NOVO da Unitree? Ande com o robô pela sala (de preferência atrás dele).",
                  "salvar": "Terminar o mapeamento e salvar em /home/unitree/sala.pcd (substitui o anterior)?",
                  "localizar": "Ligar a localização no mapa salvo? O robô deve estar no ponto onde o mapa começou.",
                  "desligar": "Desligar o SLAM da Unitree?"}
        if QtWidgets.QMessageBox.question(self, "SLAM da Unitree", textos[acao]) != QtWidgets.QMessageBox.Yes:
            return
        import json as _j
        import threading
        import zmq
        pose = None
        if acao == "localizar" and getattr(self.f, "slam_bruto", None):
            p = self.f.slam_bruto
            if QtWidgets.QMessageBox.question(
                    self, "Localizar", f"Usar a última posição conhecida do robô ({p[0]:+.2f}, {p[1]:+.2f}) como chute?\n"
                    "Sim: o robô não saiu de onde estava (fim do mapeamento ou última localização).\n"
                    "Não: o robô está no ponto onde o mapa começou.") == QtWidgets.QMessageBox.Yes:
                pose = [float(v) for v in p]

        def vai():
            s_ = zmq.Context.instance().socket(zmq.REQ)
            s_.setsockopt(zmq.RCVTIMEO, 15000)
            s_.setsockopt(zmq.LINGER, 0)
            s_.connect(f"tcp://{self.f.cfg['robo']}:5573")
            try:
                s_.send_string(_j.dumps({"acao": acao, "caminho": "/home/unitree/sala.pcd", "pose": pose}))
                r = _j.loads(s_.recv())
                self.sinais.evento.emit(f"SLAM Unitree {acao}: {'ok' if r.get('ok') else 'FALHOU ' + str(r)}")
            except Exception as e:  # noqa: BLE001
                self.sinais.evento.emit(f"SLAM Unitree {acao}: sem resposta da ponte no robô ({e})")
            finally:
                s_.close()
        threading.Thread(target=vai, daemon=True).start()

    def _calibracao(self):
        import calibracao
        if getattr(self, "janela_calib", None) is None or not self.janela_calib.isVisible():
            self.janela_calib = calibracao.JanelaCalibracao(self.f.cfg["robo"], lambda t: self.sinais.evento.emit(t))
        self.janela_calib.show()
        self.janela_calib.raise_()

    def _parar_tudo(self):
        """PARAR (botão vermelho e Esc): o WLA E a navegação da Unitree."""
        self._post("cabine", "/parar", "PARAR enviado ao WLA")
        self.nav.nav_cmd("pausar")

    def _localiza_auto(self):
        """10/11: casa a varredura atual do lidar com o último mapa salvo (acha_pose.py) e manda a localização da
        Unitree começar dessa pose — não precisa voltar ao ponto onde o mapeamento começou."""
        pasta = Path("~/.local/state/prometheus_studio/mapas").expanduser()
        mapas = sorted(pasta.glob("mapa_unitree_*.npy"), key=lambda f: f.stat().st_mtime)
        if not mapas:
            QtWidgets.QMessageBox.information(self, "Localizar", "Ainda não tenho o mapa salvo aqui: localize uma vez a partir do "
                                              "ponto inicial (o mapa chega e fica guardado).")
            return
        if QtWidgets.QMessageBox.question(self, "Localizar", f"Achar a posição do robô em {mapas[-1].name}? O robô fica parado; "
                                          "leva uns 30 s.") != QtWidgets.QMessageBox.Yes:
            return
        import json as _j
        import threading
        import numpy as np
        import zmq
        import acha_pose

        def vai():
            try:
                self.sinais.evento.emit("localizar: procurando a posição no mapa…")
                r = acha_pose.acha(np.load(mapas[-1]), self.f.cfg["robo"])
                self.sinais.evento.emit(f"posição achada: ({r['x']:+.2f}, {r['y']:+.2f}) m, {r['yaw_graus']:.0f}°, encaixe {r['encaixe_%']:.0f}%")
                if r["encaixe_%"] < 60:
                    self.sinais.evento.emit("encaixe baixo: mapa errado ou lidar muito tapado — não localizei")
                    return
                s_ = zmq.Context.instance().socket(zmq.REQ)
                s_.setsockopt(zmq.RCVTIMEO, 20000)
                s_.setsockopt(zmq.LINGER, 0)
                s_.connect(f"tcp://{self.f.cfg['robo']}:5573")
                s_.send_string(_j.dumps({"acao": "localizar", "caminho": "/home/unitree/sala.pcd",
                                         "pose": [r["x"], r["y"], 0.0] + r["quat"]}))
                ok = _j.loads(s_.recv()).get("ok")
                s_.close()
                self.sinais.evento.emit("SLAM Unitree localizado ✔" if ok else "a Unitree recusou a pose (tente de novo)")
            except Exception as e:  # noqa: BLE001
                self.sinais.evento.emit(f"localizar: falhou ({e})")
        threading.Thread(target=vai, daemon=True).start()

    def _get_sala(self, rota):
        import threading
        import urllib.request

        def vai():
            try:
                r = urllib.request.urlopen(self.f.url("pgx", "sala") + rota, timeout=60).read().decode()[:200]
                self.sinais.evento.emit(f"mapa da sala {rota}: {r}")
            except Exception as e:  # noqa: BLE001
                self.sinais.evento.emit(f"mapa da sala {rota}: falhou ({e})")
        threading.Thread(target=vai, daemon=True).start()

    def _confirma_get(self, servico, rota, pergunta):
        self._confirma_get_url(self.f.url("pgx", servico) + rota, pergunta)

    def _confirma_get_url(self, url, pergunta):
        if QtWidgets.QMessageBox.question(self, "Confirmar", pergunta) == QtWidgets.QMessageBox.Yes:
            import threading
            import urllib.request

            def vai():
                try:
                    urllib.request.urlopen(url, timeout=5).read()
                    self.sinais.evento.emit(f"feito: {url}")
                except Exception as e:  # noqa: BLE001
                    self.sinais.evento.emit(f"falhou {url}: {e}")
            threading.Thread(target=vai, daemon=True).start()

    def _panico(self):
        if QtWidgets.QMessageBox.warning(self, "Pânico", "Amolecer e TRAVAR o robô agora?\n(o mesmo que o botão de pânico)",
                                         QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No) == QtWidgets.QMessageBox.Yes:
            self._post("painel", "/panico", "PÂNICO acionado")

    def _rearmar(self):
        if QtWidgets.QMessageBox.question(self, "Liberar o robô", "Liberar (rearmar) o robô?\nOs braços voltam a aceitar "
                                          "comandos. Confira que ele está seguro e o botão de pânico solto.") \
                == QtWidgets.QMessageBox.Yes:
            self._post("painel", "/rearmar", "robô liberado (rearme pedido ao init)")

    # as poses do painel do init (painel_diagnostico.py /pose_inicial?tipo=...)
    POSES = (("gravacao", "pose de gravação"), ("descanso", "pose de descanso (fria, punho fechado)"),
             ("inicial", "pose inicial"))

    def _pose_painel(self, tipo, nome):
        """12/11: o botão "assumir posição" do painel do init. O painel responde se foi ("indo") ou por que não."""
        if QtWidgets.QMessageBox.question(self, "Assumir posição", f"Levar os braços para a {nome}?\n"
                                          "Eles vão se mexer: confira que não há nada no caminho.") != QtWidgets.QMessageBox.Yes:
            return

        def resp(ok, r):
            msg = r
            try:
                msg = json.loads(r).get("msg", r)
            except Exception:  # noqa: BLE001
                pass
            self.sinais.evento.emit(f"{nome}: {msg}" if ok else f"{nome}: falhou ({r})")
        self.f.post(self.f.url("robo", "painel") + f"/pose_inicial?tipo={tipo}", None, resp)

    def _pinca(self):
        import pinca
        if getattr(self, "janela_pinca", None) is None or not self.janela_pinca.isVisible():
            self.janela_pinca = pinca.JanelaPinca(self.f.cfg["robo"], lambda t: self.sinais.evento.emit(t))
        self.janela_pinca.show()
        self.janela_pinca.raise_()

    def _cabeca(self):
        if getattr(self, "janela_cabeca", None) is None or not self.janela_cabeca.isVisible():
            self.janela_cabeca = P.JanelaCabeca(self.f, lambda t: self.sinais.evento.emit(t))
        self.janela_cabeca.show()
        self.janela_cabeca.raise_()

    def _conexoes(self):
        d = Conexoes(self.f.cfg, self)
        if d.exec_():
            try:
                novo = d.valores()
            except ValueError:
                QtWidgets.QMessageBox.warning(self, "Conexões", "As portas têm que ser números.")
                return
            for k, v in novo.items():
                self.cfgs.setValue(f"conexao/{k}", v)
            self._reconecta(novo)

    def _reconecta(self, cfg=None):
        self.eventos.adiciona("reconectando…" if not cfg else f"novas conexões: robô {cfg['robo']} · PGX {cfg['pgx']}")
        threading.Thread(target=self.f.reconfigura, args=(cfg,), daemon=True).start()
        self.anteriores, self.t_abriu = {}, time.time()

    def _preferencias(self):
        d = Preferencias(self.f.op, self.fps, self.vista.tam_pontos, self)
        if d.exec_():
            op, self.fps, pontos = d.valores()
            self.cfgs.setValue("opcoes/pontos", pontos)
            self.vista.tamanho_pontos(pontos)
            for k, v in op.items():
                self.cfgs.setValue(f"opcoes/{k}", v)
            self.cfgs.setValue("opcoes/fps", self.fps)
            self.f.op.update(op)
            self.t3.setInterval(int(1000 / self.fps))
            self.eventos.adiciona(f"preferências: {op}, {self.fps} quadros/s")

    def _atalho(self):
        ap = Path.home() / ".local" / "share" / "applications"
        ap.mkdir(parents=True, exist_ok=True)
        icone = PASTA_LOG / "prometheus_studio.png"
        self._icone().pixmap(128, 128).save(str(icone))
        (ap / "prometheus-studio.desktop").write_text(
            "[Desktop Entry]\nType=Application\nName=Prometheus Studio\nComment=G1 Prometheus: 3D, câmeras, tato, WLA, ER-1\n"
            f"Exec=bash {Path(__file__).resolve().parent / 'abre_studio.sh'}\nIcon={icone}\nTerminal=false\n"
            "Categories=Science;Robotics;\n")
        self.eventos.adiciona(f"atalho criado: {ap / 'prometheus-studio.desktop'}")
        QtWidgets.QMessageBox.information(self, "Atalho", "Pronto: procure \"Prometheus Studio\" no menu de aplicativos.")

    def _salva_arranjo(self):
        self.cfgs.setValue("janela/estado", self.saveState())
        self.statusBar().showMessage("arranjo dos painéis salvo", 3000)

    def _cabe_na_tela(self, r):
        tela = (QtWidgets.QApplication.screenAt(r.center()) if r.isValid() else None) or QtWidgets.QApplication.primaryScreen()
        a = tela.availableGeometry()
        if not r.isValid() or r.width() < 400 or r.height() < 300:
            r = QtCore.QRect(0, 0, int(a.width() * 0.8), int(a.height() * 0.8))
            r.moveCenter(a.center())
        r.setWidth(min(r.width(), a.width()))
        r.setHeight(min(r.height(), a.height()))
        r.moveLeft(max(a.left(), min(r.left(), a.right() - r.width() + 1)))
        r.moveTop(max(a.top(), min(r.top(), a.bottom() - r.height() + 1)))
        return r

    def _tela_cheia(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def _sobre(self):
        QtWidgets.QMessageBox.about(self, "Prometheus Studio",
                                    f"<b>Prometheus Studio</b> {VERSAO}<br>G1 + Dex3 · LCAD/UFES<br><br>"
                                    "Visualização e controle: mundo 3D, câmeras, tato, WLA, ER-1, odometria.<br>"
                                    "Lê direto do robô (ZMQ) e conversa com as cabines e o painel do init.")

    def closeEvent(self, e):
        import json as _j
        self.cfgs.setValue("janela/camadas", _j.dumps(self.vista.estado()))
        if self.chat is not None:
            self.chat.close()
        if getattr(self, "_janela_chat", None) is not None:   # 16/11: a conversa destacada fecha junto
            self._janela_chat.close()
        self.f.parar()
        self.cfgs.setValue("janela/estado", self.saveState())
        self.cfgs.setValue("janela/maximizada", self.isMaximized() or self.isFullScreen())
        self.cfgs.setValue("janela/retangulo", self.normalGeometry())
        super().closeEvent(e)


def main():
    prepara_log()
    LOG.info("Prometheus Studio %s abrindo", VERSAO)
    app = QtWidgets.QApplication(sys.argv)
    # 16/11: EMOJIS — o Qt 5 não usa a fonte de emoji como reserva das fontes do tema (apareciam quadrados no lugar de
    # 📍 🎤 🤖 📌 🎯...): cada família do tema ganha as reservas de emoji e de símbolos
    for fam in ("Inter", "Segoe UI", "Noto Sans", "Sans Serif", "sans-serif", "DejaVu Sans", "Monospace"):
        QtGui.QFont.insertSubstitutions(fam, ["Noto Color Emoji", "Noto Sans Symbols2", "Noto Sans Symbols", "DejaVu Sans"])
    # 09/11: um Studio só (dois abertos = a voz do ER-1 tocando duas vezes, o dobro de conexões no robô)
    trava = QtCore.QLockFile(str(Path("~/.local/state/prometheus_studio/studio.lock").expanduser()))
    trava.setStaleLockTime(0)
    if not trava.tryLock(100) and not os.environ.get("STUDIO_FOTO"):
        QtWidgets.QMessageBox.information(None, "Prometheus Studio", "O Prometheus Studio já está aberto.")
        return
    import signal
    signal.signal(signal.SIGINT, lambda *_: app.quit())     # Ctrl+C fecha (salvando o arranjo)
    respira = QtCore.QTimer()
    respira.timeout.connect(lambda: None)                    # deixa o Python ver o sinal de vez em quando
    respira.start(300)
    app.setApplicationName("Prometheus Studio")
    app.setStyle("Fusion")
    app.setStyleSheet(TEMA)
    w = Studio()
    w.showMaximized() if w._abre_maximizada else w.show()
    if os.environ.get("STUDIO_ABA"):    # 15/11: abre numa aba do centro (0 mundo 3D, 1 mapa 2D, 2 conversa)
        w.abas.setCurrentIndex(int(os.environ["STUDIO_ABA"]))
    if os.environ.get("STUDIO_FOTO"):   # teste: salva um print da janela e fecha
        QtCore.QTimer.singleShot(int(os.environ.get("STUDIO_FOTO_MS", "15000")),
                                 lambda: (w.grab().save(os.environ["STUDIO_FOTO"]), app.quit()))
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
