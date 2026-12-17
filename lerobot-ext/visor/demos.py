"""Aba DEMONSTRAÇÕES do Prometheus Studio (13/11/2026): as gravações do óculos (assistente_ar.py --modo gravar).
À esquerda a lista (duração, o que já foi processado); à direita o player "o robô te imita" (vídeo + profundidade |
G1 do URDF fazendo a ação convertida | o que o ER-1 disse daquele segundo). "Processar" roda o processa_gravacao_ar.py
em segundo plano (sem travar o app)."""
import json
from pathlib import Path

from PyQt5 import QtCore, QtWidgets

from imita_gravacao import Imita

GRAV = Path.home() / "assistente_ar" / "gravacoes"
WLA = Path(__file__).resolve().parent.parent / "wla"
PY = Path.home() / "miniconda3/envs/prometheus-vla/bin/python"


class PainelDemos(QtWidgets.QWidget):
    def __init__(self, evento=print):
        super().__init__()
        self.evento = evento
        self.lista = QtWidgets.QListWidget()
        self.lista.setMinimumWidth(260)
        self.lista.setMaximumWidth(340)
        self.lista.currentItemChanged.connect(self._escolhe)
        bt_at = QtWidgets.QPushButton("↻ atualizar")
        bt_at.clicked.connect(self.atualiza_lista)
        self.bt_proc = QtWidgets.QPushButton("⚙ processar (ação do robô)")
        self.bt_proc.setToolTip("converte as mãos em ação do robô e o vídeo em 30 fps (segundo plano, ~30 s)")
        self.bt_proc.clicked.connect(self._processa)
        self.estado = QtWidgets.QLabel()
        self.estado.setWordWrap(True)
        self.estado.setObjectName("sutil")
        esq = QtWidgets.QVBoxLayout()
        esq.addWidget(QtWidgets.QLabel("gravações do óculos"))
        esq.addWidget(self.lista, 1)
        esq.addWidget(bt_at)
        esq.addWidget(self.bt_proc)
        esq.addWidget(self.estado)
        self.player = Imita()
        lay = QtWidgets.QHBoxLayout(self)
        lay.addLayout(esq)
        lay.addWidget(self.player, 1)
        self.proc = None
        self.atualiza_lista()

    def atualiza_lista(self):
        atual = self.lista.currentItem().data(QtCore.Qt.UserRole) if self.lista.currentItem() else None
        self.lista.clear()
        for d in sorted(GRAV.glob("*/"), reverse=True):
            try:
                m = json.loads((d / "meta.json").read_text())
            except Exception:  # noqa: BLE001
                continue
            dur = m.get("t_fim", m["t0"]) - m["t0"]
            if dur < 3:                                   # toque duplo no botão: não lista
                continue
            marcas = ("🤖" if (d / "robo.npz").exists() else "·") + ("🌊" if (d / "head_depth_30fps.mp4").exists() else "") + \
                     ("🏷️" if (d / "rotulos_er1.jsonl").exists() else "")
            it = QtWidgets.QListWidgetItem(f"{d.name[:8]} {d.name[9:11]}:{d.name[11:13]}  ·  {dur:.0f} s  {marcas}")
            it.setData(QtCore.Qt.UserRole, str(d))
            it.setToolTip("🤖 ação do robô · 🌊 profundidade · 🏷️ rótulos do ER-1")
            self.lista.addItem(it)
            if str(d) == atual:
                self.lista.setCurrentItem(it)
        self.estado.setText("🤖 ação do robô · 🌊 profundidade · 🏷️ rótulos do ER-1")

    def _escolhe(self, it, _ant=None):
        if it is None:
            return
        d = Path(it.data(QtCore.Qt.UserRole))
        if not (d / "robo.npz").exists() or not (d / "video_30fps.mp4").exists():
            self.estado.setText(f"{d.name}: ainda não processada — clique em ⚙ processar")
            return
        self.player.carrega(d)
        self.estado.setText(f"{d.name}: tocando (espaço pausa, ← → quadro a quadro)")

    def _processa(self):
        it = self.lista.currentItem()
        if it is None or self.proc is not None:
            return
        d = it.data(QtCore.Qt.UserRole)
        self.proc = QtCore.QProcess(self)
        self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.proc.readyRead.connect(lambda: self.estado.setText(
            bytes(self.proc.readAll()).decode(errors="ignore").strip().splitlines()[-1][:120]))
        self.proc.finished.connect(lambda *_: self._fim(d))
        self.proc.start(str(PY), [str(WLA / "processa_gravacao_ar.py"), d, "--sem-er1", "--sem-fala"])
        self.bt_proc.setEnabled(False)
        self.evento(f"demonstração: processando {Path(d).name}")

    def _fim(self, d):
        self.proc = None
        self.bt_proc.setEnabled(True)
        self.evento(f"demonstração: {Path(d).name} processada")
        self.atualiza_lista()
        if self.lista.currentItem():
            self._escolhe(self.lista.currentItem())
