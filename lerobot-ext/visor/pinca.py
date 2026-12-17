"""CALIBRAÇÃO DA PINÇA da Dex3 (12/11/2026) — a posição que a mão faz quando o GATILHO do controle do VR é apertado.

Antes a pinça estava fixa no código da teleoperação (teleop/xr_g1_arm.py: PINCA_ESQ / PINCA_DIR, calculada pelo URDF
em 04-05/11). Aqui dá para ajustar cada junta olhando a mão de verdade e SALVAR; a teleoperação lê o arquivo ao
começar (se não existir, usa os valores antigos):

    ~/.config/LCAD/pinca_dex3.json   {"left": [7 rad], "right": [7 rad], "aperto": 1.4}

Ordem das juntas (a do SDK, nas duas mãos): [polegar 0 (giro), polegar 1, polegar 2, outro dedo 0, outro dedo 1,
dedo da pinça 0, dedo da pinça 1]. O gatilho leva a mão de ABERTA (0) até a pinça (1); `aperto` multiplica o
fechamento (polegar 1-2 e o dedo da pinça) porque os dedos são "mola" (kp 0,3) e param antes do ângulo pedido.

"Mandar para a mão" publica na ponte do robô (porta 6003, a mesma da teleoperação) a 20 Hz, com os MESMOS ganhos da
teleoperação (kp 0,8 no giro do polegar, 0,3 no resto, kd 0,1): o que se vê aqui é o que o gatilho vai fazer.
NÃO use com a teleoperação/gravação rodando (os dois mandariam comandos para a mesma mão).
"""
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import zmq
from PyQt5 import QtCore, QtWidgets

ARQ = Path("~/.config/LCAD/pinca_dex3.json").expanduser()
NOMES = ["polegar 0 (giro)", "polegar 1", "polegar 2", "outro dedo 0", "outro dedo 1", "dedo da pinça 0", "dedo da pinça 1"]
# os valores de 04-05/11 (teleop/xr_g1_arm.py) e os limites físicos de cada junta (URDF g1_body29_hand14)
PADRAO = {"left": [-0.294, 0.337, 0.896, 0.0, 0.0, -0.961, -1.022],
          "right": [0.248, -0.365, -1.109, 0.0, 0.0, 1.003, 1.079], "aperto": 1.4}
LIM = {"left": ([-1.047, -0.724, 0.0, -1.571, -1.745, -1.571, -1.745], [1.047, 1.047, 1.745, 0.0, 0.0, 0.0, 0.0]),
       "right": ([-1.047, -1.047, -1.745, 0.0, 0.0, 0.0, 0.0], [1.047, 0.724, 0.0, 1.571, 1.745, 1.571, 1.745])}
APERTA = np.array([False, True, True, False, False, True, True])   # quem o `aperto` multiplica
TOPICO = {"left": "rt/dex3/left/cmd", "right": "rt/dex3/right/cmd"}
KP, KD = [0.8, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3], 0.1
PT = {"left": "esquerda", "right": "direita"}


def carrega():
    """A pinça salva (ou a padrão). Usada também pela teleoperação."""
    cfg = {"left": list(PADRAO["left"]), "right": list(PADRAO["right"]), "aperto": PADRAO["aperto"]}
    try:
        d = json.loads(ARQ.read_text())
        for l in ("left", "right"):
            if len(d.get(l, [])) == 7:
                cfg[l] = [float(x) for x in d[l]]
        cfg["aperto"] = float(d.get("aperto", cfg["aperto"]))
    except Exception:  # noqa: BLE001
        pass
    return cfg


def alvo(pose, aperto, gatilho, lado):
    """O que a teleoperação manda para a mão com o gatilho em `gatilho` (0..1), sem o grip: a mesma conta de lá."""
    q = np.array(pose, float) * np.where(APERTA, aperto, 1.0) * float(gatilho)
    return np.clip(q, *LIM[lado])


class JanelaPinca(QtWidgets.QWidget):
    def __init__(self, robo, avisa=print, parent=None):
        super().__init__(parent)
        self.robo, self.avisa = robo, avisa
        self.setWindowTitle("Calibrar a pinça da Dex3 (gatilho do VR)")
        self.setWindowFlag(QtCore.Qt.Window, True)
        self.resize(760, 640)
        self.cfg = carrega()
        self.sock = None
        self.ctrl = {}   # lado -> lista de (slider, caixa)
        raiz = QtWidgets.QVBoxLayout(self)
        aviso = QtWidgets.QLabel(
            "A posição que a mão faz com o GATILHO do VR todo apertado. Ajuste cada junta olhando a mão do robô, "
            "até as pontas do polegar e do dedo se encontrarem. <b>Feche a teleoperação/gravação antes</b> de ligar "
            "\"mandar para a mão\". A teleoperação lê o que for salvo aqui quando começar.")
        aviso.setWordWrap(True)
        raiz.addWidget(aviso)
        self.abas = QtWidgets.QTabWidget()
        raiz.addWidget(self.abas, 1)
        for lado in ("right", "left"):
            w = QtWidgets.QWidget()
            g = QtWidgets.QGridLayout(w)
            g.addWidget(QtWidgets.QLabel("<b>junta</b>"), 0, 0)
            g.addWidget(QtWidgets.QLabel("<b>ângulo na pinça (rad)</b>"), 0, 1, 1, 2)
            g.addWidget(QtWidgets.QLabel("<b>medido agora</b>"), 0, 3)
            self.ctrl[lado] = []
            for i, nome in enumerate(NOMES):
                lo, hi = LIM[lado][0][i], LIM[lado][1][i]
                s = QtWidgets.QSlider(QtCore.Qt.Horizontal)
                s.setRange(int(round(lo * 1000)), int(round(hi * 1000)))
                c = QtWidgets.QDoubleSpinBox()
                c.setRange(lo, hi)
                c.setDecimals(3)
                c.setSingleStep(0.01)
                med = QtWidgets.QLabel("—")
                s.valueChanged.connect(lambda v, c=c: (c.blockSignals(True), c.setValue(v / 1000.0), c.blockSignals(False)))
                c.valueChanged.connect(lambda v, s=s: (s.blockSignals(True), s.setValue(int(round(v * 1000))), s.blockSignals(False)))
                g.addWidget(QtWidgets.QLabel(nome), i + 1, 0)
                g.addWidget(s, i + 1, 1)
                g.addWidget(c, i + 1, 2)
                g.addWidget(med, i + 1, 3)
                self.ctrl[lado].append((s, c, med))
            g.setColumnStretch(1, 1)
            linha = QtWidgets.QHBoxLayout()
            for txt, fn in (("Copiar a posição MEDIDA da mão", lambda _=False, l=lado: self._copia_medida(l)),
                            ("Voltar ao padrão (04/11)", lambda _=False, l=lado: self._poe(l, PADRAO[l]))):
                b = QtWidgets.QPushButton(txt)
                b.clicked.connect(fn)
                linha.addWidget(b)
            linha.addStretch(1)
            g.addLayout(linha, len(NOMES) + 1, 0, 1, 4)
            g.setRowStretch(len(NOMES) + 2, 1)
            self.abas.addTab(w, f"Mão {PT[lado]}")
            self._poe(lado, self.cfg[lado])
        # aperto + gatilho de teste
        f = QtWidgets.QFormLayout()
        self.aperto = QtWidgets.QDoubleSpinBox()
        self.aperto.setRange(1.0, 2.2)
        self.aperto.setSingleStep(0.05)
        self.aperto.setDecimals(2)
        self.aperto.setValue(self.cfg["aperto"])
        self.aperto.setToolTip("Quanto fecha ALÉM do ponto de encontro das pontas (os dedos são mola e param antes): "
                               "1,0 = só encosta; não fechou -> suba; apertou demais -> desça.")
        f.addRow("Aperto (x o fechamento):", self.aperto)
        self.gatilho = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.gatilho.setRange(0, 100)
        self.gatilho.setValue(100)   # 12/11: começa em 100% — com 0% a mão fica ABERTA e parecia que nada era mandado
        self.gat_txt = QtWidgets.QLabel("100%")
        lg = QtWidgets.QHBoxLayout()
        lg.addWidget(self.gatilho, 1)
        lg.addWidget(self.gat_txt)
        self.gatilho.valueChanged.connect(lambda v: self.gat_txt.setText(f"{v}%"))
        f.addRow("Gatilho de teste (0 = mão aberta, 100% = pinça):", lg)
        raiz.addLayout(f)
        self.vivo = QtWidgets.QCheckBox("Mandar para a mão do robô (a da aba aberta), ao vivo")
        self.vivo.toggled.connect(self._liga)
        raiz.addWidget(self.vivo)
        self.estado = QtWidgets.QLabel("")
        self.estado.setWordWrap(True)
        raiz.addWidget(self.estado)
        bs = QtWidgets.QHBoxLayout()
        for txt, fn in (("Abrir a mão", lambda: self.gatilho.setValue(0)), ("Fazer a pinça", lambda: self.gatilho.setValue(100)),
                        ("Salvar", self._salva), ("Fechar", self.close)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            bs.addWidget(b)
        raiz.addLayout(bs)
        self.t_envia = QtCore.QTimer(self)
        self.t_envia.timeout.connect(self._envia)
        self.t_le = QtCore.QTimer(self)
        self.t_le.timeout.connect(self._le)
        self.t_le.start(400)
        self._diz()

    # ── valores ──
    def _lado(self):
        return "right" if self.abas.currentIndex() == 0 else "left"

    def _poe(self, lado, q):
        for (s, c, _), v in zip(self.ctrl[lado], q):
            c.setValue(float(np.clip(v, c.minimum(), c.maximum())))

    def _pose(self, lado):
        return [c.value() for _, c, _ in self.ctrl[lado]]

    def _diz(self, extra=""):
        onde = f"salvo em {ARQ}" if ARQ.exists() else "ainda não salvo (a teleoperação usa o padrão de 04/11)"
        self.estado.setText(f"{onde}. {extra}")

    # ── robô ──
    def _medida(self, lado):
        e = json.loads(urllib.request.urlopen(f"http://{self.robo}:8095/estado.json", timeout=1.5).read())
        return [float(j["q"]) for j in (e.get(f"mao_{lado}") or {}).get("juntas", [])]

    def _le(self):
        if not self.isVisible():
            return
        try:
            for lado in ("right", "left"):
                q = self._medida(lado)
                for (_, _, med), v in zip(self.ctrl[lado], q):
                    med.setText(f"{v:+.3f}")
        except Exception:  # noqa: BLE001
            for lado in self.ctrl:
                for _, _, med in self.ctrl[lado]:
                    med.setText("—")

    def _copia_medida(self, lado):
        try:
            q = self._medida(lado)
            if len(q) != 7:
                raise RuntimeError("o painel do init não mandou as 7 juntas da mão")
            self._poe(lado, q)
            self._diz(f"copiei a posição medida da mão {PT[lado]} (confira e ajuste; depois Salvar).")
        except Exception as e:  # noqa: BLE001
            self._diz(f"não consegui ler a mão: {e}")

    def _liga(self, sim):
        if sim:
            if QtWidgets.QMessageBox.question(
                    self, "Mandar para a mão", "A mão do robô vai se mexer com os controles desta janela.\n"
                    "A teleoperação/gravação está FECHADA e não há nada preso nos dedos?") != QtWidgets.QMessageBox.Yes:
                self.vivo.blockSignals(True)
                self.vivo.setChecked(False)
                self.vivo.blockSignals(False)
                return
            self.sock = zmq.Context.instance().socket(zmq.PUSH)
            self.sock.setsockopt(zmq.LINGER, 0)
            self.sock.setsockopt(zmq.SNDHWM, 2)
            self.sock.connect(f"tcp://{self.robo}:6003")
            self._t_liga = time.time()   # entra devagar: 1,5 s da mão aberta até a posição dos controles
            self.t_envia.start(50)
            self.avisa("pinça: mandando comandos para a mão (calibração)")
        else:
            self.t_envia.stop()
            if self.sock is not None:
                self.sock.close()
                self.sock = None
            self.avisa("pinça: parei de mandar comandos para a mão")
            self._diz("Parei de mandar (a mão fica onde está; a teleoperação assume quando começar).")

    def _envia(self):
        if self.sock is None:
            return
        lado = self._lado()
        rampa = min(1.0, (time.time() - getattr(self, "_t_liga", 0.0)) / 1.5)
        g = self.gatilho.value() / 100.0
        q = alvo(self._pose(lado), self.aperto.value(), g * rampa, lado)
        self._n_env = getattr(self, "_n_env", 0) + 1
        if self._n_env % 10 == 0:
            self.estado.setText(f"● mandando para a mão {PT[lado]} · gatilho {int(g * 100)}%"
                                + (" (0% = mão ABERTA: suba o gatilho de teste para ver a pinça)" if g < 0.02 else "")
                                + " · pedido: " + " ".join(f"{v:+.2f}" for v in q)
                                + " · a coluna \"medido agora\" mostra onde os dedos chegaram")
        mc = [{"mode": (k & 0x0F) | (0x01 << 4), "q": float(q[k]), "dq": 0.0, "kp": KP[k], "kd": KD, "tau": 0.0} for k in range(7)]
        try:
            self.sock.send(json.dumps({"topic": TOPICO[lado], "data": {"motor_cmd": mc}}).encode(), zmq.NOBLOCK)
        except zmq.Again:
            pass

    def _salva(self):
        d = {"left": [round(v, 4) for v in self._pose("left")], "right": [round(v, 4) for v in self._pose("right")],
             "aperto": round(self.aperto.value(), 3), "ordem": NOMES, "salvo": time.strftime("%Y-%m-%d %H:%M:%S")}
        ARQ.parent.mkdir(parents=True, exist_ok=True)
        if ARQ.exists():
            ARQ.with_suffix(f".json.bak-{time.strftime('%Y%m%d-%H%M')}").write_text(ARQ.read_text())
        ARQ.write_text(json.dumps(d, indent=1, ensure_ascii=False))
        self.avisa(f"pinça salva em {ARQ} (vale na próxima teleoperação)")
        self._diz("Salvo. Vale na PRÓXIMA vez que a teleoperação/gravação começar.")

    def closeEvent(self, ev):
        if self.vivo.isChecked():
            self.vivo.setChecked(False)
        super().closeEvent(ev)
