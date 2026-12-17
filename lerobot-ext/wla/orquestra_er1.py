"""ORQUESTRADOR POR SEGUNDO (16/11/2026): o ER-1 dá ao WLA uma ORDEM no formato do treino do v13
("Move the right hand left toward the white mug." / "Close the fingers to grasp the white mug." / "Carry it up toward
the coffee dripper."), olhando a câmera da cabeça + o punho direito AGORA — em vez da frase fixa do passo.

Usado pelo roda_wla_real.py --orquestra er1 (ER-1 v3, 3 perguntas) ou --orquestra v4 (ER-1 v4 treinado para dar a
ordem inteira numa pergunta só; o servidor do ER-1 precisa estar com o adaptador v4). Perguntas pelo servidor do ER-1
(er1_pergunta.py, :8098), que pega as câmeras sozinho. Mesmo formato e regras do replay (treino/replay_ordens_er1.py).
"""
import json
import threading
import time
import urllib.parse
import urllib.request

P_ALVO = ("You see a G1 humanoid robot's head camera (image 1) and its right wrist camera (image 2). "
          "Overall task: \"{tarefa}\". The right hand is {estado}. {pergunta} Answer with a short noun phrase only "
          "(e.g. \"the white mug\", \"the X mark\", \"the coffee dripper\", \"the rest pose\").")
Q_LIVRE = "Which object or place should the right hand go to now?"
Q_SEGURA = "Where should it carry what it holds?"
P_DIR = ("You see a G1 humanoid robot's head camera (image 1) and its right wrist camera (image 2). "
         "The right hand must reach {alvo}. In which direction should the right hand move during the next second? "
         "Robot frame: forward = away from the robot, left = the robot's left (image left in the head camera), up. "
         "Answer with one or two words from: forward, back, left, right, up, down; or \"none\" if it is already there.")
P_FECHA = ("You see a G1 humanoid robot's head camera (image 1) and its right wrist camera (image 2). "
           "Is the right hand already around {alvo}, close enough to close the fingers and grasp it now? "
           "Answer only yes or no.")
P_V4 = ("You are the high-level controller of a G1 humanoid robot. Image 1 is its head camera NOW, image 2 is its "
        "right wrist camera NOW. Task: \"{tarefa}\". The right hand is {estado}.\n"
        "Give the low-level policy ONE short order for the next second, in this format: \"Move the right hand "
        "<directions> toward <target>.\" / \"Carry it <directions> toward <target>.\" / \"Close the fingers to grasp "
        "<object>.\" / \"Open the fingers to release it at <place>.\" / \"Hold still near <target>.\" / "
        "\"Hold it still.\" Directions: one or two of forward, back, left, right, up, down (robot frame).")
PALAVRAS = ("forward", "back", "left", "right", "up", "down")
CAMS = "head_stereo_left,wrist_right"


def ordem(alvo, dirs, fecha, segura):
    alvo = alvo.strip().strip('".,').strip() or "the object"
    if not alvo.lower().startswith(("the ", "a ", "an ")):
        alvo = "the " + alvo
    if fecha and not segura:
        return f"Close the fingers to grasp {alvo}."
    if not dirs:
        return "Hold it still." if segura else f"Hold still near {alvo}."
    if "rest pose" in alvo:
        return f"Move the right hand {dirs} back to the rest pose."
    return f"Carry it {dirs} toward {alvo}." if segura else f"Move the right hand {dirs} toward {alvo}."


def dirs_de(txt):
    t = txt.lower()
    return " and ".join([w for w in PALAVRAS if f" {w}" in f" {t}" or t.startswith(w)][:2])


class Orquestrador:
    """Thread: enquanto houver tarefa, pergunta ao ER-1 e guarda a ordem mais recente (com tudo o que ele respondeu).
    tarefa_fn() -> frase da cabine (ou ""); garra_fn() -> garra direita (5.4 aberta, ~3.8 segurando, <2.5 fechada vazia);
    trava_gpu = o lock do executor (as perguntas não disputam a GPU com a consulta do WLA)."""

    def __init__(self, url, modo, tarefa_fn, garra_fn, trava_gpu, lora=1, validade_s=6.0, mao_fn=None, z_fechar_cm=15.0):
        self.url, self.modo, self.tarefa_fn, self.garra_fn = url.rstrip("/"), modo, tarefa_fn, garra_fn
        self.mao_fn, self.z_fechar = mao_fn, z_fechar_cm   # mão direita (x, y, z) em m da pélvis
        self.gpu, self.lora, self.validade = trava_gpu, lora, validade_s
        self.atual = None          # {"ordem", "tarefa", "t", "alvo", "direcao", "fechar", "ms", ...}
        self.erro = None
        self._hist = []            # (t, xyz) da mão direita, para ver se ela PAROU (modo eventos)
        self._bloq_fechar = 0.0    # até quando não pergunta "fechar?" (depois de fechar no vazio)
        self._th = threading.Thread(target=self._laco_eventos if modo == "eventos" else self._laco,
                                    daemon=True, name="orquestra")
        self._th.start()

    def _pergunta(self, q, maxt):
        u = f"{self.url}/pergunta?" + urllib.parse.urlencode(
            {"q": q, "livre": 1, "max": maxt, "lora": self.lora, "cam": CAMS})
        with self.gpu:
            r = json.loads(urllib.request.urlopen(u, timeout=10).read())
        if r.get("erro"):
            raise RuntimeError(r["erro"])
        return (r.get("cru") or r.get("resposta") or "").strip().split("\n")[0].strip()

    def _uma(self, tarefa):
        t0 = time.time()
        # 16/11 (robô): a garra no meio do caminho (abrindo/fechando, ex. 3.57) era lida como "segurando": só vale
        # quando ESTÁVEL (duas leituras a 0.4 s com diferença < 0.15)
        g1 = self.garra_fn()
        time.sleep(0.4)
        g = self.garra_fn()
        estavel = abs(g - g1) < 0.15
        segura = estavel and 2.5 < g < 4.5   # fechada NO OBJETO; < 2.5 = fechou no vazio (mão vazia)
        vazia_fechada = estavel and g <= 2.5
        mao = self.mao_fn() if self.mao_fn else None
        z = None if mao is None else float(mao[2]) * 100
        # 16/11 (robô): o ER-1 mandou fechar com a mão na pose inicial (z 37 cm): FECHAR só com a mão baixa, perto da
        # mesa (a caneca é pegada a ~5 cm); acima disso nem pergunta (uma pergunta a menos, ordem mais rápida)
        pode_fechar = z is None or z < self.z_fechar
        estado = "holding something" if segura else "empty"
        if self.modo == "v4":
            txt = self._pergunta(P_V4.format(tarefa=tarefa, estado=estado), 24)
            info = {"resposta": txt}
            if txt.startswith("Close") and not pode_fechar:
                txt = "Move the right hand down toward the white mug."   # portão da altura
        else:
            alvo = self._pergunta(P_ALVO.format(tarefa=tarefa, estado=estado,
                                                pergunta=Q_SEGURA if segura else Q_LIVRE), 12)
            alvo = alvo.strip('".,').lower().replace("the x", "the X")
            r_dir = self._pergunta(P_DIR.format(alvo=alvo or "the object"), 8)
            r_fecha = "" if (segura or not pode_fechar) else self._pergunta(P_FECHA.format(alvo=alvo or "the object"), 4)
            txt = ordem(alvo, dirs_de(r_dir), r_fecha.lower().startswith("yes"), segura)
            info = {"alvo": alvo, "direcao": r_dir, "fechar": r_fecha}
        if vazia_fechada and not txt.startswith("Close"):
            txt = "Open the fingers."   # fechou no vazio: abre antes de seguir (formato do treino)
        return dict(info, ordem=txt, tarefa=tarefa, garra=round(g, 2), segura=segura,
                    mao_z_cm=None if z is None else round(z, 1), t=time.time(),
                    ms=int((time.time() - t0) * 1000))

    def _laco(self):
        while True:
            tarefa = self.tarefa_fn()
            if not tarefa:
                self.atual = None
                time.sleep(0.2)
                continue
            try:
                o = self._uma(tarefa)
                if self.tarefa_fn() == tarefa:     # a tarefa não mudou enquanto ele pensava
                    self.atual = o
                    print(f"\n🧭 ER-1 ordena: {o['ordem']!r} ({o['ms']} ms, garra {o['garra']}, mão z {o['mao_z_cm']} cm)",
                          flush=True)
                self.erro = None
            except Exception as e:  # noqa: BLE001
                if str(e) != str(self.erro):
                    print(f"\n⚠️  orquestrador: {e}", flush=True)
                self.erro = e
                time.sleep(1.0)

    # ---------- MODO EVENTOS (16/11, depois do 1º teste no robô) ----------
    # O ER-1 a cada segundo era lento (3 perguntas, 2,5-4 s, disputando a GPU com o WLA), trocava esquerda/direita a
    # cada ordem e mandava fechar no vazio sem parar. Aqui o WLA segue a FRASE DO PASSO (aproxima bem sozinho) e o ER-1
    # só entra quando a mão PAROU (< 2,5 cm em 3 s), com UMA pergunta: perto da mesa "dá para fechar?", senão "para
    # onde?". A ordem dele vale poucos segundos e volta à frase. Fechou no vazio -> "Open the fingers." e 8 s sem
    # perguntar fechar de novo. Segurando, segue a frase (levantar/levar o WLA já faz).
    def _alvo_da_tarefa(self, tarefa):
        t = tarefa.lower()
        return ("the coffee dripper" if ("dripper" in t or "strainer" in t) else "the X mark" if " x" in t
                else "the white mug")

    def _parada(self, agora):
        self._hist = [(t, p) for t, p in self._hist if agora - t < 4.0]   # janela de ~3-4 s (laço de ~0,8 s)
        if not self._hist or agora - self._hist[0][0] < 2.5:
            return False
        import numpy as np
        P = np.array([p for _, p in self._hist])
        return float(np.linalg.norm(P.max(0) - P.min(0))) * 100 < 2.5

    def _laco_eventos(self):
        while True:
            time.sleep(0.5)
            tarefa = self.tarefa_fn()
            if not tarefa:
                self.atual, self._hist = None, []
                continue
            try:
                agora = time.time()
                mao = self.mao_fn() if self.mao_fn else None
                if mao is not None:
                    self._hist.append((agora, [float(v) for v in mao]))
                o = self.atual
                if o and o["tarefa"] == tarefa and agora - o["t"] < o.get("vale", 3.0):
                    continue                       # ainda vale a ordem anterior
                g1 = self.garra_fn()
                time.sleep(0.3)
                g = self.garra_fn()
                estavel = abs(g - g1) < 0.15
                z = None if mao is None else float(mao[2]) * 100   # float: o float32 quebrava o JSON do gravador
                alvo = self._alvo_da_tarefa(tarefa)
                info, txt, vale = {}, None, 3.0
                if estavel and g <= 2.5:           # fechou no vazio
                    txt, vale = "Open the fingers.", 2.0
                    self._bloq_fechar = agora + 8.0
                elif estavel and 2.5 < g < 4.5:    # segurando: a frase do passo
                    pass
                elif self._parada(agora):
                    t0 = time.time()
                    if z is not None and z < self.z_fechar and agora > self._bloq_fechar:
                        r = self._pergunta(P_FECHA.format(alvo=alvo), 4)
                        info = {"fechar": r}
                        if r.lower().startswith("yes"):
                            txt, vale = f"Close the fingers to grasp {alvo}.", 3.0
                    if txt is None:
                        r = self._pergunta(P_DIR.format(alvo=alvo), 8)
                        info["direcao"] = r
                        d = dirs_de(r)
                        if d:
                            txt, vale = f"Move the right hand {d} toward {alvo}.", 2.5
                    info["ms"] = int((time.time() - t0) * 1000)
                    self._hist = []                # a próxima intervenção espera a mão parar de novo
                if txt and self.tarefa_fn() == tarefa:
                    self.atual = dict(info, ordem=txt, tarefa=tarefa, garra=round(float(g), 2), vale=vale, t=time.time(),
                                      mao_z_cm=None if z is None else round(z, 1), fonte="er1")
                    print(f"\n🧭 ER-1 intervém: {txt!r} ({info.get('ms', 0)} ms, garra {g:.2f}, mão z "
                          f"{'?' if z is None else f'{z:.1f}'} cm) — vale {vale:.0f} s", flush=True)
                self.erro = None
            except Exception as e:  # noqa: BLE001
                if str(e) != str(self.erro):
                    print(f"\n⚠️  orquestrador: {e}", flush=True)
                self.erro = e
                time.sleep(1.0)

    def instrucao(self, tarefa):
        """A ordem vigente para esta tarefa (ou None: sem ordem nova/válida — o executor SEGURA, não usa a frase).
        Modo eventos: sem intervenção vigente, a FRASE DO PASSO (nunca segura esperando o ER-1)."""
        o = self.atual
        if self.modo == "eventos":
            if o and o["tarefa"] == tarefa and time.time() - o["t"] < o.get("vale", 3.0):
                return o
            return {"ordem": tarefa, "tarefa": tarefa, "fonte": "frase"}
        if o and o["tarefa"] == tarefa and time.time() - o["t"] < self.validade:
            return o
        return None
