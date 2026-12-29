"""O WLA no lugar do roteiro: observação da simulação -> servidor_wla_dex3.py -> alvos das juntas. A simulação espera a
resposta (o teste mede o que o modelo aprendeu, sem o atraso da rede)."""
import sys
from pathlib import Path
import numpy as np
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI / "treino"), str(AQUI.parent / "lerobot-ext/wla"), str(AQUI.parent / "third_party/unifolm-wla/model_server/tools")]
import msgpack_numpy
from fk_g1 import BRACO, FK, NOMES
from frases_sim import FRASES
from websockets.sync.client import connect

# fig6d: polegar1, polegar2, indicador0, indicador1, médio0, médio1 (0 aberto, 1 no limite); mesma conta do conversor e do robô
FECHA = {"D": np.array([0, -.92, -1.74, 1.57, 1.74, 1.57, 1.74])}; FECHA["E"] = -FECHA["D"]      # ordem do T.JUNTAS (polegar, indicador, médio) nos dois lados
HZ = 30
# O fig6d do WLA não tem o giro do polegar. No pote o roteiro sempre pinça com ele girado: aqui é regra fixa da tarefa.
GIRO_POLEGAR = {"abrir a tampa do pote de café": -1., "fechar a tampa do pote de café": -1.}
DURA = {"pegar a caneca": 13, "colocar a caneca no coador": 17, "pegar a caneca do coador": 14, "colocar a caneca na bancada": 14, "pegar a chaleira": 13,
        "derramar a chaleira no coador": 16, "colocar a chaleira na base": 17, "abrir a tampa do pote de café": 19, "fechar a tampa do pote de café": 21}      # ~1,5x a demonstração


class Cliente:
    def __init__(self, url):
        self.p = msgpack_numpy.Packer(); self.ws = connect(url, max_size=None, compression=None, open_timeout=20); self.meta = msgpack_numpy.unpackb(self.ws.recv())

    def acao(self, obs):
        self.ws.send(self.p.pack({"type": "get_action", "obs": obs})); r = self.ws.recv()
        if isinstance(r, str):
            raise RuntimeError(r[:500])
        return {k: np.asarray(v)[0] for k, v in msgpack_numpy.unpackb(r).items()}


def R_rpy(v):
    (a, b, c), (d, e, f) = np.cos(v), np.sin(v)
    return np.array([[b * c, d * e * c - a * f, a * e * c + d * f], [b * f, d * e * f + a * c, a * e * f - d * c], [-e, d * b, a * b]])


class Politica:
    """Uma tarefa com o WLA. passo() devolve False quando acabou (tempo, ou a tarefa já feita e o braço em casa)."""
    def __init__(self, cliente, E, nome, le_obs, refaz=15, adianta=1):
        self.cl, self.E, self.nome, self.le, self.refaz, self.ad = cliente, E, nome, le_obs, refaz, adianta
        self.fk = FK(); self.n = 0; self.ch = None; self.frase = FRASES[nome.replace(" ", "_")]; self.casa = {l: E.q[l][:7].copy() for l in "DE"}; self.saiu = False; E.fase = "wla"; self.ms = []

    def observa(self):
        q, cor, prof = self.le(); q29 = np.array([q[j] for j in NOMES]); self.q29 = q29
        barra = lambda im: np.pad(np.ascontiguousarray(im)[..., ::-1], ((60, 60), (0, 0), (0, 0)))      # RGB 640x360 -> BGR 640x480, como no treino
        o = {"observation.images.cam_left_high": np.ascontiguousarray(barra(cor)), "observation.images.head_depth": np.ascontiguousarray(barra(prof)),
             "observation.state.left_ee_6d": self.fk.ee9(q29, "left"), "observation.state.right_ee_6d": self.fk.ee9(q29, "right"),
             "observation.state.lower_body": q29[:15].astype(np.float32), "instruction": self.frase}
        for l, lado in (("left", "E"), ("right", "D")):
            o[f"observation.state.{l}_gripper"] = np.zeros(1, np.float32); m = np.array([q[j] for j in self.JUNTAS[lado][7:]]); o[f"observation.state.{l}_fig6d"] = np.clip(m[1:] / FECHA[lado][1:], 0, 1).astype(np.float32)
        return o

    def passo(self):
        E = self.E
        if self.n % self.refaz == 0:
            import time
            t = time.time(); self.ch = self.cl.acao(self.observa()); self.ms.append((time.time() - t) * 1000); self.k0 = self.n
        k = min(self.n - self.k0 + self.ad, len(self.ch["action.left_ee_rpy"]) - 1); self.n += 1
        q = self.q29.copy(); q[BRACO["left"]], q[BRACO["right"]] = E.q["E"][:7], E.q["D"][:7]; q[12] = float(self.ch["action.lower_body"][k, 12]); E.c = q[12]
        for l, lado in (("left", "E"), ("right", "D")):
            v = self.ch[f"action.{l}_ee_rpy"][k]; velho = E.q[lado]; q, e, _ = self.fk.ik(q, l, R_rpy(v[3:6]), v[:3], iters=10, peso_rot=.3, q_repouso=q.copy(), peso_repouso=.003); E.erro = max(E.erro, e * 1000)
            b = velho[:7] + np.clip(q[BRACO[l]] - velho[:7], -.17, .17); m = np.r_[0, np.clip(self.ch[f"action.{l}_fig6d"][k], 0, 1)] * FECHA[lado]      # 5 rad/s; as demonstrações ficam quase sempre abaixo
            if lado == "E" and self.nome in GIRO_POLEGAR:
                m[0] = GIRO_POLEGAR[self.nome] * min(1, self.n / 45)
            E.q[lado] = np.r_[b, m]
        longe = max(np.abs(E.q[l][:7] - self.INI[l]).max() for l in "DE"); self.saiu |= longe > .5
        fim = self.n >= DURA[self.nome] * HZ or self.saiu and longe < .12 and self.n > 5 * HZ and not self.nome.startswith(("pegar", "derramar"))
        return not fim
