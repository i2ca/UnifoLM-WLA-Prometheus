"""O WLA no lugar do roteiro: observação da simulação -> servidor_wla_dex3.py -> alvos das juntas. A simulação espera a
resposta (o teste mede o que o modelo aprendeu, sem o atraso da rede)."""
import os
import sys
from pathlib import Path
import numpy as np
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI / "wla"), str(AQUI / "treino"), str(AQUI.parent / "lerobot-ext/wla"), str(AQUI.parent / "third_party/unifolm-wla/model_server/tools")]
import msgpack_numpy
from fk_g1 import BRACO, FK, NOMES, rotvec
from frases_sim import FRASES
from websockets.sync.client import connect

# fig6d: polegar1, polegar2, indicador0, indicador1, médio0, médio1 (0 aberto, 1 no limite); mesma conta do conversor e do robô
FECHA = {"D": np.array([0, -.92, -1.74, 1.57, 1.74, 1.57, 1.74])}; FECHA["E"] = -FECHA["D"]      # ordem do T.JUNTAS (polegar, indicador, médio) nos dois lados
HZ = 30
# O fig6d do WLA não tem o giro do polegar. No pote o roteiro sempre pinça com ele girado: aqui é regra fixa da tarefa.
GIRO_POLEGAR = {"abrir a tampa do pote de café": -1., "fechar a tampa do pote de café": -1.}
DURA = {"fazer o café": 150, "pegar a caneca": 13, "colocar a caneca no coador": 17, "pegar a caneca do coador": 14, "colocar a caneca na bancada": 14, "pegar a chaleira": 13,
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



def ik_livre(fk, q, lado, R, p, amort, nulo, j=None, valor=0., iters=8):
    """IK do braço para o chat (30/12), sem troca brusca de postura: antes a mão chegava certa mas passava 31 cm fora do caminho, em cima da colher.
    Junta que bate no limite sai da conta; a folga puxa para a postura `nulo`; o passo por quadro é cortado por igual e a posição vem antes da inclinação.
    j = junta travada em `valor` (fora da conta). amort: 0,001 na direita, 0,01 na esquerda, que tem uma junta a menos."""
    q = q.copy(); idx = np.array(BRACO[lado]); lo, hi = fk.lo[idx] + .02, fk.hi[idx] - .02; W = np.array([1, 1, 1, .04, .04, .04]); base = np.ones(7, bool)
    if j is not None: q[j] = valor; base[list(idx).index(j)] = False
    q0, livre = q[idx].copy(), base.copy()
    for k in range(iters):
        Rm, pm, J = fk.pose_jac(q, lado); e = W * np.r_[p - pm, rotvec(R @ Rm.T)]
        if k and np.linalg.norm(e[:3]) < 5e-4 and np.linalg.norm(e[3:]) < 2e-4: break
        A = (W[:, None] * J[:, idx]) * livre; dq = np.linalg.solve(A.T @ A + amort * np.eye(7), A.T @ e)
        if k == 0: Ap = J[:3, idx] * livre; dq = dq + (np.eye(7) - np.linalg.solve(Ap.T @ Ap + 1e-4 * np.eye(7), Ap.T) @ Ap) @ np.where(livre, np.clip(nulo - q[idx], -.01, .01), 0)
        z = q[idx] + dq * livre; fora = livre & ((z < lo) | (z > hi)); q[idx[livre]] = np.clip(z, lo, hi)[livre]; livre &= ~fora
    d = q[idx] - q0; q[idx] = q0 + d * min(1, .1 / max(abs(d).max(), 1e-9))
    for _ in range(3):
        _, pm, J = fk.pose_jac(q, lado); Ap = J[:3, idx] * base; z = np.clip(q[idx] + Ap.T @ np.linalg.solve(Ap @ Ap.T + 1e-4 * np.eye(3), p - pm), lo, hi); q[idx[base]] = z[base]
    q[idx] = q0 + np.clip(q[idx] - q0, -.17, .17); return q, float(np.linalg.norm(p - fk.pose(q, lado)[1])), 0.


class Politica:
    """Uma tarefa com o WLA. passo() devolve False quando acabou (tempo, ou a tarefa já feita e o braço em casa)."""
    def __init__(self, cliente, E, nome, le_obs, refaz=15, adianta=1, tempo=1.0, tato=None):
        self.cl, self.E, self.nome, self.le, self.refaz, self.ad = cliente, E, nome, le_obs, refaz, adianta
        self.tempo = tempo; self.tato = tato; self.fk = FK(); self.j20 = float(os.environ["LW_J20"]) if os.environ.get("LW_J20") else None; self.n = 0; self.ch = None; self.sombra = {}; self.rot = False; self.frase = FRASES[nome.replace(" ", "_")]; self.casa = {l: E.q[l][:7].copy() for l in "DE"}; self.saiu = False; E.fase = "wla"; self.ms = []

    def _livre(self, q, l, R, p):
        """ik_livre com saída de emergência: alvo fora do alcance estica o braço até o limite e ele fica torcido, sem voltar (30/12). Aí uma "sombra" parte da
        postura natural, anda um passo por quadro e, quando chega no alvo, o braço vai até ela devagar."""
        casa = self.casa["E" if l == "left" else "D"]; k = (.01, casa, 20, self.j20) if l == "left" else (.001, casa); idx = BRACO[l]
        torto = lambda x: np.degrees(np.linalg.norm(rotvec(R @ self.fk.pose(x, l)[0].T)))
        z, e, _ = ik_livre(self.fk, q, l, R, p, *k)
        if e <= .01 and torto(z) <= 15: self.sombra[l] = None; return z, e
        s = self.sombra.get(l)
        if s is None: s = q.copy(); s[idx] = casa
        s[12] = q[12]; s, es, _ = ik_livre(self.fk, s, l, R, p, *k); self.sombra[l] = s
        if es < .005 and torto(s) < 8: z = q.copy(); z[idx] = q[idx] + np.clip(s[idx] - q[idx], -.05, .05); e = float(np.linalg.norm(p - self.fk.pose(z, l)[1]))
        return z, e

    def observa(self):
        q, cor, prof = self.le(); q29 = np.array([q[j] for j in NOMES]); self.q29 = q29
        barra = lambda im: np.pad(np.ascontiguousarray(im)[..., ::-1], ((60, 60), (0, 0), (0, 0)))      # RGB 640x360 -> BGR 640x480, como no treino
        o = {"observation.images.cam_left_high": np.ascontiguousarray(barra(cor)), "observation.images.head_depth": np.ascontiguousarray(barra(prof)),
             "observation.state.left_ee_6d": self.fk.ee9(q29, "left"), "observation.state.right_ee_6d": self.fk.ee9(q29, "right"),
             "observation.state.lower_body": q29[:15].astype(np.float32), "instruction": self.frase}
        if self.tato is not None:
            k = self.tato(); o["observation.state.left_pressure"], o["observation.state.right_pressure"] = k[:9], k[9:]
        for l, lado in (("left", "E"), ("right", "D")):
            o[f"observation.state.{l}_gripper"] = np.zeros(1, np.float32); m = np.array([q[j] for j in self.JUNTAS[lado][7:]]); o[f"observation.state.{l}_fig6d"] = np.clip(m[1:] / FECHA[lado][1:], 0, 1).astype(np.float32)
        return o

    def passo(self):
        E = self.E; self.gemini = (self.cl.meta or {}).get("env") == "gemini"      # servidor_gemini.py: relógio da simulação, consulta a 6 Hz e fim quando ele conclui
        if self.n % (5 if self.gemini else self.refaz) == 0:
            import time
            t = time.time(); o = self.observa(); o.update({"novo": self.n == 0, "t_sim": self.n / HZ, "roteiro_fim": self.rot == "fim"} if self.gemini else {}); self.ch = self.cl.acao(o); self.ms.append((time.time() - t) * 1000); self.k0 = self.n
        rot = int(self.ch["roteiro"]) if "roteiro" in self.ch else 0      # servidor_gemini.py: a mão esquerda abre/fecha o pote com o movimento pronto do dataset
        if rot and not self.rot: import tarefas as T; self.rot = True; self.tentou = 1; self.volta = E.lado; E.comeca((None, T.abrir_pote, T.fechar_pote)[rot], "E")
        if self.rot and self.rot != "fim":
            if type(E).passo(E): self.n += 1; E.fase = "roteiro"; return True
            if rot == 1 and self.tentou < 2 and np.linalg.norm((E.pose("tampa")[0] - E.pose("pote")[0])[:2]) < .06:      # a tampa ficou no pote (2 em 49): tenta mais uma vez
                import tarefas as T; self.tentou += 1; E.comeca(T.abrir_pote, "E"); self.n += 1; return True
            E.lado = self.volta; self.rot = "fim"; self.k0 = self.n
        if not rot: self.rot = False
        k = min(self.n - self.k0 + self.ad, len(self.ch["action.left_ee_rpy"]) - 1); self.n += 1
        q = self.q29.copy(); q[BRACO["left"]], q[BRACO["right"]] = E.q["E"][:7], E.q["D"][:7]; q[12] = float(self.ch["action.lower_body"][k, 12]); E.c = q[12]
        for l, lado in (("left", "E"), ("right", "D")):
            v = self.ch[f"action.{l}_ee_rpy"][k]; velho = E.q[lado]; 
            if self.j20 is not None: q, e = self._livre(q, l, R_rpy(v[3:6]), v[:3])
            else: q, e, _ = self.fk.ik(q, l, R_rpy(v[3:6]), v[:3], iters=10, peso_rot=.3, q_repouso=q.copy(), peso_repouso=.003)
            E.erro = max(E.erro, e * 1000)
            if l == "left" and "esq_parada" in self.ch and bool(self.ch["esq_parada"]): continue      # sem ordem para ela: segura as juntas (seguir a pose medida fazia a mão derivar 4 cm)
            b = velho[:7] + np.clip(q[BRACO[l]] - velho[:7], -.17, .17); m = np.r_[0, np.clip(self.ch[f"action.{l}_fig6d"][k], 0, 1)] * FECHA[lado]      # 5 rad/s; as demonstrações ficam quase sempre abaixo
            if self.gemini and (lado == "D" or self.j20 is not None): s = 1 if lado == "D" else -1; m[1] = s * .6 + (FECHA[lado][1] - s * .6) * np.clip(self.ch[f"action.{l}_fig6d"][k][0], 0, 1)      # aberta = polegar para trás, como nas demonstrações: reto ele empurrava a chaleira
            if lado == "E" and self.nome in GIRO_POLEGAR:
                m[0] = GIRO_POLEGAR[self.nome] * min(1, self.n / 45)
            E.q[lado] = np.r_[b, m]
        longe = max(np.abs(E.q[l][:7] - self.INI[l]).max() for l in "DE"); self.saiu |= longe > .5
        fim = self.n >= DURA[self.nome] * self.tempo * HZ or self.saiu and longe < .12 and self.n > 5 * HZ and not self.nome.startswith(("pegar", "derramar"))
        if self.gemini: fim = self.n >= DURA[self.nome] * self.tempo * HZ or bool(self.ch["fim"])
        return not fim
