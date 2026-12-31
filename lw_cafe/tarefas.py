"""As 9 tarefas do café: sorteio, movimento e nota. Não depende do Isaac: o gera_dataset.py entrega as poses e executa.
Tudo no frame do robô (chão z=0, x frente, y esquerda). Cada tarefa é um gerador: a cada `yield` ela relê onde o objeto
está DE VERDADE, então corrige escorregão e folga da mão. O braço esquerdo é o direito espelhado em y."""
import os
import os
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
if (AQUI / "libs").exists():
    sys.path.append(str(AQUI / "libs"))      # mujoco (só cinemática) fora do ambiente do Isaac
import mujoco
import numpy as np
from lugares import TAMPO

XML = AQUI / "g1_cinematica.xml"      # G1+Dex3 sem malhas, só para a cinemática
JEITO2 = os.environ.get("LW_JEITO") == "2"      # cozinhas 4+: robô 13,5 cm mais alto (bancada na altura relativa da mesa real), tronco vira mais na chaleira, alça da caneca para a esquerda, tato
COLHER = os.environ.get("LW_SUPORTE") == "1"      # 29/12: colher em pé num suporte fixo (faz_suporte.py), cabo para cima
R_PE = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0.]]); GIRO = {"scoop": R_PE} if COLHER else {}      # cabo (+x da colher) para cima, boca da concha para a esquerda
PELVIS, HZ = (.910 if JEITO2 else .775) + float(os.environ.get("LW_ALTO", 0)), 30      # LW_ALTO: m; + = mesa mais baixa para o robô, muda a cada abertura do gerador
_B = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
_M = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
JUNTAS = {l: [f"{n}_{x}_joint" for x in _B] + [f"{n}_hand_{x}_joint" for x in _M] for l, n in (("D", "right"), ("E", "left"))}
ESPELHO = np.array([1, -1, -1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, -1.])     # junta direita -> esquerda
INI = {"D": np.array([-.882, -.546, -.311, -.127, .339, .639, -.023]), "E": np.array([-.916, .710, .559, -.318, -.096, 1.028, -.911])}
INI_ALTO = INI
if JEITO2:      # postura média do 1o quadro do cafe3_03, sem levantar as mãos
    INI = {"D": np.array([-.409, -.270, -.280, .183, .181, -.196, .099]), "E": np.array([-.295, .261, .632, -.247, -.055, .205, -.923])}
if COLHER: INI = {**INI, "E": np.array([-.43, .575, .843, .229, -.051, .483, -.84])}      # mão esquerda 9 cm mais para fora: ela cobria o cabo da colher na câmera
J20 = float(os.environ["LW_J20"]) if os.environ.get("LW_J20") else None      # rad: pulso esquerdo (left_wrist_pitch) travado como no robô; nas gravações cafe3 ele fica parado em 0,205 mesmo com comando 0,33
if J20 is not None: INI = {**INI, "E": np.r_[INI["E"][:5], J20, INI["E"][6:]]}
ABERTA, MAO_CANECA, MAO_ALCA = np.zeros(7), np.array([0, -.95, -1.0, .5, 1.0, .5, 1.0]), np.array([0, -.8, -1.3, 1.2, 1.5, 1.2, 1.5])
POLEGAR_TRAS = np.array([0, .6, 0, 0, 0, 0, 0])
PINCA_ABERTA, PINCA = np.array([-1., .5, -1.4, 1.35, 0, 0, 0]), np.array([-.9, .02, -1.13, 1.57, .72, 0, 0])      # polegar contra o indicador: o pino de 26 mm passaria entre os dois dedos
PINCA_FROUXA = np.array([-.92, .13, -1.19, 1.29, .57, 0, 0])      # onde os dedos param no pino: sem força
SOLTA = np.array([0, .3, -1.2, .5, 1.3, .5, 1.3]), np.array([0, .6, -.6, .2, .5, .2, .5]), POLEGAR_TRAS
SOLTA_COPO = np.array([0, .16, -.94, .44, .97, .40, .97]), np.array([0, .42, -.6, .15, .5, .12, .5]), POLEGAR_TRAS      # tira a força parado e só então abre os dois lados juntos
#      SOLTA abre pela base dos dedos, ainda dobrados: a ponta não empurra o objeto


def Rz(g): c, s = np.cos(g), np.sin(g); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def Ry(g): c, s = np.cos(g), np.sin(g); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def guinada(R): return np.arctan2(R[1, 0], R[0, 0])
def tombo(R): return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


LADO = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.]])                 # dedos para a direita, abraçando a alça
PALMA, ALCA, BICO = np.array([.120, .055, 0]), np.array([.127, 0, .150]), np.array([-.086, 0, .205])   # caneca na mão; alça e bico na chaleira
CENTRO_COPO, ENCAIXE, BORDA = np.array([.012, 0, 0]), np.array([.011, 0, 0]), .214   # ENCAIXE: caneca encostada na haste do coador
NULO, NULO_AGUA = INI_ALTO["D"] + [0, -1.4, .9, 0, 0, 0, 0], np.array([-2.13, -0.8, 0.96, 0.63, -0.16, 1.33, 0.64])      # para onde o cotovelo tende
NULO_POTE, NULO_VAGA = np.array([-1.23, -.67, .65, .63, -.41, -.21, .30]), np.array([-.35, -1.27, .27, .01, -.24, -.39, .08])
PINO, PONTA = np.array([0, 0, .018]), np.array([.106, .0935, .021])     # pino da tampa; ponto da pinça na mão


# ---------------------------------------------------------------- cinemática
class Braco:
    """IK do braço direito (o esquerdo usa o mesmo, espelhado)."""
    def __init__(self):
        m = self.m = mujoco.MjModel.from_xml_path(str(XML)); self.d = mujoco.MjData(m); self.b = m.body("right_wrist_yaw_link").id
        J = [m.joint(n) for n in JUNTAS["D"][:7]]; self.qa = [j.qposadr[0] for j in J]; self.da = [j.dofadr[0] for j in J]
        self.lim = np.array([j.range for j in J]); self.w = m.joint("waist_yaw_joint").qposadr[0]
        self.d.qpos[:] = 0; self.d.qpos[3] = 1; self.pel = m.body("pelvis").id

    def fk(self, q, c):
        d = self.d; d.qpos[self.w] = c; d.qpos[self.qa] = q; mujoco.mj_kinematics(self.m, d); mujoco.mj_comPos(self.m, d)
        return d.xpos[self.b] - d.xpos[self.pel] + (0, 0, PELVIS), d.xmat[self.b].reshape(3, 3).copy()

    fixa = None      # valor da junta 5 (wrist_pitch) quando ela está travada: o cálculo não conta com ela

    def ik(self, p, R, q, c, nulo, n=8):
        if self.fixa is not None: q, nulo = np.r_[q[:5], self.fixa, q[6:]], np.r_[nulo[:5], self.fixa, nulo[6:]]
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(n):
            x, Rb = self.fk(q, c); E = R @ Rb.T; w = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / 2
            mujoco.mj_jacBody(self.m, self.d, jp, jr, self.b); A = np.r_[jp[:, self.da], .3 * jr[:, self.da]]
            if self.fixa is not None: A[:, 5] = 0
            P = np.linalg.solve(A.T @ A + 4e-4 * np.eye(7), A.T); dq = P @ np.r_[p - x, .3 * w] + .03 * (np.eye(7) - P @ A) @ (nulo - q)
            q = np.clip(q + np.clip(dq, -.15, .15), self.lim[:, 0] + .02, self.lim[:, 1] - .02)
        x, _ = self.fk(q, c); return q, np.linalg.norm(p - x) * 1000


def mistura(R0, R1, s):
    q0, q1, M = np.zeros(4), np.zeros(4), np.zeros(9)
    mujoco.mju_mat2Quat(q0, R0.ravel()); mujoco.mju_mat2Quat(q1, R1.ravel()); q1 = q1 if q0 @ q1 > 0 else -q1
    q = q0 + (q1 - q0) * s; q /= np.linalg.norm(q); mujoco.mju_quat2Mat(M, q); return M.reshape(3, 3)


EY = np.diag([1., -1, 1])


class Executor:
    """Segue as fases de uma tarefa num robô. le(o) -> (p, R) real do objeto no frame do robô."""
    def __init__(self, le, rng):
        self.le_, self.rng, self.k = le, rng, Braco(); self.zera()

    def zera(self):
        self.q = {l: np.r_[INI[l] + self.rng.uniform(-.03, .03, 7), ABERTA] for l in "DE"}; self.c = 0.0; self.lado = "D"; self.g = None; self.erro = 0

    # -- o que as tarefas usam
    def pose(self, o):
        p, R = self.le_(o); return (EY @ p, EY @ R @ EY) if self.lado == "E" else (p, R)

    def punho(self):
        return self.k.fk(self._qd()[:7], self._c_real(self._c()))

    medido = None      # quem simula põe aqui uma função -> ({"D": 7 juntas, "E": 7 juntas}, cintura) medidas

    def punho_real(self):
        if not self.medido:
            return self.punho()
        q, c = self.medido(); return self.k.fk(q["D"], c) if self.lado == "D" else self.k.fk(q["E"] * ESPELHO[:7], -c)

    def leva(self, o, p, R):
        """Pose do punho que põe o objeto (preso na mão como está agora) em p, R."""
        (pw, Rw), (po, Ro) = self.punho_real(), self.pose(o); return p + R @ Ro.T @ (pw - po), R @ Ro.T @ Rw

    # -- execução
    def _qd(self): return self.q["D"] if self.lado == "D" else self.q["E"] * ESPELHO
    def _c(self): return self.c if self.lado == "D" else -self.c

    def _c_real(self, c):      # o tronco para uns 2 graus antes do pedido: no fim da virada o braço compensa pelo ângulo medido
        if not JEITO2 or self.medido is None: return c
        m = self.medido()[1]; m = m if self.lado == "D" else -m; return c + float(np.clip(m - c, -.06, .06))

    def comeca(self, tarefa, lado):
        self.lado = lado; self.k.fixa = J20 if lado == "E" else None; self.g = tarefa(self); self.nulo = (NULO if JEITO2 else NULO_AGUA) if tarefa is derramar else NULO_POTE if lado == "E" else NULO; self.erro = 0; self.i = self.n = 0; self.fase = ""; return self

    def passo(self):
        """Um quadro. Devolve False quando a tarefa acabou."""
        if self.i >= self.n:
            f = next(self.g, None)
            if f is None:
                return False
            q = self._qd(); self.f = f; self.i, self.n = 0, max(1, round(f["t"] * self.ritmo * HZ)); self.a = (*self.punho(), q.copy(), self._c()); self.fase = f.get("nome", self.fase)
        self.i += 1; s = self.i / self.n; s = s * s * (3 - 2 * s); f = self.f; p, R, q0, c0 = self.a
        c = c0 + (f.get("c", c0) - c0) * s; m0 = q0[7:]; mao = m0 + (np.asarray(f.get("mao", m0)) - m0) * min(1, s * 1.0)
        if "q" in f:
            q = q0[:7] + (f["q"] - q0[:7]) * s
        else:
            p1, R1 = f.get("p", p), f.get("R", R); q, e = self.k.ik(p + (p1 - p) * s, mistura(R, R1, s), self._qd()[:7], self._c_real(c), self.nulo); self.erro = max(self.erro, e)
        q = np.r_[q, mao]
        if self.lado == "D":
            self.q["D"], self.c = q, c
        else:
            self.q["E"], self.c = q * ESPELHO, -c
        return True

    ritmo = 1.0


def casa(E, t=1.5, mao=ABERTA):
    q = INI["D"] if E.lado == "D" else INI["E"] * ESPELHO[:7]
    return dict(t=t, q=q + E.rng.uniform(-.03, .03, 7), mao=mao, c=0., nome="voltar")


# ---------------------------------------------------------------- tarefas
def centro_copo(E): p, R = E.pose("copo"); return p + R @ CENTRO_COPO


def _giro_mao(c):      # mais para a frente quando a caneca está à direita (varredura de alcance de 29/12)
    return np.radians(np.interp(c[1], (-.10, .02), (0, 8)) if JEITO2 else np.interp(c[1], (-.185, -.10), (24, 35)))


def _cintura(c): return 0. if JEITO2 else float(np.interp(c[1], (-.13, -.02), (-.15, 0)))


def _pega_copo(E, sobe):
    c = centro_copo(E); H = Rz(_giro_mao(c)) @ Ry(np.radians(15 if JEITO2 else 5)); g = np.array([c[0], c[1], c[2] + .062]) - H @ PALMA; r = lambda x=0, y=0, z=0: g + H @ (x, y, 0) + (0, 0, z)
    yield dict(t=1.5, p=r(-.11, -.02, .12), R=H, mao=ABERTA, c=_cintura(c), nome="aproximar"); yield dict(t=1.0, p=r(-.11, -.02, .01))
    yield dict(t=1.2, p=r(0, -.02)); yield dict(t=.5, p=r()); yield dict(t=.8, p=r(), mao=MAO_CANECA, nome="fechar a mão"); yield dict(t=.4)
    yield from sobe(r)


def pegar_caneca(E):
    def sobe(r):
        yield dict(t=.3); yield dict(t=1.7, p=r(-.02, 0, .13), nome="levantar"); yield dict(t=.5)
    yield from _pega_copo(E, sobe)


SAIDA = np.array([-.75, -.8, 0])      # para trás e para a direita: só para trás o cotovelo encostava na bancada


def pegar_do_coador(E):
    def sobe(r):      # sai reto para trás antes de subir: a ponta do cone fica dentro da caneca
        x = SAIDA; p = r()
        yield dict(t=.6, p=p + (0, 0, .034), nome="tirar do coador"); yield dict(t=1.3, p=p + x * .10 + (0, 0, .036)); yield dict(t=1.0, p=p + x * .11 + (0, -.05, .13), nome="levantar"); yield dict(t=.5)
    yield from _pega_copo(E, sobe)


CABO, MAO_CHEIA = np.array([.097, 0, .0255]), np.array([0, -.92, -1.74, 1.57, 1.74, 1.57, 1.74])      # meio do cabo na colher; mão toda fechada: o cabo tem só 13 x 2 mm


PEGA_COLHER = (.105, .029)      # onde o cabo fica na mão
VARIA_COLHER = None      # ensaio: lista de (x, y) por tentativa


def pegar_colher(E):
    p, Rc = E.pose("scoop"); c = p + Rc @ CABO; H = np.eye(3); v = PEGA_COLHER
    if VARIA_COLHER: v = VARIA_COLHER[E.ident % len(VARIA_COLHER)]; print("VARIA_COLHER", E.ident, v, flush=True)
    g = c - H @ (*v, 0); r = lambda x=0, y=0, z=0: g + H @ (x, y, 0) + (0, 0, z)
    yield dict(t=1.8, p=r(0, -.10, .09), R=H, mao=POLEGAR_TRAS, nome="aproximar"); yield dict(t=1.0, p=r(0, -.10)); yield dict(t=1.3, p=r(0, -.02)); yield dict(t=.6, p=r())
    yield dict(t=1.0, mao=MAO_CHEIA, nome="fechar a mão"); yield dict(t=.8); yield dict(t=1.8, p=r(0, 0, .14), nome="levantar"); yield dict(t=1.0)


def _abre_mao(passos=SOLTA):
    for m, t in zip(passos, (.6, .5, .3)):
        yield dict(t=t, mao=m, nome="soltar")


def _solta_copo(E):
    yield dict(t=.4, p=E.punho()[0] - (0, 0, .004)); yield from _abre_mao(SOLTA_COPO); p, R = E.punho(); r = lambda x, y, z=0: p + R @ (x, y, 0) + (0, 0, z)
    yield dict(t=.4, p=r(0, -.02), nome="afastar"); yield dict(t=1.1, p=r(-.11, -.02, .01)); yield dict(t=.5, p=r(-.12, -.02, .07)); yield casa(E, 1.6)


def _copo_em(E, c, dz):      # caneca em pé, girada junto com a mão até o ângulo bom daquele lugar
    R = Rz(guinada(E.pose("copo")[1]) + _giro_mao(c) - guinada(E.punho_real()[1])); p, Rw = E.leva("copo", np.array([c[0], c[1], TAMPO + dz]) - R @ CENTRO_COPO, R); return dict(p=p, R=Rw, c=_cintura(c))


def por_no_coador(E):
    a, R = E.pose("coador"); c = a + R @ ENCAIXE; v = np.array([-1., -.45, 0]) * .10
    yield dict(t=1.8, **_copo_em(E, c + v, .07), nome="levar ao coador"); yield dict(t=.6, **_copo_em(E, c + v, .036))
    yield dict(t=1.6, **_copo_em(E, c, .036), nome="encaixar"); yield dict(t=.4, **_copo_em(E, c, .036)); yield dict(t=.9, **_copo_em(E, c, .003))
    yield from _solta_copo(E)


def por_na_bancada(E):
    c = E.destino
    yield dict(t=1.8, **_copo_em(E, c, .07), nome="levar ao lugar"); yield dict(t=.4, **_copo_em(E, c, .05)); yield dict(t=1.1, **_copo_em(E, c, .002), nome="apoiar")
    yield from _solta_copo(E)


CINT = -.75 if JEITO2 else -.43


def _recuo(E, t):      # mão para trás com o tronco de frente: virando direto, os dedos varriam a chaleira
    p, R = E.k.fk(INI["D"], 0); return dict(t=t, p=p + (-.13, .03, .04), R=R, c=0., mao=POLEGAR_TRAS)


def pegar_chaleira(E):
    if JEITO2: yield dict(**_recuo(E, .9), nome="aproximar")
    p, Rk = E.pose("chaleira"); R = Rz(guinada(Rk) - np.pi) @ LADO; g = p + Rk @ ALCA - R @ (.105, .042, 0); r = lambda x, y, z: g + Rz(guinada(Rk) - np.pi) @ (x, y, z)
    yield dict(t=1.9, p=r(-.09, .06, .15), R=R, mao=POLEGAR_TRAS, c=CINT, nome="aproximar"); yield dict(t=1.2, p=r(-.08, .01, 0)); yield dict(t=1.1, p=g)
    yield dict(t=1.0, mao=MAO_ALCA, nome="fechar a mão"); yield dict(t=.2 if JEITO2 else .4); yield dict(t=1.5, p=r(0, .02, .12), nome="levantar"); yield dict(t=.5)


def _bico(E, b, ang, recuo, alto, gui):
    d = Rz(gui) @ (1, 0, 0); R = Rz(gui) @ Ry(np.radians(ang)) @ Rz(np.pi); bico = np.array([b[0], b[1], TAMPO + BORDA + alto - (.015 if JEITO2 else 0)]) - d * recuo      # mais baixo: na cozinha 5 a mão batia na prateleira
    p, Rw = E.leva("chaleira", bico - R @ BICO, R); return dict(p=p, R=Rw)


def derramar(E):
    b = E.pose("coador")[0]; g = np.radians(E.guinada_agua)
    yield dict(t=2.2, **_bico(E, b, 0, .17, .10, g), c=0., nome="levar ao coador"); yield dict(t=1.2, **_bico(E, b, 32, .03, .075, g), c=0. if JEITO2 else .2, nome="inclinar")
    yield dict(t=1.3, **_bico(E, b, 52, .006, .055, g)); yield dict(t=.5, **_bico(E, b, 52, .006, .055, g), nome="derramar"); yield dict(t=2.2, **_bico(E, b, 56, .0, .055, g))
    yield dict(t=1.2, **_bico(E, b, 30, .03, .08, g), nome="endireitar"); yield dict(t=1.2, **_bico(E, b, 0, .17, .10, g)); yield dict(t=.3)


def por_na_base(E):
    b = E.pose("base_eletrica")[0]; R = Rz(E.guinada_chaleira); em = lambda z: dict(zip("pR", E.leva("chaleira", b + (0, 0, .016 + z), R)))
    yield dict(t=2.4, **em(.12), c=CINT, nome="levar à base"); yield dict(t=.8, **em(.05)); yield dict(t=1.0, **em(.012), nome="apoiar"); yield dict(t=.6, **em(.001)); yield dict(t=.5, p=E.punho()[0] - (0, 0, .008))      # o peso passa para a base
    p, Rw = E.punho(); r = lambda x, y, z: p + Rz(E.guinada_chaleira - np.pi) @ (x, y, z)
    yield from _abre_mao(); yield dict(t=1.0, p=r(-.08, .01, 0), nome="afastar"); yield dict(t=.9, p=r(-.09, .06, .15))
    if JEITO2: yield _recuo(E, 1.6)
    yield casa(E, 1. if JEITO2 else 1.8)


def _mao_tampa(E):
    a = np.radians(E.giro_pinca); x = np.array([np.cos(a), np.sin(a), 0]); return np.c_[x, (0, 0, -1), np.cross(x, (0, 0, -1))]      # palma para baixo


def _pega_tampa(E, cint, giro=0.):
    p, _ = E.pose("tampa"); R = Rz(giro) @ _mao_tampa(E); g = p + PINO - R @ PONTA + (0, 0, .003 * (J20 is not None))      # 30/12: 3 mm mais alto, para os dedos não levarem o pote junto com a tampa
    yield dict(t=1.8, p=g + (0, 0, .09), R=R, mao=PINCA_ABERTA, c=cint, nome="aproximar"); yield dict(t=1.0, p=g); yield dict(t=.8, mao=PINCA, nome="pinçar"); yield dict(t=.4)
    yield dict(t=1.0, p=g + (0, 0, .09), nome="levantar")


C_VAGA, G_VAGA, G_PEGA, C_POTE = -.3, 0., (0., 0.), 0.      # cintura (rad) e giro da tampa redonda ao pôr na bancada; giro extra da pinça ao abrir e ao fechar; cintura no pote
if J20 is not None: C_VAGA, G_VAGA, G_PEGA, C_POTE = -.3, -.4, (0., -.35), -.3      # com a junta 20 travada só assim alcança (busca de 30/12: 0,2 mm)


def _tampa_em(E, p, z, giro=0.):
    R = Rz(guinada(E.pose("tampa")[1]) + giro); return dict(zip("pR", E.leva("tampa", np.array([p[0], p[1], z]), R)))


def _solta_tampa(E):
    yield dict(t=.3); yield dict(t=.5, mao=PINCA_FROUXA, nome="soltar"); yield dict(t=.2); yield dict(t=.8, mao=PINCA_ABERTA); yield dict(t=.9, p=E.punho()[0] + (0, 0, .10), nome="afastar"); yield casa(E, 1.5)


def abrir_pote(E):
    yield from _pega_tampa(E, C_POTE, G_PEGA[0]); d = E.vaga_tampa * (1, -1); E.nulo = NULO_VAGA
    yield dict(t=1.4, **_tampa_em(E, d, TAMPO + .10, G_VAGA), c=C_VAGA, nome="levar à bancada"); yield dict(t=.8, **_tampa_em(E, d, TAMPO + .02)); yield dict(t=.5, **_tampa_em(E, d, TAMPO + .002), nome="apoiar")
    yield from _solta_tampa(E)


def fechar_pote(E):
    E.nulo = NULO_VAGA; yield from _pega_tampa(E, C_VAGA, G_PEGA[1]); E.nulo = NULO_POTE; f = E.pose("pote")[0]
    a = E.pose("tampa")[0]; yield dict(t=.7, **_tampa_em(E, a, f[2] + .13), nome="levar ao pote"); yield dict(t=1.4, **_tampa_em(E, f, f[2] + .13), c=C_POTE, nome="levar ao pote"); yield dict(t=.8, **_tampa_em(E, f, f[2] + .066)); yield dict(t=.4, **_tampa_em(E, f, f[2] + .063)); yield dict(t=.6, **_tampa_em(E, f, f[2] + .0515), nome="encaixar")
    yield from _solta_tampa(E)


# ---------------------------------------------------------------- sorteio
FIXOS = {"base_eletrica": (.39, -.42, 0, 0), "chaleira": (.39, -.42, .016, 180), "pote": (.40, .22, .001, 0), "tampa": (.40, .22, .053, 0), "scoop": (.25, .06, .001, 90),
         "pote_branco": (.56, .32, 0, 0), "tampa_branca": (.56, .32, .050, 0), "coador": (.405, .06, 0, -80), "copo": (.36, -.15, 0, -30)}


if JEITO2:
    FIXOS |= {"base_eletrica": (.365, -.385, 0, 0), "chaleira": (.365, -.385, .016, 180)}


if COLHER: FIXOS |= {"suporte": (.25, .13, 0, 0), "scoop": (.25, .116, .047, 0), "pote": (.36, .16, .001, 0), "tampa": (.36, .16, .053, 0)}      # pote mais perto: a mão direita não alcançava dentro dele com a colher


def tombo_de(o, R): return tombo(R @ GIRO[o].T) if o in GIRO else tombo(R)


def _lugar_copo(rng, coador, chaleira, longe=None):
    for _ in range(500):
        c = np.array([rng.uniform(.33, .42), rng.uniform(-.185, .03)])
        if np.hypot(*(c - coador)) > .155 and np.hypot(*(c - chaleira)) > .215 and (longe is None or np.hypot(*(c - longe)) > .05):
            return c
    raise RuntimeError("sem lugar para a caneca")


G_POTE = -28.      # graus


def sorteia(rng, corrente):
    """Posições (x, y, altura, guinada em graus) de um episódio. A caneca varia muito; coador, chaleira e pote, pouco."""
    L = {o: list(v) for o, v in FIXOS.items()}; j = lambda a: rng.uniform(-a, a)
    dc, dp, db = (j(.015), j(.015)), (j(.015), j(.015)), (j(.015), j(.012))
    L["coador"][:2] = .405 + dc[0], .06 + dc[1]; L["coador"][3] += j(8); L["pote_branco"][0] += db[0]; L["tampa_branca"][0] += db[0]
    for o in ("chaleira", "base_eletrica"):
        L[o][0] += db[0]; L[o][1] += db[1]
    L["chaleira"][3] += j(6); L["scoop"][0] += j(.01); L["scoop"][1] += j(.01); L["scoop"][3] += j(10); gp = j(12)
    for o in ("pote", "tampa"):
        L[o][0] += dp[0] * (.4 if COLHER else 1); L[o][1] += dp[1] * (.4 if COLHER else 1); L[o][3] += G_POTE + .4 * gp if COLHER else gp      # com o suporte ao lado, a alça do pote fica virada para longe dele: em alguns sorteios o pote já nascia tombado (30/12)
    if COLHER:
        s, g = np.array([.25 + j(.006), .13 + j(.006)]), j(5); d = Rz(np.radians(g)) @ (0, -.014, 0); L["suporte"] = [*map(float, s), 0, float(g)]; L["scoop"] = [float(s[0] + d[0]), float(s[1] + d[1]), .047, float(g)]
    c = _lugar_copo(rng, L["coador"][:2], L["chaleira"][:2]); g = (-60 + j(20)) if JEITO2 else (-30 + j(25))      # asa para o lado do robô, longe da haste do coador e dos dedos
    if corrente == "chaleira":      # para derramar, a caneca já está no coador
        a = Rz(np.radians(L["coador"][3])) @ ENCAIXE; c = np.array(L["coador"][:2]) + a[:2]; g = -30 + j(12)
    x = np.array([*c, 0]) - Rz(np.radians(g)) @ CENTRO_COPO; L["copo"] = [x[0], x[1], .002 if corrente == "chaleira" else 0, g]
    extra = dict(destino=_lugar_copo(rng, L["coador"][:2], L["chaleira"][:2]).tolist(), guinada_chaleira=float(np.radians(L["chaleira"][3])), guinada_agua=float(rng.uniform(81, 87) if JEITO2 else rng.uniform(70, 80)),
                 giro_pinca=float(rng.uniform(0, 12)), vaga_tampa=[(.257 if J20 is None else .28) + j(.012), (.295 if J20 is None else .27) + j(.015)], ritmo=float(rng.uniform(.9, 1.2)))
    robo = [float(rng.uniform(-.025, .010)), float(j(.03)), float(np.radians(j(3)))]      # x, y, guinada do robô em relação à bancada
    return L, extra, robo


# ---------------------------------------------------------------- nota (0 a 100)
def _faixa(v, bom, ruim): return float(np.clip((ruim - v) / (ruim - bom), 0, 1))


def avalia(nome, E, antes, traco):
    """(nota, motivo, medidas). antes: poses dos objetos no começo; traco: lista por quadro de (bico-coador, ângulo) da chaleira."""
    ag = {o: E.le_(o) for o in FIXOS}; mexe = {"scoop"} if "colher" in nome else {"copo"} if "caneca" in nome else {"chaleira"} if "chaleira" in nome else {"tampa"}
    M, motivo, nota = {}, "", 100.
    def falha(x):
        nonlocal nota, motivo
        nota, motivo = 0., motivo or x
    if nome in ("pegar a caneca", "pegar a caneca do coador", "pegar a chaleira"):
        o, lim = ("chaleira", .06) if "chaleira" in nome else ("copo", .07); p, R = ag[o]; M["subiu_mm"] = (p[2] - antes[o][0][2]) * 1000; M["tombo"] = tombo(R)
        M["escorregou_mm"] = float(E.escorrega * 1000); nota = 100 * (.6 * _faixa(M["tombo"], 6, 30) + .4 * _faixa(M["escorregou_mm"], 5, 40))
        if M["subiu_mm"] < lim * 1000: falha("não levantou")
        elif M["tombo"] > 30: falha("pegou torto")
    elif nome == "pegar a colher":
        p, R = ag["scoop"]; M["subiu_mm"] = (p[2] - antes["scoop"][0][2]) * 1000; M["tombo"] = tombo_de("scoop", R); M["escorregou_mm"] = float(E.escorrega * 1000); nota = 100 * (.6 * _faixa(M["tombo"], 15, 60) + .4 * _faixa(M["escorregou_mm"], 10, 50))
        if M["subiu_mm"] < 70: falha("não levantou a colher")
    elif nome == "colocar a caneca no coador":
        a, Ra = ag["coador"]; p, R = ag["copo"]; M["dist_mm"] = float(np.hypot(*(p + R @ CENTRO_COPO - a - Ra @ ENCAIXE)[:2]) * 1000); M["tombo"] = tombo(R); M["alto_mm"] = (p[2] - TAMPO) * 1000
        nota = 100 * _faixa(M["dist_mm"], 5, 50)
        if M["tombo"] > 10: falha("caneca tombou ou ficou torta")
        elif M["dist_mm"] > 50: falha("caneca a mais de 5 cm do coador")
        elif M["alto_mm"] > 12: falha("caneca não assentou")
    elif nome == "colocar a caneca na bancada":
        p, R = ag["copo"]; M["dist_mm"] = float(np.hypot(*(p + R @ CENTRO_COPO)[:2] - E.destino) * 1000) if 0 else float(np.linalg.norm((p + R @ CENTRO_COPO)[:2] - E.destino) * 1000); M["tombo"] = tombo(R)
        nota = 100 * _faixa(M["dist_mm"], 8, 80)
        if M["tombo"] > 8: falha("caneca tombou")
        elif abs(p[2] - TAMPO) > .012: falha("caneca não ficou na bancada")
        elif M["dist_mm"] > 50: falha("caneca a mais de 5 cm do lugar")
    elif nome == "derramar a chaleira no coador":
        T = np.array(traco); bom = (T[:, 0] < .025) & (T[:, 1] > .005) & (T[:, 1] < .08) & (T[:, 2] > 40); M["segundos_despejando"] = float(bom.sum() / HZ)
        fora = (T[:, 2] > 40) & ~bom; M["segundos_fora"] = float(fora.sum() / HZ); M["tombo_final"] = tombo(ag["chaleira"][1]); nota = 100 * _faixa(-M["segundos_despejando"], -1.8, 0) * _faixa(M["segundos_fora"], .3, 2)
        if M["segundos_despejando"] < .8: falha("não despejou dentro do coador")
        elif ag["chaleira"][0][2] < TAMPO + .03: falha("largou a chaleira")
    elif nome == "colocar a chaleira na base":
        p, R = ag["chaleira"]; b = ag["base_eletrica"][0]; M["dist_mm"] = float(np.hypot(*(p - b)[:2]) * 1000); M["tombo"] = tombo(R); M["alto_mm"] = (p[2] - b[2] - .016) * 1000
        nota = 100 * _faixa(M["dist_mm"], 4, 30)
        if M["tombo"] > 6 or M["alto_mm"] > 12: falha("chaleira não assentou na base")
        elif M["dist_mm"] > 25: falha("chaleira fora da base")
    elif nome == "abrir a tampa do pote de café":
        p, R = ag["tampa"]; f = ag["pote"][0]; M["dist_pote_mm"] = float(np.hypot(*(p - f)[:2]) * 1000); M["tombo"] = tombo(R); M["dist_mm"] = float(np.linalg.norm(p[:2] - E.vaga_tampa) * 1000)
        nota = 100 * _faixa(M["dist_mm"], 8, 80)
        if M["dist_pote_mm"] < 100: falha("tampa não saiu do pote")
        elif M["tombo"] > 10 or abs(p[2] - TAMPO) > .015: falha("tampa caiu ou ficou torta")
    else:
        p, R = ag["tampa"]; f = ag["pote"][0]; M["dist_mm"] = float(np.hypot(*(p - f)[:2]) * 1000); M["tombo"] = tombo(R); M["alto_mm"] = (p[2] - f[2] - .052) * 1000
        nota = 100 * _faixa(M["dist_mm"], 3, 20)
        if M["dist_mm"] > 15 or M["tombo"] > 5 or M["alto_mm"] > 6: falha("tampa não encaixou")
    for o in set(FIXOS) - mexe:
        d = float(np.linalg.norm(ag[o][0] - antes[o][0]) * 1000); t = tombo_de(o, ag[o][1])
        if not d < 50 or t > 20: falha(f"derrubou: {o}"); M[f"mexeu_{o}_mm"] = d if d < 1e5 else -1
        elif d > 8: nota -= min(30, d - 8); M[f"mexeu_{o}_mm"] = d
    nota = float(np.clip(nota, 0, 100))
    return round(nota, 1), motivo or ("" if nota >= NOTA_MIN else "nota baixa"), {k: round(float(v), 1) for k, v in M.items()}


def nota_cafe(H, nomes):
    """O café inteiro (Gemini): 25 pontos por etapa, medidas quadro a quadro. H (quadros, objetos, xyz+wxyz), no referencial do robô."""
    k = {o: i for i, o in enumerate(nomes)}; M9 = lambda q: (lambda m: (mujoco.mju_quat2Mat(m, np.asarray(q, float)), m.reshape(3, 3))[1])(np.zeros(9)); pr = lambda t, o: (H[t, k[o], :3].astype(float), M9(H[t, k[o], 3:]))
    no, agua, fora = [], 0, 0
    for t in range(len(H)):
        a, Ra = pr(t, "coador"); p, R = pr(t, "copo"); no.append(np.hypot(*(p + R @ CENTRO_COPO - a - Ra @ ENCAIXE)[:2]) < .05 and p[2] - TAMPO < .012 and tombo(R) < 10)
        p, R = pr(t, "chaleira"); b = p + R @ BICO; inc = tombo(R) > 40; bom = inc and np.hypot(*(b - a)[:2]) < .025 and .005 < b[2] - TAMPO - BORDA < .08; agua += bom and no[-1]; fora += inc and not (bom and no[-1])
    a = pr(-1, "coador")[0]; c, Rc = pr(-1, "copo"); q, Rq = pr(-1, "chaleira"); b = pr(-1, "base_eletrica")[0]
    et = {"caneca no coador": sum(no) > 15, "derramou no coador": agua >= .8 * HZ, "chaleira na base": np.hypot(*(q - b)[:2]) < .025 and tombo(Rq) < 6 and q[2] - b[2] - .016 < .012, "caneca de volta na bancada": sum(no) > 15 and np.hypot(*(c - a)[:2]) > .10 and tombo(Rc) < 8 and abs(c[2] - TAMPO) < .012}
    caiu = [o for o in nomes if o not in ("copo", "chaleira", *(("scoop", "tampa") if COLHER else ())) and (np.linalg.norm(H[-1, k[o], :3] - H[0, k[o], :3]) > .05 or tombo_de(o, pr(-1, o)[1]) > 20)]
    et = {x: bool(v) for x, v in et.items()}; nota = 25. * sum(et.values()) - 10 * len(caiu); falta = [x for x, v in et.items() if not v]
    return max(0., nota), ", ".join([f"faltou: {x}" for x in falta] + [f"derrubou: {x}" for x in caiu]), {"segundos_no_coador": round(agua / HZ, 1), "segundos_fora": round(fora / HZ, 1), "caneca_coador_mm": round(float(np.hypot(*(c - a)[:2])) * 1000, 1), "chaleira_base_mm": round(float(np.hypot(*(q - b)[:2])) * 1000, 1)}


NOTA_MIN = 60      # abaixo disso vai para reprovados/ (só para a orquestradora aprender o que é erro)
CORRENTES = {"caneca": [("pegar a caneca", pegar_caneca, "D"), ("colocar a caneca no coador", por_no_coador, "D"), ("pegar a caneca do coador", pegar_do_coador, "D"), ("colocar a caneca na bancada", por_na_bancada, "D")],
             "chaleira": [("pegar a chaleira", pegar_chaleira, "D"), ("derramar a chaleira no coador", derramar, "D"), ("colocar a chaleira na base", por_na_base, "D")],
             "pote": [("abrir a tampa do pote de café", abrir_pote, "E"), ("fechar a tampa do pote de café", fechar_pote, "E")]}
PRESO = {"caneca": "copo", "chaleira": "chaleira", "pote": "tampa", "colher": "scoop"}
if COLHER: CORRENTES["colher"] = [("pegar a colher", pegar_colher, "D")]

if __name__ == "__main__":      # ensaio sem física: objeto gruda na mão ao fechar; confere só alcance e velocidade do braço
    pior = {}; N = int(sys.argv[1]) if len(sys.argv) > 1 else 12; N0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    for s in range(N0, N0 + N):
        for cor, ts in CORRENTES.items():
            rng = np.random.default_rng(s); L, ex, _ = sorteia(rng, cor); P = {o: [np.array([v[0], v[1], TAMPO + v[2]]), Rz(np.radians(v[3]))] for o, v in L.items()}
            E = Executor(lambda o: tuple(P[o]), rng); [setattr(E, k, np.array(v) if isinstance(v, list) else v) for k, v in ex.items()]; E.escorrega = 0; o = PRESO[cor]
            for nome, f, lado in ts:
                E.comeca(f, lado); preso = nome.startswith("colocar") or nome.startswith("derramar"); n, vm = 0, 0; qa = E._qd()[:7]; rel = None; onde = ""
                while E.passo():
                    n += 1; q = E._qd()[:7]; v = np.abs(q - qa).max() * HZ; onde = E.fase if v > vm else onde; vm = max(vm, v); qa = q
                    if E.fase in ("levantar", "tirar do coador"): preso = True
                    if E.fase == "soltar": preso = False
                    pw, Rw = E.punho()
                    if preso:
                        if rel is None:
                            po, Ro = E.pose(o); rel = (Rw.T @ (po - pw), Rw.T @ Ro)
                        po, Ro = pw + Rw @ rel[0], Rw @ rel[1]; P[o] = [EY @ po, EY @ Ro @ EY] if lado == "E" else [po, Ro]
                    else: rel = None
                    if E.erro > pior.get(nome, (0,))[0] + .5: pior[nome] = (E.erro, s, E.fase)
                k = nome + "|v"; pior[k] = max(pior.get(k, (0,)), (vm, n / HZ, onde))
    for nome in [t[0] for c in CORRENTES.values() for t in c]:
        print(f"{nome:32s} erro IK {pior.get(nome, (0, '', ''))}  vel (rad/s, duração s, fase) {tuple(x if isinstance(x, str) else round(x, 1) for x in pior[nome + '|v'])}")
