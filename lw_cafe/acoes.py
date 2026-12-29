"""Ações roteirizadas do braço direito (IK no MJCF do G1), com as pegas medidas nas gravações reais (cafe3_01 e cafe3_03).
Gera acoes.npz: por ação, juntas a 30 Hz + posição inicial dos objetos. Frame do robô: chão em z=0, x frente, y esquerda.
    python acoes.py            (roda no notebook, precisa de mujoco; o cozinhas_web.py só lê o npz)"""
import json
from pathlib import Path

import mujoco
import numpy as np
from lugares import TAMPO

AQUI = Path(__file__).resolve().parent
m = mujoco.MjModel.from_xml_path(str(AQUI.parent / "unitree-g1-mujoco/assets/g1_29dof_with_hand_wla.xml")); d = mujoco.MjData(m)
PELVIS, HZ = .775, 30
JD = [f"right_{n}_joint" for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
JM = [f"right_hand_{n}_joint" for n in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")]
INI = np.array([-.882, -.546, -.311, -.127, .339, .639, -.023])     # = POSE do cozinhas_web.py
NULO = INI + [0, -.6, 0, 0, 0, 0, 0]                                 # para onde o cotovelo tende: mais aberto, longe da bancada
ABERTA = np.zeros(7)
MAO_CANECA, MAO_ALCA = np.array([0, -.7, -.85, .7, .9, .7, .9]), np.array([0, -.8, -1.3, 1.2, 1.5, 1.2, 1.5])
POLEGAR_TRAS = np.array([0, .6, 0, 0, 0, 0, 0])                      # não bater no corpo da chaleira ao encaixar a alça
_a, _b = np.radians(5), np.radians(35)        # varredura 29/12: os dois dedos abaixo da borda da caneca e ~9 mm de folga na bancada de 0,92 m
FRENTE = np.array([[np.cos(_b), -np.sin(_b), 0], [np.sin(_b), np.cos(_b), 0], [0, 0, 1]]) @ np.array([[np.cos(_a), 0, np.sin(_a)], [0, 1, 0], [-np.sin(_a), 0, np.cos(_a)]])
LADO = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.]])                 # dedos para a direita, abraçando a alça
B = m.body("right_wrist_yaw_link").id
qa = [m.joint(n).qposadr[0] for n in JD]; da = [m.joint(n).dofadr[0] for n in JD]; qm = [m.joint(n).qposadr[0] for n in JM]; LIM = np.array([m.joint(n).range for n in JD])


def fk(q, cint):
    d.qpos[:] = 0; d.qpos[3] = 1; d.qpos[m.joint("waist_yaw_joint").qposadr[0]] = cint; d.qpos[qa] = q; mujoco.mj_forward(m, d)
    p0 = d.body("pelvis").xpos
    return d.xpos[B] - p0 + (0, 0, PELVIS), d.xmat[B].reshape(3, 3).copy()


def ik(p, R, q, cint, n=60):
    for _ in range(n):
        x, Rb = fk(q, cint); E = R @ Rb.T; w = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / 2
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, jp, jr, B)
        A = np.r_[jp[:, da], .3 * jr[:, da]]; e = np.r_[p - x, .3 * w]; P = np.linalg.solve(A.T @ A + 4e-4 * np.eye(7), A.T)
        dq = P @ e + .03 * (np.eye(7) - P @ A) @ (NULO - q); q = np.clip(q + np.clip(dq, -.15, .15), LIM[:, 0] + .02, LIM[:, 1] - .02)
    x, Rb = fk(q, cint)
    return q, np.linalg.norm(p - x) * 1000, np.degrees(np.arccos(np.clip((np.trace(R @ Rb.T) - 1) / 2, -1, 1)))


def mistura(R0, R1, s):
    q0, q1, q, M = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(9)
    mujoco.mju_mat2Quat(q0, R0.ravel()); mujoco.mju_mat2Quat(q1, R1.ravel()); q1 = q1 if q0 @ q1 > 0 else -q1
    q = q0 + (q1 - q0) * s; q /= np.linalg.norm(q); mujoco.mju_quat2Mat(M, q); return M.reshape(3, 3)


GEOMS = [g for g in range(m.ngeom) if m.geom_type[g] == 7 and any(k in m.body(m.geom_bodyid[g]).name for k in ("right_elbow", "right_wrist", "right_hand"))]
VERT = {g: m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]][::7] for g in GEOMS for i in [m.geom_dataid[g]]}


def folga_tampo():
    f = 9
    for g in GEOMS:
        v = VERT[g] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - d.body("pelvis").xpos; v = v[v[:, 0] > .1226]
        f = min(f, v[:, 2].min() + PELVIS - TAMPO) if len(v) else f
    return f


def dentro_chaleira(c):
    """Quanto (mm) a mão entra na chaleira parada em c, alça para o robô: corpo = cilindro de 88 mm, alça = caixa."""
    pior = 0
    for g in GEOMS:
        v = VERT[g] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - d.body("pelvis").xpos + (0, 0, PELVIS) - (*c, TAMPO + .016)
        z = (v[:, 2] > 0) & (v[:, 2] < .232); r = np.interp(v[:, 2], [0, .05, .15, .2, .232], [.088, .087, .08, .063, .053])
        corpo = np.where(z, r - np.hypot(v[:, 0], v[:, 1]), -1)
        alca = np.minimum.reduce([v[:, 0] + .145, -.109 - v[:, 0], v[:, 1] + .016, .016 - v[:, 1], v[:, 2] - .031, .21 - v[:, 2]])
        pior = max(pior, corpo.max(), alca.max())
    return pior * 1000


def trajetoria(nome, passos):
    """passos: (segundos, posição do punho, R, mão 7, cintura)."""
    c = 0.0; q = INI.copy(); p, R = fk(q, c); mao = ABERTA; Q = []; pior = (0, 0); folga = 9
    for t, p1, R1, mao1, c1 in passos:
        p1 = p if p1 is None else np.asarray(p1, float); R1 = R if R1 is None else R1
        for i in range(1, round(t * HZ) + 1):
            s = i / round(t * HZ); s = s * s * (3 - 2 * s); ci = c + (c1 - c) * s
            q, e, g = ik(p + (p1 - p) * s, mistura(R, R1, s), q, ci, 25); pior = (max(pior[0], e), max(pior[1], g))
            d.qpos[qm] = mao + (mao1 - mao) * s; mujoco.mj_forward(m, d)
            folga = min(folga, folga_tampo())
            if "chaleira" in nome and mao1 is not MAO_ALCA and i % 3 == 0 and dentro_chaleira(CHALEIRA) > 1:
                print(f"  BATE na chaleira t={len(Q) / HZ:.1f}s {dentro_chaleira(CHALEIRA):.0f} mm")
            Q.append(np.r_[q, mao + (mao1 - mao) * s, ci])
        p, R, mao, c = p1, R1, mao1, c1
    Q = np.array(Q); v = np.abs(np.diff(Q[:, :7], axis=0)).max() * HZ
    print(f"{nome:16s} {len(Q) / HZ:.1f}s  erro IK máx {pior[0]:.1f} mm {pior[1]:.1f}°  vel máx {v:.1f} rad/s  folga do braço ao tampo {folga * 100:.1f} cm; pico em t={np.abs(np.diff(Q[:, :7], axis=0)).max(1).argmax() / HZ:.1f}s")
    return Q


PALMA = np.array([.125, .050, 0])                                    # centro da caneca no frame do punho


def pega_caneca(c, z0=.062):
    g = np.array([c[0], c[1], TAMPO + z0]) - FRENTE @ PALMA; r = lambda x=0, y=0, z=0: g + FRENTE @ (x, y, 0) + (0, 0, z)
    return r, [(1.0, None, None, ABERTA, 0), (2.0, r(-.12, -.04, .12), FRENTE, ABERTA, 0), (1.2, r(-.12, -.04, .01), FRENTE, ABERTA, 0),
               (1.5, r(0, -.02), FRENTE, ABERTA, 0), (.6, r(), FRENTE, ABERTA, 0), (1.0, r(), FRENTE, MAO_CANECA, 0), (.5, r(), FRENTE, MAO_CANECA, 0)]


CANECA, COADOR, CHALEIRA = (.375, -.12), (.42, .06), (.39, -.42)
cam = {}
r, base = pega_caneca(CANECA)
cam["pegar a caneca"] = (base + [(1.8, r(-.02, 0, .13), FRENTE, MAO_CANECA, 0), (3.0, None, None, MAO_CANECA, 0)], {})
v, _ = pega_caneca((COADOR[0] - .012 + .027, COADOR[1] - .008 - .015))   # +27/-15 mm: quanto a caneca se acomoda na mão ao fechar (medido no Isaac);              # haste do coador no fundo à esquerda; caneca um pouco aquém
cam["caneca no coador"] = (base + [(1.2, r(-.02, 0, .05), FRENTE, MAO_CANECA, 0), (1.8, v(-.13, -.02, .05), FRENTE, MAO_CANECA, 0),
    (.8, v(-.13, -.02, .042), FRENTE, MAO_CANECA, 0), (2.0, v(0, 0, .042), FRENTE, MAO_CANECA, 0), (1.0, v(0, 0, .010), FRENTE, MAO_CANECA, 0),
    (.4, None, None, MAO_CANECA, 0), (.8, None, None, POLEGAR_TRAS, 0), (.5, v(0, -.02), FRENTE, POLEGAR_TRAS, 0), (1.8, v(-.12, -.06, .01), FRENTE, POLEGAR_TRAS, 0), (2.0, r(-.12, -.04, .15), FRENTE, ABERTA, 0), (1.5, None, None, ABERTA, 0)], {"coador": (*COADOR, 0, -135)})
DESTINO = (.36, .02)
u, _ = pega_caneca((DESTINO[0] + .027, DESTINO[1] - .015))
cam["mudar a caneca de lugar"] = (base + [(1.4, r(-.02, 0, .07), FRENTE, MAO_CANECA, 0), (2.0, u(0, 0, .07), FRENTE, MAO_CANECA, 0), (1.4, u(0, 0, -.004), FRENTE, MAO_CANECA, 0),
    (.4, None, None, MAO_CANECA, 0), (.8, None, None, POLEGAR_TRAS, 0), (.5, u(0, -.02), FRENTE, POLEGAR_TRAS, 0), (1.4, u(-.12, -.05, .01), FRENTE, POLEGAR_TRAS, 0),
    (1.6, r(-.12, -.04, .15), FRENTE, ABERTA, 0), (1.0, None, None, ABERTA, 0)], {})
alca = np.array([CHALEIRA[0] - .127, CHALEIRA[1], TAMPO + .016 + .150]); g = alca - LADO @ (.105, .042, 0); ci = -.43
cam["pegar a chaleira"] = ([(1.0, None, None, ABERTA, 0), (2.5, g + (-.09, .06, .15), LADO, POLEGAR_TRAS, ci), (1.5, g + (-.08, .01, 0), LADO, POLEGAR_TRAS, ci),
    (1.4, g, LADO, POLEGAR_TRAS, ci), (1.2, g, LADO, MAO_ALCA, ci), (.4, None, None, MAO_ALCA, ci), (1.8, g + (0, .02, .11), LADO, MAO_ALCA, ci), (3.0, None, None, MAO_ALCA, ci)],
    {"chaleira": (*CHALEIRA, .016, 180), "base_eletrica": (*CHALEIRA, 0, 0)})
if __name__ == "__main__":
    saida = {"juntas": np.array(JD + JM + ["waist_yaw_joint"])}
    for n, (passos, obj) in cam.items():
        # origem do copo.usda = centro do corpo + 12 mm; guinada -90 põe a alça para a esquerda, fora do caminho dos dedos
        saida[n] = trajetoria(n, passos); saida["obj:" + n] = json.dumps({"copo": (CANECA[0], CANECA[1] + .012, 0, -90), **obj})
    np.savez(AQUI / "acoes.npz", **saida)
