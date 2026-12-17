#!/usr/bin/env python
"""NORMALIZAÇÃO PELO CORPO (16/11/2026): a demonstração humana do óculos -> o alcance do G1.

Por quê: a teleoperação (televuer.tv_wrapper) leva o punho humano ao robô SEM escala — punho = (punho - cabeça)
+ (0,15; 0; 0,45) m. Teleoperando, a pessoa vê o robô e corrige; na demonstração SEM robô ninguém corrige, e o braço
do G1 tem METADE do comprimento do humano (ombro -> punho: 0,284 m no URDF; ~0,58 m numa pessoa de 1,75 m). O alvo
cai fora do alcance e a IK satura (uma explicação para o v12h, só com demonstração humana, não ter generalizado).

O que faz, por quadro, no referencial da IK (o da teleoperação, x frente, y esquerda, z cima, origem na cintura):
    p' = S_r + s * (p - S_h)            s = L_robô / L_humano  (comprimento ombro -> punho)
    S_h = ombro humano estimado a partir da cabeça (antropometria) ; S_r = ombro do G1 (URDF)
e, opcionalmente, um deslocamento vertical para a MESA cair na mesma altura relativa ao ombro (medida na gravação).
Os dedos não mudam (a Dex3 já tem retargeting próprio); só a posição do punho.

Calibração (da própria gravação, sem pose em T): altura dos olhos = mediana da altura da cabeça (o Quest mede a
partir do chão); altura = olhos / 0,936; mesa = percentil 2 da altura dos punhos rastreados. Proporções de
Drillis & Contini (em Winter, Biomechanics and Motor Control of Human Movement, 2009): olhos 0,936 H, ombro
0,818 H, largura dos ombros 0,259 H, braço 0,186 H + antebraço 0,146 H. Com a pose em T do protocolo novo
(calibra_pose_t), largura e braço passam a ser MEDIDOS.
"""
import numpy as np

ANTRO = {"olhos": 0.936, "ombro": 0.818, "largura_ombros": 0.259, "braco": 0.186 + 0.146}
OMBRO_ATRAS_DOS_OLHOS = 0.07     # m: o ombro fica um pouco atrás dos olhos (frente = +x no referencial da IK)


def calibra(alt_cabeca, alt_punhos, altura_m=None):
    """alt_cabeca: alturas da cabeça (m, do chão); alt_punhos: alturas dos punhos rastreados. -> dict (m)."""
    olhos = float(np.median(alt_cabeca))
    H = float(altura_m) if altura_m else olhos / ANTRO["olhos"]
    mesa = float(np.percentile(alt_punhos, 2)) if len(alt_punhos) else None
    return {"altura": H, "olhos": olhos, "ombro": ANTRO["ombro"] * H, "largura_ombros": ANTRO["largura_ombros"] * H,
            "braco": ANTRO["braco"] * H, "mesa": mesa, "origem": "antropometria" if not altura_m else "altura informada"}


def calibra_pose_t(pE_t, pD_t, pE_frente, pD_frente, olhos, cal):
    """Protocolo novo (2 s em T, 2 s braços à frente): mede largura e braço. Posições dos punhos em m, referencial
    da sala com y para cima. Envergadura (punho a punho em T) = largura dos ombros + 2 braços."""
    env = float(np.median(np.linalg.norm(np.asarray(pE_t) - np.asarray(pD_t), axis=-1)))
    frente = float(np.median(np.linalg.norm(np.asarray(pE_frente) - np.asarray(pD_frente), axis=-1)))   # ~ largura
    cal = dict(cal)
    cal["largura_ombros"] = frente
    cal["braco"] = (env - frente) / 2
    cal["origem"] = "pose em T"
    return cal


def geometria_g1(ik=None):
    """Ombros do G1 no referencial da IK (x frente, y esquerda, z cima) e comprimento ombro -> punho. Com a IK da
    teleoperação (G1_29_ArmIK) mede no próprio modelo dela; sem ela, usa os números do URDF (fk_g1, 16/11)."""
    if ik is not None:
        import pinocchio as pin
        m = ik.reduced_robot.model
        d = m.createData()
        q0 = pin.neutral(m)
        pin.forwardKinematics(m, d, q0)
        pin.updateFramePlacements(m, d)
        out = {}
        for lado, nome, fr in (("esq", "left_shoulder_pitch_joint", "L_ee"), ("dir", "right_shoulder_pitch_joint", "R_ee")):
            S = np.array(d.oMi[m.getJointId(nome)].translation)
            P = np.array(d.oMf[m.getFrameId(fr)].translation)
            out[lado] = S
            out["braco"] = float(np.linalg.norm(P - S))
        return out
    return {"esq": np.array([0.0, 0.10, 0.292]), "dir": np.array([0.0, -0.10, 0.292]), "braco": 0.284}


def ombro_humano_ik(cal, lado, cabeca_ik=np.array([0.15, 0.0, 0.45])):
    """Ombro humano no referencial da IK: a teleoperação põe a cabeça em (0,15; 0; 0,45)."""
    y = cal["largura_ombros"] / 2 * (1 if lado == "esq" else -1)
    return cabeca_ik + np.array([-OMBRO_ATRAS_DOS_OLHOS, y, -(cal["olhos"] - cal["ombro"])])


def normaliza(p, lado, cal, g1, alinha_mesa=True):
    """p: posição do punho no referencial da IK (m). -> p' no alcance do G1."""
    S_h, S_r = ombro_humano_ik(cal, lado), g1[lado]
    s = g1["braco"] / cal["braco"]
    q = S_r + s * (np.asarray(p, float) - S_h)
    if alinha_mesa and cal.get("mesa") is not None and g1.get("mesa_rel") is not None:
        mesa_h = s * (cal["mesa"] - cal["ombro"])      # mesa em relação ao ombro, já na escala do robô
        q[2] += g1["mesa_rel"] - mesa_h
    return q


# mesa do café em relação ao ombro do G1: tampo a -0,065 m da pelve (mapa do lidar, 03/11) e ombro a +0,292 m
MESA_REL_G1 = -0.065 - 0.292


if __name__ == "__main__":
    cal = calibra([1.53] * 10, [0.86, 0.9, 1.0])
    g1 = geometria_g1()
    g1["mesa_rel"] = MESA_REL_G1
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in cal.items()})
    print("escala s =", round(g1["braco"] / cal["braco"], 3))
    for p in ([0.55, -0.25, 0.10], [0.45, -0.15, 0.25]):
        print(p, "->", np.round(normaliza(p, "dir", cal, g1), 3))
