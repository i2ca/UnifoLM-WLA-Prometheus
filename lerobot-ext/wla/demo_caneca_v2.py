#!/usr/bin/env python
"""
DEMONSTRAÇÕES POR SCRIPT na cena do café v2 (25/11/2026): pegar a caneca e levar até o coador, "como uma pessoa"
================================================================================================================
Cada episódio: sorteia caneca e coador (sim_cafe_v2.sorteia) -> sai da pose de gravação -> aproxima a mão direita
EM PÉ pelo lado direito da caneca (dedos para a frente, palma para a caneca) -> desce -> fecha a mão -> levanta ->
leva por cima até a frente do coador -> desce embaixo do funil -> abre -> recua e volta.
Trajetória: pontos no espaço da mão, interpolados com perfil de jerk mínimo; cada ponto vira juntas por IK
(mínimos quadrados amortecidos, posição + orientação, só o braço direito). O controle é o MESMO da cena (PD com
limite de velocidade, como a ponte do robô), então o que a câmera vê é o que o robô faria.

    MUJOCO_GL=egl ~/groot_robocasa_env/bin/python demo_caneca_v2.py --episodios 4 --video /tmp/demo_caneca.mp4
"""
import argparse
import time

import cv2
import mujoco
import numpy as np

import sim_cafe_v2 as S

EEF = "gripper0_right_eef"
# mão em pé: dedos (-y do eef) para +x do mundo, palma/polegar (+z do eef) para +y (para a caneca), indicador em cima
R_PEGA = np.array([[0.0, -1.0, 0.0],
                   [0.0, 0.0, 1.0],
                   [-1.0, 0.0, 0.0]])
# onde o centro da caneca fica no frame do eef na pega (medido fechando a mão: os dedos curvam para +z e o polegar
# fica atrás, em y -0,065): encostada na palma (+z) e 11 cm à frente (-y) -> polegar atrás, dedos abraçam a frente
CANECA_NO_EEF = np.array([0.0, -0.12, 0.058])   # 26/11: pega LATERAL, mão em pé, mesa a 0,785 (testa_pega_v2: 134/216)
# 26/11: pega pela LATERAL com a mão EM PÉ (dedos na horizontal), como no real; antes inclinava até 40° e pegava por cima
INCLINACOES = (0,)
YAW_MAX, ALTO = 0.8, 0.13    # giro máx. do tronco (rad) e altura de levantar (m): testa_cena_v2.py 26/11 (vis 95%, 6/8 com vis>=80%)
ALTURA_PEGA = 0.0            # pega no meio da caneca
FOLGA_PALMA = 0.0            # (a folga de 1,5 cm era por causa do polegar, que já não empurra: a palma pode encostar)
# +z do eef no mundo = da palma para a caneca (por orientação: roteiro())
# medido (sonda_polegar): thumb_1 + afasta o polegar da caneca (y do eef -0,035), - o empurra para ela (-0,086)
ABERTA = {"thumb_0": 0.0, "thumb_1": 0.7, "thumb_2": 0.0, "index_0": 0.0, "index_1": 0.0, "middle_0": 0.0, "middle_1": 0.0}
FECHADA = {"thumb_0": 0.0, "thumb_1": -0.8, "thumb_2": -1.2, "index_0": 1.3, "index_1": 1.2,
           "middle_0": 1.3, "middle_1": 1.2}           # testa_pega_v2.py


def min_jerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def quat_de_R(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q


def slerp(q0, q1, s):
    if np.dot(q0, q1) < 0:
        q1 = -q1
    d = np.clip(np.dot(q0, q1), -1, 1)
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)


class IK:
    def __init__(self, m, robo):
        self.m, self.d = m, mujoco.MjData(m)
        self.eef = m.body(EEF).id
        # cintura (12..14) + braço direito (22..28): como no robô real, a cintura também se mexe
        self.sel = np.r_[0:3, 10:17]
        self.qadr = robo.qadr[self.sel]
        self.dofs = robo.vadr[self.sel]
        self.lim = np.array([m.jnt_range[m.joint("robot0_" + S.NOMES[12 + i]).id] for i in self.sel])
        self.lim[0] = [-YAW_MAX, YAW_MAX]                 # 26/11: giro máximo do tronco (a caneca não some da cabeça)
        self.lim[1] = 0.0                                 # cintura SÓ gira (yaw): sem roll nem pitch, como no real
        self.lim[2] = 0.0
        self.jp, self.jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def resolve(self, qpos_base, p_alvo, R_alvo, q_ini, iters=120, lam=0.03):
        d = self.d
        d.qpos[:] = qpos_base
        q = q_ini.copy()
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            p, R = d.xpos[self.eef], d.xmat[self.eef].reshape(3, 3)
            ep = p_alvo - p
            er = 0.5 * sum(np.cross(R[:, i], R_alvo[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 1e-3 and np.linalg.norm(er) < 1e-2:
                break
            mujoco.mj_jacBody(self.m, d, self.jp, self.jr, self.eef)
            J = np.vstack([self.jp[:, self.dofs], 0.3 * self.jr[:, self.dofs]])
            e = np.concatenate([ep, 0.3 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lim[:, 0], self.lim[:, 1])
        return q, float(np.linalg.norm(ep))


def rot(eixo, ang):
    R = np.zeros(9)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.array(eixo, float), ang)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def candidatas():
    """Orientações de pega: a mão em pé (R_PEGA) girada em torno do vertical (yaw) e com os dedos inclinados para
    baixo (em torno do +y do mundo) — a mais alcançável é escolhida por episódio."""
    for incl in INCLINACOES:
        for yaw in (0, -10, 10, -20, 20, -30, 30):
            yield rot([0, 0, 1], np.radians(yaw)) @ rot([0, 1, 0], np.radians(incl)) @ R_PEGA


def roteiro(caneca, coador, p0, R0, R_PEGA=R_PEGA):
    """[(nome, posição do eef, R do eef, mão fechada?, duração s)] — p0/R0 = onde a mão está na pose de gravação."""
    LADO = R_PEGA[:, 2]
    c = np.array([caneca[0], caneca[1], S.TAMPO_Z + 0.049 + ALTURA_PEGA])
    pega = c - R_PEGA @ CANECA_NO_EEF
    o = np.array([coador[0], coador[1], S.TAMPO_Z + 0.049 + ALTURA_PEGA])   # mesma altura de pega da caneca
    # na mesa, embaixo do funil (a base não colide); 1 cm abaixo do repouso: a caneca encosta na mesa ANTES de abrir
    pousa = o - R_PEGA @ CANECA_NO_EEF - FOLGA_PALMA * LADO
    alto = ALTO              # quanto levanta (26/11: 16 cm às vezes tirava a caneca do quadro da cabeça)
    return [
        ("aproxima", pega - 0.09 * LADO + np.array([0, 0, 0.12]), R_PEGA, False, 3.5),
        ("desce", pega - 0.06 * LADO, R_PEGA, False, 2.0),
        ("encaixa", pega - FOLGA_PALMA * LADO, R_PEGA, False, 1.5),
        ("fecha", pega - FOLGA_PALMA * LADO, R_PEGA, True, 1.2),
        ("levanta", pega - FOLGA_PALMA * LADO + np.array([0, 0, alto]), R_PEGA, True, 2.0),
        ("segura", pega - FOLGA_PALMA * LADO + np.array([0, 0, alto]), R_PEGA, True, 0.6),
        # como uma pessoa: leva por cima até o LADO do coador, desce, desliza a caneca para baixo do funil e solta
        ("leva", pousa - 0.13 * LADO + np.array([0, 0, alto]), R_PEGA, True, 3.0),
        # desliza com a caneca 2,8 cm ACIMA da mesa (encostando, o atrito a segurava e a mão escorregava em volta)
        ("desce ao lado", pousa - 0.13 * LADO + np.array([0, 0, 0.032]), R_PEGA, True, 2.0),
        ("desliza", pousa + np.array([0, 0, 0.032]), R_PEGA, True, 2.0),
        ("pousa", pousa - np.array([0, 0, 0.004]), R_PEGA, True, 1.5),          # desce até encostar na mesa
        ("solta", pousa - np.array([0, 0, 0.004]), R_PEGA, False, 1.5),         # abre devagar, sem mexer o braço
        ("afasta", pousa - 0.06 * LADO - np.array([0, 0, 0.004]), R_PEGA, False, 1.2),   # tira a mão de lado
        ("recua", pousa - 0.10 * LADO + np.array([0, 0, 0.05]), R_PEGA, False, 1.2),
        ("volta", p0, R0, False, 3.0),
    ]


def alcanca(m, d, robo, caneca, coador, p0, R0):
    """A orientação de pega que o braço alcança em TODOS os pontos do roteiro (pior erro de IK), ou None."""
    ik = IK(m, robo)
    q_ini = d.qpos[ik.qadr].copy()
    melhor = None
    for Rc in candidatas():
        q, pior = q_ini.copy(), 0.0
        for nome, p_alvo, R_alvo, _, _ in roteiro(caneca, coador, p0, R0, Rc)[:-1]:
            q, e = ik.resolve(d.qpos.copy(), p_alvo, R_alvo, q)
            pior = max(pior, e)
            if pior > 0.01:
                break
        if melhor is None or pior < melhor[0]:
            melhor = (pior, Rc)
        if pior < 0.005:
            break
    return melhor


def caneca_na_cabeca(m, d, caneca_q):
    """O centro da caneca cai dentro do quadro 640x360 da D435 da cabeça?"""
    cid = m.camera("cabeca_d435").id
    P = d.qpos[caneca_q:caneca_q + 3]
    pc = d.cam_xmat[cid].reshape(3, 3).T @ (P - d.cam_xpos[cid])
    if pc[2] >= -0.05:
        return False
    f = 180.0 / np.tan(np.radians(m.cam_fovy[cid]) / 2)
    u, v = 320 + f * pc[0] / -pc[2], 180 - f * pc[1] / -pc[2]
    return 0 <= u < 640 and 0 <= v < 360


def roda_episodio(a, ep, rng, escreve, posicoes=None, ate=None):
    """posicoes=(caneca, coador) fixa a cena (teste da pega); ate="segura" para depois de levantar."""
    for tentativa in range(12):        # sorteia de novo se a IK não alcança (não desperdiça episódio)
        caneca, coador = posicoes if posicoes is not None else S.sorteia(rng)
        m = mujoco.MjModel.from_xml_string(S.monta_xml(caneca, coador, a.cabeca_pitch_graus))
        d = mujoco.MjData(m)
        a.vel_braco = a.vel
        robo = S.Robo(m, d, a)
        e_ = m.body(EEF).id
        melhor = alcanca(m, d, robo, caneca, coador, d.xpos[e_].copy(), d.xmat[e_].reshape(3, 3).copy())
        mujoco.mj_forward(m, d)
        na_cabeca = caneca_na_cabeca(m, d, m.joint("junta_caneca").qposadr[0])
        if posicoes is not None or (melhor[0] < 0.02 and na_cabeca):   # alcança e a cabeça VÊ a caneca no começo
            break
    m = mujoco.MjModel.from_xml_string(S.monta_xml(caneca, coador, a.cabeca_pitch_graus))
    d = mujoco.MjData(m)
    a.vel_braco = a.vel
    robo = S.Robo(m, d, a)
    # braço mais FIRME nas demonstrações por script (kp 60 cedia ~2 cm com a caneca: ela raspava na mesa e o atrito
    # travava o deslizamento). As ações gravadas são os ALVOS, que não dependem desse ganho.
    robo.kp[3:], robo.kd[3:] = a.kp_demo, 0.08 * a.kp_demo
    for _ in range(int(0.8 / m.opt.timestep)):
        robo.passo()
    cams, vista = S.Cameras(m, a), S.VistaFora(m)
    with S.TRAVA_WEB:
        S.VISTA.update({"az": 210.0, "el": -25.0, "dist": 1.45, "look": [0.42, -0.05, 0.80]})
    ik = IK(m, robo)
    eef = m.body(EEF).id
    p0, R0 = d.xpos[eef].copy(), d.xmat[eef].reshape(3, 3).copy()
    q_atual = d.qpos[ik.qadr].copy()
    caneca_q = robo.caneca_q
    fps, dt = a.fps, m.opt.timestep
    log = []
    R_ep = melhor[1]
    print(f"   orientação escolhida: pior erro de IK {melhor[0] * 100:.1f} cm", flush=True)
    p_ant, R_ant, mao_ant = p0, R0, 0.0
    sobe, z_plan, desvio = 0.0, None, np.zeros(2)
    vis = []
    for nome, p_alvo, R_alvo, fechada, dur in roteiro(caneca, coador, p0, R0, R_ep):
        if fechada and nome not in ("fecha", "levanta", "segura"):
            p_alvo = p_alvo + np.array([-desvio[0], -desvio[1], sobe])   # compensa onde ela assentou na mão
        if nome in ("solta", "afasta", "recua"):
            p_alvo = p_alvo + np.array([-desvio[0], -desvio[1], sobe])
        q0, q1 = quat_de_R(R_ant), quat_de_R(R_alvo)
        n = int(dur * fps)
        for k in range(1, n + 1):
            s = min_jerk(k / n)
            p = p_ant + s * (p_alvo - p_ant)
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, slerp(q0, q1, s))
            q_atual, erro = ik.resolve(d.qpos.copy(), p, R.reshape(3, 3), q_atual)
            mao = mao_ant + s * ((1.0 if fechada else 0.0) - mao_ant)
            with robo.lock:
                robo.alvo_cmd[ik.sel] = q_atual
                robo.mao_alvo_cmd["right"] = np.array([ABERTA[j] + mao * (FECHADA[j] - ABERTA[j])
                                                       for j in S.MAO_SDK["right"]])
            for _ in range(int(round(1.0 / fps / dt))):
                robo.passo()
            if False and a.contatos and nome in ("desliza",) and k % 10 == 0:
                pares = set()
                for c in d.contact[:d.ncon]:
                    n1, n2 = m.geom(c.geom1).name, m.geom(c.geom2).name
                    b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
                    if ("right" in b1 + b2 or "caneca" in b1 + b2) and "caneca" not in b1 + b2 or "coador" in b1 + b2 or ("caneca" in b1 + b2 and "hand" not in b1 + b2):
                        pares.add(f"{n1 or b1}~{n2 or b2}")
                if pares:
                    print(f"   [{nome} {k}/{n}] contatos: {sorted(pares)}", flush=True)
            vis.append(caneca_na_cabeca(m, d, caneca_q))
            if getattr(a, "gravador", None) is not None:
                a.gravador(nome, d, robo, cams.renderiza(d))
            if escreve is not None:
                imgs = cams.renderiza(d)
                fora = vista.render(d)
                escreve(ep, nome, fora, imgs, caneca, coador)
        # espera a mão CHEGAR (o PD com limite de velocidade atrasa; sem isto o "desliza" parava 8 cm antes)
        for _ in range(int(a.espera * fps)):
            if np.linalg.norm(d.xpos[eef] - p_alvo) < 0.008:
                break
            for _ in range(int(round(1.0 / fps / dt))):
                robo.passo()
            vis.append(caneca_na_cabeca(m, d, caneca_q))
            if getattr(a, "gravador", None) is not None:
                a.gravador(nome, d, robo, cams.renderiza(d))
            if escreve is not None:
                escreve(ep, nome, vista.render(d), cams.renderiza(d), caneca, coador)
        p_ant, R_ant, mao_ant = p_alvo, R_alvo, (1.0 if fechada else 0.0)
        if nome == "fecha":
            z_rel0 = float(d.qpos[caneca_q + 2] - d.xpos[eef][2])     # caneca em relação à mão, recém-pega
        if nome == "segura":
            sobe = max(0.0, z_rel0 - float(d.qpos[caneca_q + 2] - d.xpos[eef][2]))
            desvio = d.qpos[caneca_q:caneca_q + 2] - np.array(caneca)          # onde ela assentou na mão (xy)
            if a.contatos:
                print(f"   desvio da caneca na mão (xy): {np.round(desvio * 100, 1)} cm", flush=True)
            if a.contatos:
                print(f"   a caneca escorregou {sobe * 100:.1f} cm na mão: o resto do trajeto sobe isso", flush=True)
        zc = float(d.qpos[caneca_q + 2])
        if a.contatos and nome in ("leva", "desliza", "pousa", "solta", "afasta"):
            print(f"   fim de {nome}: caneca - coador (xy) {np.round((d.qpos[caneca_q:caneca_q + 2] - np.array(coador)) * 100, 1)} cm, z +{(zc - S.TAMPO_Z - 0.049) * 100:.1f}"
                  f" | mão real - alvo {np.round((d.xpos[eef] - p_alvo) * 100, 1)} cm", flush=True)
        log.append((nome, round(erro * 100, 1), round((zc - S.TAMPO_Z - 0.049) * 100, 1)))
        if ate is not None and nome == ate:
            break
    xy = d.qpos[caneca_q:caneca_q + 2]
    dist_coador = float(np.hypot(*(xy - np.array(coador))))
    if a.contatos:
        print(f"   caneca - coador no fim (xy): {np.round((xy - np.array(coador)) * 100, 1)} cm | LADO {np.round(R_ep[:, 2], 2)}", flush=True)
    Rm = np.zeros(9)
    mujoco.mju_quat2Mat(Rm, d.qpos[caneca_q + 3:caneca_q + 7])
    inclinacao = float(np.degrees(np.arccos(np.clip(Rm.reshape(3, 3)[2, 2], -1, 1))))
    a.ultima_visibilidade = float(np.mean(vis)) if vis else 1.0
    a.ultimas_posicoes = (list(map(float, caneca)), list(map(float, coador)))
    return log, dist_coador, inclinacao


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodios", type=int, default=4)
    ap.add_argument("--semente", type=int, default=7)
    ap.add_argument("--video", default="/tmp/demo_caneca.mp4")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--vel", type=float, default=1.2, help="rad/s máx. das juntas (a ponte do robô usa 0,3)")
    ap.add_argument("--visivel-min", type=float, default=0.8, help="fração mínima do tempo com a caneca na cabeça")
    ap.add_argument("--kp-demo", type=float, default=150.0, help="kp dos braços nas demonstrações (o real usa ~40-60)")
    ap.add_argument("--espera", type=float, default=1.5, help="s máx. esperando a mão chegar no fim de cada fase")
    ap.add_argument("--cabeca-pitch-graus", type=float, default=10.0)
    ap.add_argument("--contatos", type=int, default=0, help="1 = lista os contatos com o coador ao pousar (depuração)")
    a = ap.parse_args()
    for k, v in dict(kp_braco=40.0, kp_punho=20.0, vel_mao=5.0, comp_gravidade=1.0, punho_dir_girado=0).items():
        setattr(a, k, v)
    rng = np.random.default_rng(a.semente)
    vw = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (1280, 720 + 360))

    def escreve(ep, fase, fora, imgs, caneca, coador):
        cv2.putText(fora, f"episodio {ep + 1}/{a.episodios}  fase: {fase}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)
        cv2.putText(fora, f"caneca ({caneca[0]:.2f}, {caneca[1]:.2f})  coador ({coador[0]:.2f}, {coador[1]:.2f})",
                    (16, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
        peq = [cv2.resize(imgs[k], (640, 480))[60:420] for k in ("head_stereo_left", "head_depth")]   # sem as faixas
        vw.write(np.vstack([fora, np.hstack(peq)]))

    t0 = time.time()
    for ep in range(a.episodios):
        log, dist, incl = roda_episodio(a, ep, rng, escreve)
        visivel = a.ultima_visibilidade
        ok = (max(z for n, e, z in log if n in ("levanta", "segura")) > 6 and dist < 0.04 and incl < 15
              and visivel >= a.visivel_min)
        print(f"episódio {ep + 1}: {'OK' if ok else 'FALHOU'} | caneca a {dist * 100:.1f} cm do coador, "
              f"inclinada {incl:.0f}°, caneca na cabeça {visivel * 100:.0f}% do tempo | "
              + " ".join(f"{n}(ik {e} cm, caneca +{z} cm)" for n, e, z in log), flush=True)
    vw.release()
    print(f"vídeo: {a.video} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
