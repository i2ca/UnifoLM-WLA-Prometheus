#!/usr/bin/env python
"""
CENA DO CAFÉ v2 (25/11/2026): o G1 da NVIDIA (GR00T RoboCasa, malhas de colisão próprias) na mesa do café
===========================================================================================================
O que mudou em relação ao sim_cafe_wla.py (que continua existindo):
  * robô = o G1 da cena LMPnPAppleToPlate do GR00T (exporta_g1_nvidia.py grava o MJCF compilado em
    ~/sim_cafe_v2/nvidia/cena_appletoplate.xml) — pernas fixas, pelvis presa a 0,793 m, mãos Dex3 de 3 dedos;
  * cabeça = a RealSense D435 ORIGINAL do G1 (a robot0_rs_egoview da NVIDIA), não a ZED: sai como o
    cameras_wla_server --cabeca-realsense-como-zed --cabeca-realsense-enquadramento largo: cor 16:9 com a largura
    inteira em 640 e faixas pretas até 480 (head_stereo_left) + PROFUNDIDADE no formato do treino (head_depth:
    TURBO de 1/Z em 0,3-1,2 m, sem medida = preto);
  * punhos = as D435 dos suportes do nosso G1 (mesmas poses do g1_29dof_with_hand_wla.xml); --punho-dir-girado
    gira o quadro do punho direito 180° como no robô real;
  * mesa = a lab_table da NVIDIA (tampo a 0,685 m, igual à nossa) pintada de BRANCO; sem maçã nem X;
  * caneca (cilindro de colisão 3,9 cm x 9,6 cm) e coador (colisão na base, na haste e na boca do funil) em
    posições SORTEADAS (--aleatorio, e o botão "sortear" da página);
  * mesmas portas ZMQ do robô real (5555 câmeras, 6000-6007 ponte) — o roda_wla_real.py roda contra ele;
  * vista pelo navegador (--web 8610), como no sim_cafe_wla.py.

    # PGX (env ~/groot_robocasa_env: MuJoCo 3.2.6, a versão do RoboCasa da NVIDIA)
    MUJOCO_GL=egl ~/groot_robocasa_env/bin/python sim_cafe_v2.py --web 8610 --aleatorio 1
    MUJOCO_GL=egl ~/groot_robocasa_env/bin/python sim_cafe_v2.py --foto /tmp/v2.jpg   # só as câmeras e sai
"""
import argparse
import base64
import copy
import json
import os
import queue
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import mujoco
import numpy as np
import zmq

AQUI = Path(__file__).resolve().parent
ASSETS = AQUI.parents[1] / "unitree-g1-mujoco/assets"
# 17/12: a cena compilada (G1 da NVIDIA + malhas) vai no repositório em unitree-g1-mujoco/cena_v2/ (sem precisar do
# RoboCasa); SIM_CAFE_V2_XML aponta para outra; o caminho antigo da PGX fica como último recurso
_CANDIDATAS = [os.environ.get("SIM_CAFE_V2_XML", ""), str(AQUI.parents[1] / "unitree-g1-mujoco/cena_v2/nvidia/cena_appletoplate.xml"),
               os.path.expanduser("~/sim_cafe_v2/nvidia/cena_appletoplate.xml")]
NVIDIA_XML = Path(next((c for c in _CANDIDATAS if c and os.path.exists(c)), _CANDIDATAS[1]))
from fk_g1 import NOMES  # noqa: E402

POSE = json.load(open(AQUI / "pose_partida_dex1.json"))
Q_PERNAS = np.array(POSE["pernas_maca"])                      # as pernas são fixas no modelo; só vão no lowstate
Q_GRAV = np.array(POSE["cintura_gravacao"] + POSE["left_gravacao"] + POSE["right_gravacao"])   # 12..28
MAO_SDK = {"left": ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"],
           "right": ["thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"]}
PUNHOS = [19, 20, 21, 26, 27, 28]
W, H = 640, 480
# 26/11: tampo a 0,785 m (~1 cm abaixo da pelvis): no robô real a pega fica 4 cm ACIMA da pelvis (mao_medida_cm do
# teste do v9); com a lab_table da NVIDIA (0,685) a mão em pé não alcançava a caneca pela lateral
TAMPO_Z = 0.785
# 28/12: tampo maior (profundidade x largura, m); a borda da frente continua no mesmo lugar (x = 0,1226)
MESA_TAMANHO = (0.90, 1.40)
MESA_FRENTE_X = 0.1226
# 28/12: "unitree" = a física do unitree_mujoco (opções padrão do MuJoCo: dt 2 ms, Euler, cone piramidal,
# impratio 1, sem ar; dedos com motor de TORQUE e o PD do Dex3 calculado aqui, como a ponte do SDK);
# "nvidia" = como a cena do RoboCasa veio (impratio 20, cone elíptico, densidade/viscosidade, dedos de posição)
FISICA = "nvidia"
OBJETOS_XML = AQUI.parents[1] / "unitree-g1-mujoco/cena_v2/objetos/objetos_cafe.xml"
# 28/12: posições (x, y sobre o tampo, yaw em graus) dos objetos medidos (desenhos técnicos de 15/09/2026),
# no arranjo da foto mesa_cafe.jpg: chaleira na base à direita, pote de café marrom (com a tampa) à esquerda
OBJETOS_POS = {"base_eletrica": (0.52, -0.36, 0), "chaleira": (0.52, -0.36, -90), "pote": (0.40, 0.22, 0),
               "tampa": (0.40, 0.22, 0), "scoop": (0.27, 0.30, 90), "pote_branco": (0.56, 0.32, 0)}
CANECA_Z = 0.045     # meia altura da caneca (90 mm no desenho CAN-001)
# 25/11: SEM câmeras de punho na simulação (o punho simulado não se parece com o real; o modelo aprende pela cabeça,
# e nos dados de simulação os punhos entram como câmera AUSENTE). True = volta com os suportes D435.
PUNHOS_CAM = False
# 26/11: aparência da mesa e luz (o gerador de dataset sorteia por episódio: sorteia_aparencia)
MESA_ESTILO = {"tipo": "cor", "rgba": "0.78 0.78 0.76 1"}
LUZ = {}
MADEIRA_PNG = str(NVIDIA_XML.parent / "assets/lab_table_Image_0.png")   # 28/12: vem junto da cena_v2 do repositório


def sorteia_aparencia(rng, tampo=(0.765, 0.805)):
    """Domínio aleatório da cena: altura do tampo, textura/cor da mesa e intensidade/posição da luz."""
    global TAMPO_Z, MESA_ESTILO, LUZ
    TAMPO_Z = float(rng.uniform(*tampo))
    c = lambda lo, hi: " ".join(f"{v:.2f}" for v in rng.uniform(lo, hi, 3))
    tipo = rng.choice(["cor", "cor", "madeira", "xadrez", "salpicado"])
    if tipo == "cor":
        base = rng.choice([[0.86, 0.86, 0.84], [0.72, 0.72, 0.72], [0.82, 0.76, 0.62], [0.70, 0.75, 0.80], [0.55, 0.55, 0.57]])
        MESA_ESTILO = {"tipo": "cor", "rgba": " ".join(f"{min(1, v + rng.uniform(-0.04, 0.04)):.2f}" for v in base) + " 1"}
    elif tipo == "madeira":
        k = rng.uniform(0.75, 1.0)
        MESA_ESTILO = {"tipo": "madeira", "rgba": f"{k:.2f} {k:.2f} {k:.2f} 1"}
    else:
        b = rng.uniform(0.55, 0.9)
        MESA_ESTILO = {"tipo": tipo, "rgb1": f"{b:.2f} {b:.2f} {b - 0.03:.2f}",
                       "rgb2": c(b - 0.15, b - 0.05), "repete": f"{rng.integers(3, 10)} {rng.integers(3, 10)}"}
    v = rng.uniform(0.18, 0.45)
    LUZ = {"difusa": f"{v:.2f} {v:.2f} {v:.2f}",
           "pos": f"{rng.uniform(-0.3, 0.8):.2f} {rng.uniform(-1.2, 0.6):.2f} {rng.uniform(1.8, 2.6):.2f}"}
    return {"tampo": TAMPO_Z, "mesa": MESA_ESTILO, "luz": LUZ}
# 25/11: coador 1,23x o da cena antiga (0,195 -> 0,24): o funil começa a ~12 cm da base e a caneca (9,6 cm) passa
# embaixo, como no real (na escala antiga ela batia na boca do funil ao descer)
ESC_COADOR = 0.24
K = ESC_COADOR / 0.195
# D435 da cabeça: cor 16:9 com ~69,4° na horizontal -> fovy de 640x360
FOVY_CABECA = float(np.degrees(2 * np.arctan(np.tan(np.radians(69.4 / 2)) * 360 / 640)))

# faixas de sorteio (m, frame da pelvis: x frente, y esquerda) — caneca à direita (mão direita), coador à frente/esq.
# 25/11: faixas do mapa de alcance da mão direita EM PÉ com a cintura só girando (yaw): além disso a IK não chega
FAIXA_CANECA = ((0.29, 0.43), (-0.23, -0.07))          # caixa alcançável (mapa de alcance)
# 26/11: caneca sorteada num DISCO em volta da mão direita (dentro da caixa alcançável); coador num lugar fixo com
# uma variação pequena
CENTRO_CANECA, RAIO_CANECA = (0.36, -0.15), 0.075
COADOR_NOMINAL, VARIA_COADOR = (0.46, 0.07), 0.03


# ─────────────────────────── cena ───────────────────────────
def _sub(pai, tag, **at):
    return ET.SubElement(pai, tag, {k: str(v) for k, v in at.items()})


def _camera_punho(corpo, lado):
    """Os suportes das D435 dos punhos, copiados do g1_29dof_with_hand_wla.xml (em relação ao wrist_yaw_link)."""
    if lado == "left":
        sup = _sub(corpo, "body", name="suporte_punho_esquerdo", pos="0.085 -0.0063 0.0538", euler="0.829 0.0436 0.1309")
        d435 = _sub(sup, "body", name="d435_punho_esquerdo", pos="0 0 0", euler="1.6313 0.0138 0.1054")
    else:
        sup = _sub(corpo, "body", name="suporte_punho_direito", pos="0.07 0 0.06", euler="-0.7854 -0.0873 0")
        d435 = _sub(sup, "body", name="d435_punho_direito", pos="0 0 0", euler="-1.6475 0.0085 -0.0176")
    # caixinha da câmera (só visual: 9 x 2,5 x 2,5 cm, a lente olha para -x do body -> a camera tem euler 0 pi 0)
    # grupo 2: aparece na vista de fora, mas as câmeras do robô não a veem (a D435 real não vê a própria carcaça)
    _sub(d435, "geom", type="box", size="0.0125 0.045 0.0125", pos="0.012 0 0", rgba="0.08 0.08 0.08 1",
         contype=0, conaffinity=0, group=2, mass=0)
    _sub(d435, "camera", name=f"wrist_{lado}", pos="0.0325 0 0", euler="0 3.14159 0", fovy=42)


def monta_xml(caneca_xy, coador_xy, cabeca_pitch_graus=0.0):
    raiz = ET.parse(NVIDIA_XML).getroot()
    # 28/12: malhas/texturas relativas ao XML (from_xml_string resolveria pelo diretório atual)
    comp = raiz.find("compiler")
    for k in ("meshdir", "texturedir"):
        if comp.get(k) and not os.path.isabs(comp.get(k)):
            comp.set(k, str(NVIDIA_XML.parent / comp.get(k)))
    asset, mundo = raiz.find("asset"), raiz.find("worldbody")
    # 1) fora: maçã, prato e as DUAS mesas da NVIDIA (a nossa entra na altura do real)
    for b in list(mundo):
        if b.tag == "body" and b.get("name") in ("apple_main", "plate_main", "table_target_main", "table_main"):
            mundo.remove(b)
    for sec in ("contact", "equality", "sensor"):
        s = raiz.find(sec)
        if s is not None:
            for e in list(s):
                if any("apple" in (e.get(k) or "") or "plate" in (e.get(k) or "") for k in e.keys()):
                    s.remove(e)
    # 2) mesa: material conforme MESA_ESTILO (26/11: varia por episódio no gerador de dataset, para generalizar)
    est = MESA_ESTILO
    if est["tipo"] == "madeira":
        _sub(asset, "texture", name="tex_mesa", type="2d", file=MADEIRA_PNG)
        _sub(asset, "material", name="mesa_branca", texture="tex_mesa", texuniform="true", texrepeat="2 2",
             rgba=est.get("rgba", "1 1 1 1"), specular="0.1", shininess="0.1")
    elif est["tipo"] in ("xadrez", "salpicado"):
        extra = dict(builtin="checker", rgb1=est["rgb1"], rgb2=est["rgb2"], width=512, height=512) if est["tipo"] == "xadrez" \
            else dict(builtin="flat", mark="random", random="0.03", rgb1=est["rgb1"], markrgb=est["rgb2"], width=512, height=512)
        _sub(asset, "texture", name="tex_mesa", type="2d", **extra)
        _sub(asset, "material", name="mesa_branca", texture="tex_mesa", texuniform="true",
             texrepeat=est.get("repete", "6 6"), specular="0.05", shininess="0.05")
    else:
        _sub(asset, "material", name="mesa_branca", rgba=est.get("rgba", "0.78 0.78 0.76 1"), specular="0.05", shininess="0.05")
    for g in mundo.iter("geom"):
        if g.get("material") == "table_PBR_Material":
            g.set("material", "mesa_branca")
    # mesa branca nossa: tampo MESA_TAMANHO (era 0,74 x 1,17 m, o da lab_table), 4 cm de espessura, pernas até o chão
    hx, hy = MESA_TAMANHO[0] / 2, MESA_TAMANHO[1] / 2
    mx, my = MESA_FRENTE_X + hx, -0.006
    mesa = _sub(mundo, "body", name="mesa", pos=f"{mx} {my} 0")
    _sub(mesa, "geom", name="mesa_tampo", type="box", size=f"{hx} {hy} 0.02", pos=f"0 0 {TAMPO_Z - 0.02}",
         material="mesa_branca", friction="1 0.005 0.0001", group=1)
    alt_perna = (TAMPO_Z - 0.04) / 2
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        _sub(mesa, "geom", name=f"mesa_perna_{i}", type="box", size=f"0.022 0.022 {alt_perna:.4f}",
             pos=f"{sx * (hx - 0.05)} {sy * (hy - 0.05)} {alt_perna:.4f}", rgba="0.75 0.75 0.75 1", group=1)
    # 3) caneca e coador (malhas do nosso repositório)
    _sub(asset, "mesh", name="mesh_copo", file=str(ASSETS / "copo_texturizado.obj"))
    _sub(asset, "mesh", name="mesh_coador", file=str(ASSETS / "coador.obj"), scale=f"{ESC_COADOR} {ESC_COADOR} {ESC_COADOR}")
    _sub(asset, "texture", name="tex_coador", type="2d", file=str(ASSETS / "coador_textura.png"))
    _sub(asset, "material", name="mat_coador", texture="tex_coador", specular="0.3", shininess="0.3")
    _sub(asset, "material", name="mat_caneca", rgba="0.97 0.97 0.97 1", specular="0.4", shininess="0.5")
    cx, cy = caneca_xy
    caneca = _sub(mundo, "body", name="caneca", pos=f"{cx} {cy} {TAMPO_Z + CANECA_Z}")
    _sub(caneca, "freejoint", name="junta_caneca")
    _sub(caneca, "geom", name="visual_caneca", type="mesh", mesh="mesh_copo", material="mat_caneca", contype=0,
         conaffinity=0, group=1, density=0, euler="1.5708 -1.5708 0", pos="0 0.013 -0.045")
    _sub(caneca, "geom", name="colisao_caneca", type="cylinder", size=f"0.040 {CANECA_Z}", rgba="0.95 0.35 0.2 0.6", mass="0.28",
         condim=4, friction="1.6 0.1 0.005", solimp="0.95 0.99 0.001", solref="0.004 1", group=3)
    # a alça da malha aponta para +y (medido: sonda_alca); a caixa estava em -y por engano e a palma batia nela
    _sub(caneca, "geom", name="colisao_alca", type="box", size="0.006 0.018 0.035", pos="0 0.057 -0.006",
         rgba="0.95 0.35 0.2 0.6", mass="0.02", condim=4, friction="1 0.1 0.005", group=3)
    # coador: MOCAP (o sorteio o move sem física) com colisão na base, na haste e na boca do funil;
    # a malha é centralizada pelo MuJoCo -> sobe 0,088 para a base ficar em z = 0 do body
    ox, oy = coador_xy
    # girado 90°: a haste (no -y da malha) fica no FUNDO (+x): a mão chega pela direita e a alça da caneca (+y) entra
    # livre embaixo do funil
    coador = _sub(mundo, "body", name="coador", mocap="true", pos=f"{ox} {oy} {TAMPO_Z}", quat="0.7071068 0 0 0.7071068")
    if OBJETOS_XML.exists():
        # 28/12: coador nas medidas do SUP-001 (base 80, haste 205, filtro 70): visuais da cena Ψ0; a haste da Ψ0
        # fica em -x do corpo -> gira 180° para ela ir para o FUNDO (+x), como antes; colisão só na haste
        frag = _objetos_medidos(asset)
        giro = _sub(coador, "body", name="coador_medido", quat="0 0 0 1")
        for g in frag["coador"].findall("geom"):
            if g.get("contype") == "0":
                giro.append(g)
        _sub(giro, "geom", name="coador_haste", type="box", size="0.004 0.004 0.0985", pos="-0.0395 0 0.1035",
             rgba=cor_col(), group=3)
    else:
        _sub(coador, "geom", name="visual_coador", type="mesh", mesh="mesh_coador", material="mat_coador",
             pos="0 0 0", contype=0, conaffinity=0, group=1)   # a malha já tem a base em z = 0
    cor = "0.95 0.35 0.2 0.6"
    # 25/11: base e boca do funil SEM colisão (barravam a caneca ao entrar embaixo do funil); só a haste colide
    _sub(coador, "geom", name="coador_base", type="cylinder", size=f"{0.052 * K:.4f} {0.004 * K:.4f}",
         pos=f"0 {0.0045 * K:.4f} {0.004 * K:.4f}", rgba=cor, group=3, contype=0, conaffinity=0)
    if not OBJETOS_XML.exists():
        _sub(coador, "geom", name="coador_haste", type="box", size=f"{0.011 * K:.4f} {0.004 * K:.4f} {0.045 * K:.4f}",
             pos=f"{-0.006 * K:.4f} {-0.047 * K:.4f} {0.05 * K:.4f}", rgba=cor, group=3)
    _objetos_extra(asset, mundo)
    _sub(coador, "geom", name="coador_boca", type="cylinder", size=f"{0.048 * K:.4f} {0.01 * K:.4f}",
         pos=f"0 {0.002 * K:.4f} {0.186 * K:.4f}", rgba=cor, group=3, contype=0, conaffinity=0)
    # 4) câmeras: cabeça = a D435 original do G1 (robot0_rs_egoview) com o fovy da cor 16:9; punhos = os suportes
    for b in mundo.iter("body"):
        n = b.get("name")
        if n == "robot0_torso_link":
            for c in b.findall("camera"):
                if c.get("name") == "robot0_rs_egoview":
                    # --cabeca-pitch-graus: + levanta a lente (gira em torno do x da câmera), para casar com o real
                    q = np.array([float(x) for x in c.get("quat").split()])
                    dq = np.zeros(4)
                    mujoco.mju_axisAngle2Quat(dq, np.array([1.0, 0, 0]), np.radians(cabeca_pitch_graus))
                    qn = np.zeros(4)
                    mujoco.mju_mulQuat(qn, q, dq)
                    _sub(b, "camera", name="cabeca_d435", pos=c.get("pos"), quat=" ".join(f"{x:.6f}" for x in qn),
                         fovy=f"{FOVY_CABECA:.2f}")
        elif n in ("robot0_left_wrist_yaw_link", "robot0_right_wrist_yaw_link") and PUNHOS_CAM:
            _camera_punho(b, "left" if "left" in n else "right")
    # 5) luz de sala (a da NVIDIA é uma só, de cima e sem sombra)
    _sub(mundo, "light", pos=LUZ.get("pos", "0.3 -0.8 2.2"), dir="0.1 0.4 -1", directional="false",
         diffuse=LUZ.get("difusa", "0.3 0.3 0.3"), castshadow="true")
    vis = raiz.find("visual")
    if vis is None:
        vis = _sub(raiz, "visual")
    g = vis.find("global")
    if g is None:
        g = _sub(vis, "global")
    g.set("offwidth", "1280")
    g.set("offheight", "720")
    if FISICA == "unitree":
        _fisica_unitree(raiz)
    return ET.tostring(raiz, encoding="unicode")


def cor_col():
    return "0.95 0.35 0.2 0.6"


_FRAG = {}


def _objetos_medidos(asset):
    """Lê o objetos_cafe.xml (chaleira, base, potes, tampa, colher e coador medidos, da cena Ψ0) uma vez por XML
    montado: põe as malhas/materiais no <asset> e devolve os corpos por nome."""
    if id(asset) in _FRAG:
        return _FRAG[id(asset)]
    fr = ET.parse(OBJETOS_XML).getroot()
    pasta = OBJETOS_XML.parent / "assets"
    for e in fr.find("asset"):
        e = copy.deepcopy(e)
        if e.get("file"):
            e.set("file", str(pasta / e.get("file")))
        asset.append(e)
    _FRAG.clear()
    _FRAG[id(asset)] = {b.get("name"): b for b in fr.find("worldbody").findall("body")}
    return _FRAG[id(asset)]


def _objetos_extra(asset, mundo):
    """28/12: os outros objetos da mesa nas medidas reais: base de carregamento (BAS-001, Ø160), jarra/chaleira
    (JAR-001, 232 de altura), pote de café marrom (PAC-001A, Ø110 x 60) com a tampa (TAM-001), a colher
    (PAB-003, 120) e o pote de açúcar branco (PAB-001, Ø90/102 x 50) com a tampa (PAB-002, Ø95 x 40)."""
    if not OBJETOS_XML.exists():
        return
    frag = _objetos_medidos(asset)
    for nome in ("base_eletrica", "chaleira", "pote", "tampa", "scoop"):
        x, y, yaw = OBJETOS_POS[nome]
        b = copy.deepcopy(frag[nome])
        dz = float(b.get("pos").split()[2])
        b.set("pos", f"{x} {y} {TAMPO_Z + dz:.4f}")
        b.set("quat", " ".join(f"{v:.6f}" for v in (np.cos(np.radians(yaw) / 2), 0, 0, np.sin(np.radians(yaw) / 2))))
        mundo.append(b)
    # pote de açúcar branco: paredes inclinadas (Ø90 embaixo -> Ø102 em cima, 50 de altura, 2 mm), fundo e tampa
    x, y, _ = OBJETOS_POS["pote_branco"]
    _sub(asset, "material", name="plastico_branco_pote", rgba="0.94 0.94 0.92 1", specular="0.3", shininess="0.4")
    pb = _sub(mundo, "body", name="pote_branco", pos=f"{x} {y} {TAMPO_Z}")
    _sub(pb, "freejoint", name="junta_pote_branco")
    _sub(pb, "geom", name="pote_branco_fundo", type="cylinder", size="0.045 0.0015", pos="0 0 0.0015",
         material="plastico_branco_pote", mass="0.02", condim=4)
    n, h, r0, r1 = 24, 0.050, 0.045, 0.051
    inc = np.arctan2(r1 - r0, h)
    for i in range(n):
        a = 2 * np.pi * i / n
        rm = (r0 + r1) / 2
        q = np.zeros(4)
        # gira em z (a) e inclina para fora em torno do eixo tangente
        qa = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
        qi = np.array([np.cos(inc / 2), 0, np.sin(inc / 2), 0])   # topo para fora (Ø90 -> Ø102)
        mujoco.mju_mulQuat(q, qa, qi)
        _sub(pb, "geom", name=f"pote_branco_parede_{i:02d}", type="box",
             size=f"0.001 {np.pi * rm / n * 1.08:.4f} {h / 2 / np.cos(inc):.4f}",
             pos=f"{rm * np.cos(a):.4f} {rm * np.sin(a):.4f} {h / 2:.4f}", quat=" ".join(f"{v:.6f}" for v in q),
             material="plastico_branco_pote", mass="0.004", condim=4)
    tb = _sub(mundo, "body", name="tampa_branca", pos=f"{x} {y} {TAMPO_Z + h}")
    _sub(tb, "freejoint", name="junta_tampa_branca")
    _sub(tb, "geom", name="tampa_branca_disco", type="cylinder", size="0.0475 0.015", pos="0 0 0.015",
         material="plastico_branco_pote", mass="0.035", condim=4)
    # aba de apoio (só colisão): a tampa (Ø95) assenta na borda da boca (Ø102) em vez de cair para dentro
    _sub(tb, "geom", name="tampa_branca_aba", type="cylinder", size="0.0515 0.001", pos="0 0 0.001",
         rgba="0 0 0 0", group=3, mass="0.001", condim=4)
    _sub(tb, "geom", name="tampa_branca_puxador", type="cylinder", size="0.010 0.005", pos="0 0 0.035",
         material="plastico_branco_pote", mass="0.005", condim=4)


def _fisica_unitree(raiz):
    """Como o unitree_mujoco (unitree_robots/g1): sem <option> (padrões do MuJoCo), juntas dos dedos com o
    damping/armature/frictionloss do g1_29dof_with_hand (finger_motor) e atuadores dos dedos = motor de torque."""
    op = raiz.find("option")
    if op is not None:
        for k in ("impratio", "density", "viscosity", "cone", "timestep", "integrator"):
            op.attrib.pop(k, None)
    for j in raiz.iter("joint"):
        if "_hand_" in (j.get("name") or ""):
            j.set("damping", "0.05")
            j.set("armature", "0.01")
            j.set("frictionloss", "0.1")
    for g in raiz.find("actuator"):
        if "_hand_" in (g.get("name") or ""):
            fr = g.get("forcerange", "-2.45 2.45")
            for k in ("biastype", "biasprm", "gainprm", "forcelimited", "forcerange"):
                g.attrib.pop(k, None)
            g.set("ctrlrange", fr)
            g.set("ctrllimited", "true")


def sorteia(rng, separacao=0.17):
    while True:
        r, th = RAIO_CANECA * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)   # uniforme na área do disco
        c = [CENTRO_CANECA[0] + r * np.cos(th), CENTRO_CANECA[1] + r * np.sin(th)]
        if not (FAIXA_CANECA[0][0] <= c[0] <= FAIXA_CANECA[0][1] and FAIXA_CANECA[1][0] <= c[1] <= FAIXA_CANECA[1][1]):
            continue
        o = [COADOR_NOMINAL[0] + rng.uniform(-VARIA_COADOR, VARIA_COADOR),
             COADOR_NOMINAL[1] + rng.uniform(-VARIA_COADOR, VARIA_COADOR)]
        if np.hypot(c[0] - o[0], c[1] - o[1]) >= separacao:
            return c, o


# ─────────────────────────── robô ───────────────────────────
class Robo:
    """Estado + controle do G1 da NVIDIA com as regras da ponte v3 (pânico, limites de velocidade e kp).
    Índices 0..11 = pernas (fixas no modelo: só aparecem no lowstate); 12..28 = cintura e braços (motores)."""

    def __init__(self, m, d, a):
        self.m, self.d, self.a = m, d, a
        self.lock = threading.Lock()
        nomes = NOMES[12:]
        self.qadr = np.array([m.joint("robot0_" + n).qposadr[0] for n in nomes])
        self.vadr = np.array([m.joint("robot0_" + n).dofadr[0] for n in nomes])
        self.act = np.array([m.actuator("robot0_" + n).id for n in nomes])
        jn = {l: [f"gripper0_{l}_{l}_hand_{n}_joint" for n in MAO_SDK[l]] for l in MAO_SDK}
        self.mao_q = {l: np.array([m.joint(j).qposadr[0] for j in jn[l]]) for l in MAO_SDK}
        self.mao_v = {l: np.array([m.joint(j).dofadr[0] for j in jn[l]]) for l in MAO_SDK}
        self.mao_act = {l: np.array([m.actuator(j).id for j in jn[l]]) for l in MAO_SDK}
        self.caneca_q = m.joint("junta_caneca").qposadr[0]
        self.coador_mocap = m.body("coador").mocapid[0]
        self.kp = np.full(17, 60.0)
        self.kd = np.full(17, 2.0)
        self.kp[:3], self.kd[:3] = 150.0, 5.0
        self.reinicia()

    def reinicia(self, caneca_xy=None, coador_xy=None):
        m, d = self.m, self.d
        with self.lock:
            d.qpos[self.qadr] = Q_GRAV
            d.qvel[:] = 0
            for l in MAO_SDK:
                d.qpos[self.mao_q[l]] = 0.0
            if caneca_xy is not None:
                d.qpos[self.caneca_q:self.caneca_q + 7] = [caneca_xy[0], caneca_xy[1], TAMPO_Z + CANECA_Z, 1, 0, 0, 0]
            if coador_xy is not None:
                d.mocap_pos[self.coador_mocap] = [coador_xy[0], coador_xy[1], TAMPO_Z]
            mujoco.mj_forward(m, d)
            self.alvo = Q_GRAV.copy()
            self.alvo_cmd = Q_GRAV.copy()
            self.mao_alvo = {l: np.zeros(7) for l in MAO_SDK}
            self.mao_alvo_cmd = {l: np.zeros(7) for l in MAO_SDK}
            self.mao_kp = {l: np.full(7, 1.5) for l in MAO_SDK}
            self.mao_kd = {l: np.full(7, 0.2) for l in MAO_SDK}
            self.panico, self.motivo = False, ""
            self.n_cmd = 0

    # ── comandos (threads ZMQ) ──
    def lowcmd(self, msg):
        mc = msg.get("data", msg).get("motor_cmd", [])
        with self.lock:
            if self.panico:
                return
            for i in range(12, 29):
                c = mc[i] if i < len(mc) else None
                if c and c.get("mode", 0) == 1:
                    k = i - 12
                    self.alvo_cmd[k] = float(c["q"])
                    teto = 1e9 if i < 15 else (self.a.kp_punho if i in PUNHOS else self.a.kp_braco)
                    self.kp[k], self.kd[k] = min(float(c["kp"]), teto), float(c["kd"])
            self.n_cmd += 1

    def handcmd(self, msg):
        lado = "left" if "left" in msg.get("topic", "") else "right"
        mc = msg["data"]["motor_cmd"]
        with self.lock:
            if not self.panico:
                self.mao_alvo_cmd[lado] = np.array([float(c["q"]) for c in mc[:7]])
                self.mao_kp[lado] = np.array([float(c.get("kp", 1.5)) for c in mc[:7]])
                self.mao_kd[lado] = np.array([float(c.get("kd", 0.2)) for c in mc[:7]])

    def rearme(self, msg):
        with self.lock:
            if msg.get("panico"):
                self.panico, self.motivo = True, "software"
                self.alvo_cmd = self.d.qpos[self.qadr].copy()
                self.alvo = self.alvo_cmd.copy()
                for l in MAO_SDK:
                    self.mao_alvo_cmd[l] = self.d.qpos[self.mao_q[l]].copy()
                print("🛑 [sim] pânico: tudo congelado", flush=True)
            elif msg.get("rearmar"):
                self.panico, self.motivo = False, ""
                print("🔓 [sim] rearmado", flush=True)

    # ── física ──
    def passo(self):
        m, d, a = self.m, self.d, self.a
        dt = m.opt.timestep
        with self.lock:
            lim = a.vel_braco * dt
            self.alvo += np.clip(self.alvo_cmd - self.alvo, -lim, lim)
            for l in MAO_SDK:
                self.mao_alvo[l] += np.clip(self.mao_alvo_cmd[l] - self.mao_alvo[l], -a.vel_mao * dt, a.vel_mao * dt)
            q, v = d.qpos[self.qadr], d.qvel[self.vadr]
            tau = self.kp * (self.alvo - q) - self.kd * v
            if a.comp_gravidade:
                tau += a.comp_gravidade * d.qfrc_bias[self.vadr]
            d.ctrl[self.act] = tau
            for l in MAO_SDK:
                if FISICA == "unitree":   # Dex3: motor de torque, PD como o SDK (kp/kd do comando)
                    qm, vm = d.qpos[self.mao_q[l]], d.qvel[self.mao_v[l]]
                    d.ctrl[self.mao_act[l]] = self.mao_kp[l] * (self.mao_alvo[l] - qm) - self.mao_kd[l] * vm
                else:              # mãos da NVIDIA: atuadores de POSIÇÃO
                    d.ctrl[self.mao_act[l]] = self.mao_alvo[l]
        mujoco.mj_step(m, d)

    # ── mensagens de estado ──
    def lowstate(self):
        d = self.d
        q = np.concatenate([Q_PERNAS, d.qpos[self.qadr]])
        v = np.concatenate([np.zeros(12), d.qvel[self.vadr]])
        tau = np.concatenate([np.zeros(12), d.actuator_force[self.act]])
        ms = [{"q": float(q[i]), "dq": float(v[i]), "tau_est": float(tau[i]), "temperature": [35, 35], "mode": 1}
              for i in range(29)] + [{"q": 0.0, "dq": 0.0, "tau_est": 0.0, "temperature": [0, 0], "mode": 0}] * 6
        return {"topic": "rt/lowstate", "data": {"mode_pr": 0, "mode_machine": 5, "motor_state": ms, "imu_state": {
            "quaternion": [1.0, 0, 0, 0], "gyroscope": [0.0] * 3, "accelerometer": [0, 0, 9.81], "rpy": [0.0] * 3,
            "temperature": 35.0}}}

    def maostate(self, lado):
        q, v = self.d.qpos[self.mao_q[lado]], self.d.qvel[self.mao_v[lado]]
        return {"topic": f"rt/dex3/{lado}/state", "data": {"side": lado, "motor_state": [
            {"q": float(q[k]), "dq": float(v[k]), "tau_est": 0.0} for k in range(7)], "press_sensor_state": []}}


def servidor_zmq(robo, parar):
    ctx = zmq.Context.instance()

    def pub(porta):
        s = ctx.socket(zmq.PUB)
        s.setsockopt(zmq.SNDHWM, 5)
        s.bind(f"tcp://0.0.0.0:{porta}")
        return s

    low, maos, modo, panico = pub(6001), pub(6002), pub(6004), pub(6007)
    puxa = {}
    for porta, fn in ((6000, robo.lowcmd), (6003, robo.handcmd), (6006, robo.rearme)):
        s = ctx.socket(zmq.PULL)
        s.bind(f"tcp://0.0.0.0:{porta}")
        puxa[s] = fn
    poller = zmq.Poller()
    for s in puxa:
        poller.register(s, zmq.POLLIN)

    def recebe():
        while not parar.is_set():
            for s, _ in poller.poll(50):
                try:
                    puxa[s](json.loads(s.recv(zmq.NOBLOCK).decode("utf-8")))
                except Exception as e:  # noqa: BLE001
                    print(f"[sim] comando inválido: {e}", flush=True)

    threading.Thread(target=recebe, daemon=True).start()
    t_modo = 0.0
    while not parar.is_set():
        with robo.lock:
            ls = robo.lowstate()
            ms = [robo.maostate(l) for l in ("left", "right")]
            pan = {"panico": robo.panico, "motivo": robo.motivo, "gpio": "ok", "botao_ok": True,
                   "botao_solto_s": 0.0, "descartados": 0, "vel_braco": robo.a.vel_braco,
                   "kp_braco": robo.a.kp_braco, "kp_punho": robo.a.kp_punho, "t": time.time(), "sim": True}
        low.send(json.dumps(ls).encode("utf-8"))
        for x in ms:
            maos.send(json.dumps(x).encode("utf-8"))
        panico.send(json.dumps(pan).encode("utf-8"))
        if time.time() - t_modo > 0.5:
            modo.send(json.dumps({"robot_mode": "loco"}).encode("utf-8"))
            t_modo = time.time()
        time.sleep(0.01)


# ─────────────────────────── câmeras ───────────────────────────
def colore_prof(Z, faixa=(0.3, 1.2)):
    """= cameras_wla_server.colore_prof: TURBO de 1/Z em 0,3-1,2 m, sem medida = preto (RGB)."""
    perto, longe = faixa
    ok = np.isfinite(Z) & (Z > 0)
    v = (1.0 / np.where(ok, Z, np.inf) - 1.0 / longe) / (1.0 / perto - 1.0 / longe)
    u8 = (np.clip(v, 0, 1) * 255).astype(np.uint8)
    rgb = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)[:, :, ::-1]
    rgb[~ok] = 0
    return np.ascontiguousarray(rgb)


def largo(img):
    """16:9 com a largura inteira em 640 e faixas pretas em cima e embaixo até 480 (enquadramento "largo")."""
    nh = int(round(img.shape[0] * W / img.shape[1]))
    img = cv2.resize(img, (W, nh), interpolation=cv2.INTER_AREA if img.ndim == 3 else cv2.INTER_NEAREST)
    topo = (H - nh) // 2
    return cv2.copyMakeBorder(img, topo, H - nh - topo, 0, 0, cv2.BORDER_CONSTANT, value=0)


def opcao_visual(carcacas=True):
    """Só o que é para VER: na NVIDIA a colisão do robô e da mesa fica no grupo 0 (verde/azul/translúcido) e a
    malha visual no 1; os nossos geoms de colisão ficam no 3."""
    o = mujoco.MjvOption()
    o.geomgroup[:] = [0, 1, 1 if carcacas else 0, 0, 0, 0]
    return o


class Cameras:
    def __init__(self, m, a):
        self.a, self.opt = a, opcao_visual(carcacas=False)
        self.r_cab = mujoco.Renderer(m, height=360, width=640)
        self.r_prof = mujoco.Renderer(m, height=360, width=640)
        self.r_prof.enable_depth_rendering()
        self.r_punho = mujoco.Renderer(m, height=H, width=W) if PUNHOS_CAM else None

    def renderiza(self, d):
        self.r_cab.update_scene(d, camera="cabeca_d435", scene_option=self.opt)
        cab = cv2.cvtColor(self.r_cab.render(), cv2.COLOR_RGB2BGR)
        self.r_prof.update_scene(d, camera="cabeca_d435", scene_option=self.opt)
        Z = self.r_prof.render().astype(np.float32)
        Z[Z > 5.0] = np.nan                     # fundo (o "sem medida" da D435)
        prof = cv2.cvtColor(colore_prof(Z), cv2.COLOR_RGB2BGR)
        out = {"head_stereo_left": largo(cab), "head_depth": largo(prof)}
        for lado in (("left", "right") if PUNHOS_CAM else ()):
            self.r_punho.update_scene(d, camera=f"wrist_{lado}", scene_option=self.opt)
            img = cv2.cvtColor(self.r_punho.render(), cv2.COLOR_RGB2BGR)
            if lado == "right" and self.a.punho_dir_girado:
                img = cv2.rotate(img, cv2.ROTATE_180)
            out[f"wrist_{lado}"] = img
        return out


def publica_cameras(fila, parar):
    ctx = zmq.Context.instance()
    s = ctx.socket(zmq.PUB)
    s.setsockopt(zmq.SNDHWM, 2)
    s.bind("tcp://0.0.0.0:5555")
    while not parar.is_set():
        try:
            imgs, t = fila.get(timeout=0.5)
        except queue.Empty:
            continue
        env = {k: base64.b64encode(cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode("ascii")
               for k, v in imgs.items()}
        s.send_multipart([json.dumps({"images": env, "timestamps": {k: t for k in env},
                                      "servidor": {"versao": "sim_cafe_v2", "config": "MuJoCo NVIDIA G1"}}).encode("utf-8")])


# ─────────────────────────── página ───────────────────────────
VISTA = {"az": 200.0, "el": -22.0, "dist": 1.7, "look": [0.35, 0.0, 0.85]}
QUADROS = {}
PEDIDOS = queue.Queue()
TRAVA_WEB = threading.Lock()
PAGINA = """<!doctype html><html lang="pt-br"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Café v2 (G1 NVIDIA)</title><style>
:root{color-scheme:dark}body{margin:0;background:#15171c;color:#dde;font:14px system-ui}
h1{font-size:16px;margin:10px 14px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
button{background:#2b3140;color:#eef;border:1px solid #445;border-radius:6px;padding:6px 12px;cursor:pointer;font:inherit}
#fora{width:100%;max-width:1280px;display:block;margin:0 auto;cursor:grab;user-select:none}
.grade{display:grid;grid-template-columns:repeat(2,1fr);gap:6px;padding:6px;max-width:1280px;margin:0 auto}
.grade div{text-align:center}.grade img{width:100%;display:block;background:#000}p{margin:4px 14px;color:#99a}
@media(max-width:700px){.grade{grid-template-columns:repeat(2,1fr)}}</style>
<h1>Café v2 — G1 da NVIDIA (MuJoCo na PGX) <button onclick="fetch('/sorteia')">🎲 sortear caneca e coador</button>
<button onclick="fetch('/colisao')">👁 mostrar/ocultar colisão</button></h1>
<p>Arraste para girar · roda do mouse = zoom · botão direito arrastando = mover o alvo</p>
<img id="fora" draggable="false">
<div class="grade"><div><img id="head_stereo_left">cabeça (D435)</div><div><img id="head_depth">cabeça: profundidade</div>
</div>
<script>
const ids=["fora","head_stereo_left","head_depth"];
function laco(id){const im=document.getElementById(id);im.onload=im.onerror=()=>setTimeout(()=>{im.src="/jpg/"+id+"?"+Date.now()},id=="fora"?50:150);im.src="/jpg/"+id+"?"+Date.now();}
ids.forEach(laco);
const f=document.getElementById("fora");let arr=null;
f.oncontextmenu=e=>e.preventDefault();
f.onmousedown=e=>{arr={x:e.clientX,y:e.clientY,b:e.button}};window.onmouseup=()=>arr=null;
window.onmousemove=e=>{if(!arr)return;const dx=e.clientX-arr.x,dy=e.clientY-arr.y;arr.x=e.clientX;arr.y=e.clientY;
 fetch(arr.b==2?`/orbita?px=${dx}&py=${dy}`:`/orbita?daz=${-dx*0.4}&del=${-dy*0.4}`)};
f.onwheel=e=>{e.preventDefault();fetch(`/orbita?ddist=${e.deltaY>0?0.1:-0.1}`)};
</script></html>"""


def servidor_web(porta):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    class Hd(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _manda(self, corpo, tipo):
            self.send_response(200)
            self.send_header("Content-Type", tipo)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(corpo)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                return self._manda(PAGINA.encode("utf-8"), "text/html; charset=utf-8")
            if u.path.startswith("/jpg/"):
                with TRAVA_WEB:
                    b = QUADROS.get(u.path[5:])
                if b is None:
                    self.send_response(404)
                    return self.end_headers()
                return self._manda(b, "image/jpeg")
            if u.path in ("/sorteia", "/colisao"):
                PEDIDOS.put(u.path[1:])
                return self._manda(b"ok", "text/plain")
            if u.path == "/orbita":
                q = {k: float(v[0]) for k, v in parse_qs(u.query).items()}
                with TRAVA_WEB:
                    VISTA["az"] += q.get("daz", 0.0)
                    VISTA["el"] = float(np.clip(VISTA["el"] + q.get("del", 0.0), -89, 89))
                    VISTA["dist"] = float(np.clip(VISTA["dist"] * (1 + q.get("ddist", 0.0)), 0.3, 8.0))
                    if "px" in q or "py" in q:
                        az = np.radians(VISTA["az"])
                        k = 0.0015 * VISTA["dist"]
                        VISTA["look"][0] += k * (q.get("px", 0) * np.sin(az))
                        VISTA["look"][1] += k * (-q.get("px", 0) * np.cos(az))
                        VISTA["look"][2] += k * q.get("py", 0)
                return self._manda(b"ok", "text/plain")
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("0.0.0.0", porta), Hd)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"🌐 vista da simulação em http://0.0.0.0:{porta}", flush=True)


class VistaFora:
    def __init__(self, m):
        self.r = mujoco.Renderer(m, height=720, width=1280)
        self.opt = opcao_visual()

    def alterna_colisao(self):
        """visual (grupos 1-2) <-> colisão (grupos 0 e 3, com cor)"""
        col = not self.opt.geomgroup[3]
        self.opt.geomgroup[:] = [1, 0, 0, 1, 0, 0] if col else [0, 1, 1, 0, 0, 0]

    def render(self, d):
        cam = mujoco.MjvCamera()
        with TRAVA_WEB:
            cam.lookat[:] = VISTA["look"]
            cam.distance, cam.azimuth, cam.elevation = VISTA["dist"], VISTA["az"], VISTA["el"]
        self.r.update_scene(d, camera=cam, scene_option=self.opt)
        return cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR)


def atualiza_web(fora, imgs):
    novos = {"fora": cv2.imencode(".jpg", fora, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()}
    for k, v in imgs.items():
        novos[k] = cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
    with TRAVA_WEB:
        QUADROS.update(novos)


# ─────────────────────────── principal ───────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caneca", type=float, nargs=2, default=[0.40, -0.20], help="x y da caneca (m, frame da pelvis)")
    ap.add_argument("--coador", type=float, nargs=2, default=[0.47, 0.06], help="x y do coador")
    ap.add_argument("--aleatorio", type=int, default=0, help="1 = sorteia caneca e coador nas faixas")
    ap.add_argument("--semente", type=int, default=None)
    ap.add_argument("--punho-dir-girado", type=int, default=0,
                    help="1 = gira o quadro do punho direito 180° (o suporte do modelo já reproduz a montagem invertida do real)")
    ap.add_argument("--cabeca-pitch-graus", type=float, default=10.0, help="+ = a câmera da cabeça olha mais para cima")
    ap.add_argument("--vel-braco", type=float, default=0.6, help="como a ponte v3 do robô (init de 12/11: 0,6)")
    ap.add_argument("--kp-braco", type=float, default=80.0, help="teto do kp do braço (init: 80)")
    ap.add_argument("--kp-punho", type=float, default=40.0, help="teto do kp do punho (init: 40)")
    ap.add_argument("--fisica", choices=["unitree", "nvidia"], default="unitree",
                    help="unitree = como o unitree_mujoco (padrão); nvidia = a da cena do RoboCasa")
    ap.add_argument("--mesa", type=float, nargs=2, default=[0.90, 1.40], metavar=("PROF", "LARG"),
                    help="tampo em m (profundidade, largura)")
    ap.add_argument("--vel-mao", type=float, default=5.0)
    ap.add_argument("--comp-gravidade", type=float, default=0.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--foto", default=None, help="salva as câmeras + uma vista de fora e sai")
    ap.add_argument("--web", type=int, default=0, help="porta da vista pelo navegador (0 = desligada)")
    a = ap.parse_args()
    globals().update(FISICA=a.fisica, MESA_TAMANHO=tuple(a.mesa))
    rng = np.random.default_rng(a.semente)
    if a.aleatorio:
        a.caneca, a.coador = sorteia(rng)

    m = mujoco.MjModel.from_xml_string(monta_xml(a.caneca, a.coador, a.cabeca_pitch_graus))
    d = mujoco.MjData(m)
    robo = Robo(m, d, a)
    for _ in range(int(1.0 / m.opt.timestep)):     # 1 s para a caneca assentar e os braços pararem
        robo.passo()
    cams = Cameras(m, a)
    vista = VistaFora(m)

    if a.foto:
        imgs = cams.renderiza(d)
        fora = cv2.resize(vista.render(d), (W, H))
        grade = np.vstack([np.hstack([imgs["head_stereo_left"], imgs["head_depth"], fora]),
                           np.zeros((H, 3 * W, 3), np.uint8)])
        cv2.imwrite(a.foto, grade)
        print("salvo", a.foto, "| caneca", np.round(a.caneca, 3), "coador", np.round(a.coador, 3))
        return

    parar = threading.Event()
    threading.Thread(target=servidor_zmq, args=(robo, parar), daemon=True).start()
    fila = queue.Queue(maxsize=1)
    threading.Thread(target=publica_cameras, args=(fila, parar), daemon=True).start()
    if a.web:
        servidor_web(a.web)
    print(f"☕ café v2: caneca em {np.round(a.caneca, 2)}, coador em {np.round(a.coador, 2)} | portas 5555, "
          f"6000-6007 | ponte: {a.vel_braco} rad/s, kp {a.kp_braco}/{a.kp_punho}", flush=True)
    t_sim0, t_real0, t_cam, t_log = d.time, time.time(), 0.0, time.time()
    try:
        while True:
            while not PEDIDOS.empty():
                p = PEDIDOS.get()
                if p == "sorteia":
                    c, o = sorteia(rng)
                    robo.reinicia(c, o)
                    print(f"🎲 caneca em {np.round(c, 2)}, coador em {np.round(o, 2)}", flush=True)
                elif p == "colisao":
                    vista.alterna_colisao()
            alvo_t = t_sim0 + (time.time() - t_real0)
            while d.time < alvo_t:
                robo.passo()
            if d.time - t_cam >= 1.0 / a.fps:
                t_cam = d.time
                imgs = cams.renderiza(d)
                try:
                    fila.put_nowait((imgs, time.time()))
                except queue.Full:
                    pass
                if a.web:
                    atualiza_web(vista.render(d), imgs)
            if time.time() - t_log > 10:
                t_log = time.time()
                print(f"[sim] t={d.time:.0f}s comandos={robo.n_cmd} pânico={robo.panico}", flush=True)
            time.sleep(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        parar.set()


if __name__ == "__main__":
    main()
