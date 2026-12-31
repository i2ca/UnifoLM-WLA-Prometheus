"""Peças comuns do Isaac: robô, utensílios, câmeras e cozinha. Importar só depois do AppLauncher."""
from pathlib import Path

import cv2
import numpy as np
import omni.replicator.core as rep
import torch
import warp as wp
from pxr import Gf, Usd, UsdPhysics
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.math import convert_camera_frame_orientation_convention
from cameras_prometheus import CAMERAS, H as CAM_H, W as CAM_W, publica_cabeca
import tarefas as _T
from tarefas import INI, JEITO2, JUNTAS, PELVIS
from lugares import FRENTE_X, LUGARES, TAMPO, cozinha_no_robo, zona_ocupada
from robo_unitree import G129_CFG_WITH_DEX3_BASE_FIX as G1_CFG   # robô oficial da Unitree

AQUI = Path(__file__).resolve().parent
PISO = Path.home() / ".cache/lightwheel_sdk/floorplan"
torch.set_num_threads(1); cv2.setNumThreads(1)      # vários mundos na mesma CPU: tensores pequenos, uma linha basta


class CamerasDoRobo:
    """Cabeça (cor + profundidade) e panorâmica de todas as cozinhas numa passada só da placa: cada produto de render custa
    8-12 ms por quadro quase sem depender do nº de cozinhas (medido 29/12), então 1 produto em vez de 2."""
    NOMES = ("head_stereo_left", "head_panoramica")

    def __init__(self, n, extra=()):
        self.NOMES = self.NOMES + tuple(extra); cams = [f"/World/envs/env_{e}/{'' if c in extra else 'Robot/torso_link/'}{c}" for c in self.NOMES for e in range(n)]
        self.n, self.col = n, int(np.ceil(np.sqrt(len(cams)))); self.W, self.H = CAM_W, CAM_H
        self.rp = rep.create.render_product_tiled(cameras=cams, tile_resolution=(self.W, self.H))
        self.an = {x: rep.AnnotatorRegistry.get_annotator(x, device="cuda:0", do_array_copy=False) for x in ("rgb", "distance_to_image_plane")}
        for x in self.an.values():
            x.attach([self.rp.path])

    def pega(self):
        """Cópia dentro da placa (rápida); o próximo render já pode escrever por cima do original."""
        return {x: wp.to_torch(an.get_data()).clone() for x, an in self.an.items()}

    def le(self, T):
        """{câmera: [imagem por cozinha]} e a profundidade em metros da cabeça. Roda fora do laço principal."""
        T = {x: v.cpu().numpy() for x, v in T.items()}
        def peca(im, i):
            y, x = divmod(i, self.col); return im[y * self.H:(y + 1) * self.H, x * self.W:(x + 1) * self.W]
        Z = T["distance_to_image_plane"]; Z = Z[..., 0] if Z.ndim == 3 else Z
        return ({c: [peca(T["rgb"], k * self.n + e)[..., :3] for e in range(self.n)] for k, c in enumerate(self.NOMES)},
                [peca(Z, e) for e in range(self.n)])


# nome: (x, y, altura sobre o tampo, guinada), no frame do robô, como no sim_cafe_v2
OBJ = {"base_eletrica": (.52, -.36, 0, 0), "chaleira": (.52, -.36, .016, -90), "pote": (.40, .22, .001, 0),
       "tampa": (.40, .22, .062, 0), "scoop": (.27, .30, .001, 90), "pote_branco": (.56, .32, 0, 0),
       "tampa_branca": (.56, .32, .050, 0), "coador": (.46, .07, 0, 180), "copo": (.36, -.15, 0, 0)}
if _T.COLHER: OBJ |= {"suporte": (.27, .14, 0, 0), "scoop": (.27, .126, .06, 0)}
# postura média do 1o quadro do cafe3_03 (robô real) com as mãos 17 cm mais altas (postura.py 0.17): a bancada é 13,5 cm
# mais alta que a nossa mesa e, na postura original, as mãos começariam dentro do tampo
POSE = {"left_shoulder_pitch": -.916, "left_shoulder_roll": .710, "left_shoulder_yaw": .559, "left_elbow": -.318,
        "left_wrist_roll": -.096, "left_wrist_pitch": 1.028, "left_wrist_yaw": -.911, "right_shoulder_pitch": -.882,
        "right_shoulder_roll": -.546, "right_shoulder_yaw": -.311, "right_elbow": -.127, "right_wrist_roll": .339,
        "right_wrist_pitch": .639, "right_wrist_yaw": -.023}


def poe_cozinha(stage, env, k, origem):
    """Cozinha k ao redor do robô do env; leva junto as juntas presas ao mundo e tira os aparelhos do caminho."""
    R, t = cozinha_no_robo(k); g = -np.radians(LUGARES[k][1]) / 2
    q = Gf.Quatf(float(np.cos(g)), 0, 0, float(np.sin(g))); raiz = f"/World/envs/env_{env}/Cozinha"
    sim_utils.UsdFileCfg(usd_path=str(PISO / f"robocasa-robocasakitchen-{k}-{k}/scene.usd")).func(
        raiz, sim_utils.UsdFileCfg(usd_path=str(PISO / f"robocasa-robocasakitchen-{k}-{k}/scene.usd")),
        translation=tuple(map(float, t)), orientation=(q.GetReal(), 0.0, 0.0, q.GetImaginary()[2]))
    tirar, fixos = zona_ocupada(stage, raiz, k)
    for n in tirar:
        stage.GetPrimAtPath(f"{raiz}/{n}").SetActive(False)
    print(f"COZINHA {k}: tirei {tirar}; fixos na zona {fixos}")
    # móveis e aparelhos parados: sem corpo rígido viram colisores fixos (gaveta não abre sozinha e o quadro fica mais leve)
    juntas = []
    for p in Usd.PrimRange(stage.GetPrimAtPath(raiz)):
        if p.IsA(UsdPhysics.Joint):
            juntas.append(p)
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr().Set(False)
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    for p in juntas:
        p.SetActive(False)
    print(f"COZINHA {k}: {len(juntas)} juntas travadas")


def colore_prof(Z, perto=.3, longe=1.2):
    """Igual ao servidor de câmeras do robô: TURBO de 1/Z em 0,3-1,2 m, sem medida = preto (RGB)."""
    ok = np.isfinite(Z) & (Z > 0)
    v = (1 / np.where(ok, Z, np.inf) - 1 / longe) / (1 / perto - 1 / longe)
    rgb = cv2.applyColorMap((np.clip(v, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[:, :, ::-1].copy()
    rgb[~ok] = 0
    return rgb


def jpeg(im):
    return cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


if JEITO2:
    POSE = {n[:-6]: float(v) for l in "DE" for n, v in zip(JUNTAS[l][:7], INI[l])}


def config(n, compensa_peso=False, colados=()):      # colados: objetos presos na bancada (a posição ainda é sorteada a cada episódio)
    cfg = InteractiveSceneCfg(num_envs=n, env_spacing=16.0, replicate_physics=False)
    cfg.luz = AssetBaseCfg(prim_path="/World/luz", spawn=sim_utils.DomeLightCfg(intensity=900.0))
    rob = G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    if compensa_peso:      # o controlador do G1 real compensa o peso do braço; sem isso ele cede ~2 cm
        rob.spawn = rob.spawn.replace(rigid_props=rob.spawn.rigid_props.replace(disable_gravity=True))
    # pernas como o robô real em pé no cafe3_03 (joelhos ~0,47); com isso a pelvis fica ~2 cm abaixo dos 0,793 m de pernas retas
    rob.init_state = rob.init_state.replace(pos=(0, 0, PELVIS), joint_pos={
        **rob.init_state.joint_pos, **{f"{n}_joint": v for n, v in POSE.items()},
        **{f"{l}_{n}_joint": v for l in ("left", "right") for n, v in (("hip_pitch", -.32), ("knee", .47), ("ankle_pitch", -.18))}})
    cfg.robot = rob
    for n, (x, y, dz, g) in OBJ.items():
        g = np.radians(g) / 2
        setattr(cfg, n, RigidObjectCfg(prim_path="{ENV_REGEX_NS}/" + n, spawn=sim_utils.UsdFileCfg(
            usd_path=str(AQUI / f"objetos_usd/{n + '_punho' * (n == 'scoop' and _T.COLHER)}.usda"),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0, kinematic_enabled=True if n in colados else None)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, TAMPO + dz + .002), rot=(np.cos(g), 0, 0, np.sin(g)))))
    if JEITO2:
        cfg.tato = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*_hand_.*", update_period=0.0, history_length=4)
    for n, c in CAMERAS.items():
        fx, fy, cx, cy = c["K"]; q = convert_camera_frame_orientation_convention(torch.tensor([c["rot"]]), origin="ros", target="opengl")[0]
        setattr(cfg, n, AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Robot/torso_link/" + n, spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=[fx, 0, cx, 0, fy, cy, 0, 0, 1], width=CAM_W, height=CAM_H, clipping_range=(.05, 50.0)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=c["pos"], rot=tuple(map(float, q)))))
    return cfg
