"""Cena de teste no Isaac Lab: G1+Dex3 do LW-BenchHub, mesa simples e os nossos utensílios (sem cozinha, sem login).
Salva fora.png (vista de fora) e as 2 câmeras do robô em --saida, e diz o que caiu ou saiu do lugar.
    OMNI_KIT_ACCEPT_EULA=YES python cena_teste.py --headless --enable_cameras
"""
import argparse
from pathlib import Path

from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser()
ap.add_argument("--saida", default=str(Path.home() / "lw_cafe/fotos"))
ap.add_argument("--segundos", type=float, default=2.0)
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
app = AppLauncher(a).app

import numpy as np
import torch
from PIL import Image
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from lw_benchhub.core.robots.unitree.assets_cfg import G1_CFG
from cameras_prometheus import cameras_lw, publica_cabeca

OBJ = Path(__file__).resolve().parent / "objetos_usd"
Z = 0.785                                   # tampo, como no sim_cafe_v2 (pelvis 0.793)
# nome: (x, y, altura sobre o tampo, guinada em graus)
LUGAR = {"base_eletrica": (.52, -.36, 0, 0), "chaleira": (.52, -.36, .016, -90), "pote": (.40, .22, .001, 0),
         "tampa": (.40, .22, .062, 0), "scoop": (.27, .30, .001, 90), "pote_branco": (.56, .32, 0, 0),
         "tampa_branca": (.56, .32, .050, 0), "coador": (.46, .07, 0, -90), "copo": (.36, -.15, 0, 0)}


def main():
    sim = SimulationContext(SimulationCfg(dt=1 / 120, device=a.device))
    cfg = InteractiveSceneCfg(num_envs=1, env_spacing=5.0)
    cfg.chao = AssetBaseCfg(prim_path="/World/chao", spawn=sim_utils.GroundPlaneCfg())
    cfg.luz = AssetBaseCfg(prim_path="/World/luz", spawn=sim_utils.DomeLightCfg(intensity=1800.0))
    cfg.mesa = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Mesa", spawn=sim_utils.CuboidCfg(
        size=(.90, 1.40, .04), collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.78, .78, .76))),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(.1226 + .45, -.006, Z - .02)))
    rob = G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    rob.init_state = rob.init_state.replace(pos=(0, 0, .793))
    rob.init_state.joint_pos = {".*": 0.0, ".*_elbow_joint": 0.3}
    cfg.robot = rob
    for n, (x, y, dz, g) in LUGAR.items():
        g = np.radians(g) / 2
        setattr(cfg, n, RigidObjectCfg(prim_path="{ENV_REGEX_NS}/" + n, spawn=sim_utils.UsdFileCfg(
            usd_path=str(OBJ / f"{n}.usda"), rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, Z + dz + .001), rot=(np.cos(g), 0, 0, np.sin(g)))))
    for n, c in cameras_lw().items():
        setattr(cfg, n, c["camera_cfg"])
    cfg.fora = TiledCameraCfg(prim_path="{ENV_REGEX_NS}/fora", data_types=["rgb"], width=1280, height=720,
                              spawn=sim_utils.PinholeCameraCfg(focal_length=22, clipping_range=(.05, 50)))
    cena = InteractiveScene(cfg)
    sim.reset()
    cena["fora"].set_world_poses_from_view(torch.tensor([[1.75, -1.35, 1.65]], device=sim.device),
                                           torch.tensor([[.30, 0., .90]], device=sim.device))
    r = cena["robot"]
    print("JUNTAS", r.joint_names)
    alvo = r.data.default_joint_pos.clone()
    for _ in range(int(a.segundos * 120)):
        r.set_joint_position_target(alvo); cena.write_data_to_sim(); sim.step(); cena.update(1 / 120)
    saida = Path(a.saida); saida.mkdir(parents=True, exist_ok=True)
    for n in ("fora", "head_stereo_left", "head_panoramica"):
        im = cena[n].data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
        Image.fromarray(publica_cabeca(im) if n == "head_stereo_left" else im).save(saida / f"{n}.png")
    for n, (x, y, dz, _) in LUGAR.items():
        p = cena[n].data.root_pos_w[0].cpu().numpy(); d = (p - (x, y, Z + dz)) * 1000
        print(f"OBJ {n:14s} desvio mm {d.round(1)} {'OK' if np.abs(d).max() < 10 else 'SAIU DO LUGAR'}")
    t = r.data.body_names.index("torso_link")
    print("TORSO", r.data.body_pos_w[0, t].cpu().numpy().round(4), "PELVIS", r.data.root_pos_w[0].cpu().numpy().round(4))
    print("CENA_OK", flush=True)


main()
app.close()
