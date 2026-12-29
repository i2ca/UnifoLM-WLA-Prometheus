"""Câmeras do Prometheus no Isaac Lab / LW-BenchHub (28/12/2026): só a cabeça (D435i) e a panorâmica, SEM punhos.

Poses no torso_link e intrínsecos de unifolm-wla/calibracao/cameras_prometheus_g1.txt (câmera óptica = convenção "ros",
quaternion wxyz). O sensor rende 640x360; publica_cabeca() põe as faixas pretas de 60 px do robô real (640x480).
"""
import numpy as np

W, H = 640, 360
CAMERAS = {
    "head_stereo_left": dict(pos=(0.0466, 0.0920, 0.4492), rot=(0.23535, -0.65277, 0.67258, -0.25718),
                             K=(451.2847, 451.0394, 325.8456, 188.6225), tipos=["rgb", "distance_to_image_plane"]),
    # PROVISÓRIO: a panorâmica estava desligada na leitura; usa os intrínsecos da outra D435i (mesmo modelo)
    "head_panoramica": dict(pos=(0.0842, 0.0773, 0.5181), rot=(-0.43139, 0.55626, -0.54741, 0.45258),
                            K=(451.2847, 451.0394, 325.8456, 188.6225), tipos=["rgb"]),
}


def cameras_lw(periodo=1 / 30):
    """observation_cameras no formato do LW-BenchHub, para substituir TODAS as do UnitreeG1EnvCfg."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import TiledCameraCfg
    from lw_benchhub.utils.env import ExecuteMode
    saida = {}
    for nome, c in CAMERAS.items():
        fx, fy, cx, cy = c["K"]
        saida[nome] = {
            "camera_cfg": TiledCameraCfg(
                prim_path="{ENV_REGEX_NS}/Robot/torso_link/" + nome,
                offset=TiledCameraCfg.OffsetCfg(pos=c["pos"], rot=c["rot"], convention="ros"),
                data_types=c["tipos"],
                spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                    intrinsic_matrix=[fx, 0, cx, 0, fy, cy, 0, 0, 1], width=W, height=H, clipping_range=(0.05, 50.0)),
                width=W, height=H, update_period=periodo),
            "tags": ["product"], "execute_mode": list(ExecuteMode)}
    return saida


def publica_cabeca(rgb):
    """640x360 -> 640x480 com 60 px pretos em cima e embaixo, como o servidor de câmeras do robô."""
    return np.pad(rgb, ((60, 60),) + ((0, 0),) * (rgb.ndim - 1))


if __name__ == "__main__":   # confere os quaternions com as inclinações do txt (49.2 e 12.6 graus para baixo)
    for nome, c in CAMERAS.items():
        w, x, y, z = c["rot"]
        eixo = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        print(nome, "eixo", eixo.round(3), f"{np.degrees(-np.arcsin(eixo[2])):.1f} graus para baixo",
              f"guinada {np.degrees(np.arctan2(eixo[1], eixo[0])):.1f}")
