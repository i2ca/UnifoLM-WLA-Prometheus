"""12/11: PANORÂMICA DA CÂMERA DE BAIXO. Ela olha ~47° para baixo: girando a cintura a imagem RODA em vez de deslizar,
então não dá para colar faixas como na de cima. Aqui cada foto é projetada no plano da mesa (vista de cima), pela pose
da câmera em cada ângulo da cintura (cinemática do rota_bracos) — o tampo fica exato; o que tem altura "deita" um pouco."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "robo_g1"))
import rota_bracos as rb  # noqa: E402

K = {"fx": 451.28, "fy": 451.04, "cx": 325.85, "cy": 188.62}   # D435i da cabeça em 640x360 (a imagem vem em 640x480, faixas de 60)
Z_MESA = -0.04                                                  # m, tampo em relação à pelve (medido pela profundidade em 12/11)
X0, X1, Y1, MM = 0.15, 1.15, 1.0, 0.002                         # área (m à frente, ± para os lados) e m por pixel


def vista_de_cima(fotos, z_mesa=Z_MESA):
    """fotos: [(yaw da cintura em rad, imagem 640x480)]. Devolve a montagem vista de cima (frente = para cima)."""
    xs, ys = np.arange(X1, X0, -MM), np.arange(Y1, -Y1, -MM)     # linha 0 = longe; coluna 0 = esquerda (y +)
    Y, X = np.meshgrid(ys, xs)
    W = np.stack([X, Y, np.full_like(X, z_mesa)], -1)
    saida, melhor = np.zeros(X.shape + (3,), np.uint8), np.full(X.shape, 1e9, np.float32)
    for yaw, im in fotos:
        R, t = rb.camera({12: float(yaw)})
        pc = (W - t) @ R                                         # mundo -> câmera (R é câmera -> pelve)
        z = np.where(pc[..., 2] > 0.05, pc[..., 2], np.nan)
        u = (K["fx"] * pc[..., 0] / z + K["cx"]).astype(np.float32)
        v = (K["fy"] * pc[..., 1] / z + K["cy"]).astype(np.float32)
        ok = np.isfinite(u) & (u > 2) & (u < 637) & (v > 2) & (v < 357)
        d = np.where(ok, np.hypot(u - 320, v - 180), 1e9).astype(np.float32)   # fica com a foto em que cai mais no centro
        px = cv2.remap(im, np.nan_to_num(u), np.nan_to_num(v) + (im.shape[0] - 360) / 2, cv2.INTER_LINEAR)
        m = d < melhor
        saida[m], melhor[m] = px[m], d[m]
    return saida


if __name__ == "__main__":
    import re
    pasta = Path(sys.argv[1])
    fs = sorted(pasta.glob("baixo_*graus.jpg"))
    fotos = [(np.radians(float(re.search(r"([+-]\d+)graus", f.name).group(1))), cv2.imread(str(f))) for f in fs]
    cv2.imwrite(str(pasta / "panorama_baixo.jpg"), vista_de_cima(fotos))
    print("salvo", pasta / "panorama_baixo.jpg")
