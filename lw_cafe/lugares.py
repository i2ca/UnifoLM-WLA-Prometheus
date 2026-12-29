"""Onde o G1 fica em cada cozinha do LW-BenchHub (layout i, estilo i). Bancada a 0.92 m em todas.
P = ponto da borda da frente da bancada, na linha do centro do robô; g = para onde o robô olha (graus, no frame da
cozinha); lado = de que lado fica a câmera de fora (-1 direita do robô, +1 esquerda)."""
import re

import numpy as np

# robô no chão da cozinha, SEM degrau (28/12, pedido: a rede não pode depender da altura certa; a mesa real tem 0.785)
BANCADA = TAMPO = 0.92
FRENTE_X = 0.1226       # borda da mesa a 0.1226 do robô, como na real
LUGARES = {1: ((2.22, -.65), 90, -1), 2: ((4.20, -.65), 90, 1), 3: ((4.55, -2.75), 0, 1), 4: ((2.10, -3.10), 0, -1),
           5: ((.65, -3.40), 180, -1), 6: ((.65, -1.70), 180, 1), 7: ((5.75, -1.75), 0, -1), 8: ((2.20, -.65), 90, -1),
           9: ((1.70, -.65), 90, -1), 10: ((4.10, -.66), 90, -1)}
SOLTOS = re.compile(r"^(toaster|coffee_machine|paper_towel|knife_block|plant|utensil_set|untensil|utensil_rack)")
ZONA = (-.05, .62, -.48, .43)      # x a partir da borda, y do robô: área que os nossos utensílios usam


def cozinha_no_robo(i):
    """(R 2x2, t 3) que leva um ponto da cozinha para o frame do robô (chão do robô em z=0)."""
    (px, py), g, _ = LUGARES[i]
    a = np.radians(g); R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    raiz = np.array([px, py]) - FRENTE_X * np.array([np.cos(a), np.sin(a)])
    return R, np.r_[-R @ raiz, TAMPO - BANCADA]


def zona_ocupada(stage, raiz, i):
    """Aparelhos soltos a tirar e móveis fixos que sobem acima da bancada dentro da zona dos utensílios."""
    from pxr import UsdGeom
    bc = UsdGeom.BBoxCache(0, ["default", "render"], True); R, t = cozinha_no_robo(i); tirar, fixos = [], []
    for p in stage.GetPrimAtPath(raiz).GetChildren():
        b = bc.ComputeRelativeBound(p, stage.GetPrimAtPath(raiz)).ComputeAlignedRange()
        if b.IsEmpty() or "backing" in p.GetName():
            continue
        a, c = np.array(b.GetMin()), np.array(b.GetMax())
        q = np.array([R @ (x, y) + t[:2] for x in (a[0], c[0]) for y in (a[1], c[1])]); lo, hi = q.min(0), q.max(0)
        x0, x1, y0, y1 = ZONA[0] + FRENTE_X, ZONA[1] + FRENTE_X, ZONA[2], ZONA[3]
        if hi[0] < x0 or lo[0] > x1 or hi[1] < y0 or lo[1] > y1 or c[2] < BANCADA + .02 or a[2] > BANCADA + .4:
            continue
        (tirar if SOLTOS.match(p.GetName()) else fixos).append(p.GetName())
    return tirar, fixos


if __name__ == "__main__":
    from pathlib import Path
    from pxr import Usd
    for i in LUGARES:
        st = Usd.Stage.Open(str(Path.home() / f".cache/lightwheel_sdk/floorplan/robocasa-robocasakitchen-{i}-{i}/scene.usd"))
        print(i, *zona_ocupada(st, "/world", i))
