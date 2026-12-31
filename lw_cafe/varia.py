"""Aparência que muda a cada episódio (29/12/2026): pano/tampo da mesa, luz da sala e uma luminária por robô. O objeto é a única coisa
que não muda, para o modelo olhar para ele e não para a mesa. Só visual: o pano não tem colisão e a física fica igual."""
import tempfile
from pathlib import Path
import cv2
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade
from lugares import FRENTE_X, TAMPO

X, Y, Z = (FRENTE_X + .004, FRENTE_X + .56), (-.60, .50), TAMPO + .0008
N = 24      # aparências prontas por processo (trocar de material na hora é barato; carregar textura nova, não)


def textura(rng, i):
    """(RGB 256x256, nome): 1/3 branco como o pano real; o resto liso colorido, madeira, listras, xadrez ou granito."""
    cor = lambda a, b: cv2.cvtColor(np.uint8([[[rng.integers(0, 180), rng.integers(0, 160), rng.integers(a, b)]]]), cv2.COLOR_HSV2RGB)[0, 0].astype(float)
    t = "branco" if i % 3 == 0 else ("liso", "madeira", "listras", "xadrez", "granito")[int(rng.integers(5))]; u, v = np.meshgrid(np.arange(256), np.arange(256)); fino = rng.normal(0, 4, (256, 256, 1))
    if t == "branco": im = np.ones((256, 256, 3)) * rng.uniform(205, 245) * (1 + rng.uniform(-.03, .03, 3))
    elif t == "liso": im = np.ones((256, 256, 3)) * cor(40, 230)
    elif t == "madeira":
        onda = np.sin(v / rng.uniform(4, 9) + 2.5 * np.sin(u / rng.uniform(40, 90)))[..., None]; im = np.array([150, 105, 65.]) * rng.uniform(.5, 1.4) * (1 + .14 * onda)
    elif t == "granito": im = cor(50, 200) + cv2.GaussianBlur(rng.normal(0, 90, (256, 256)), (5, 5), 0)[..., None]
    else:
        p = int(rng.choice([16, 32, 64])); m = (u // p % 2 if t == "listras" else (u // p + v // p) % 2)[..., None]; im = np.where(m, cor(60, 240), cor(60, 240))
    return np.clip(im + fino, 0, 255).astype(np.uint8), t


def kelvin(k):
    """Cor da luz (aprox.): 2700 K amarelada ... 7500 K azulada."""
    a = np.clip((k - 2700) / 4800, 0, 1); return np.array([1, .72, .42]) * (1 - a) + np.array([.80, .90, 1.]) * a


class Varia:
    def __init__(self, stage, n, semente, luz="/World/luz"):
        self.s, rng = stage, np.random.default_rng(semente); self.dome = UsdLux.DomeLight.Get(stage, luz) if stage.GetPrimAtPath(luz) else None; self.mats = []; d = Path(tempfile.mkdtemp(prefix="varia_"))
        for i in range(N):
            im, t = textura(rng, i); f = d / f"t{i}.png"; cv2.imwrite(str(f), im[..., ::-1]); r = f"/World/Varia/m{i}"; m = UsdShade.Material.Define(stage, r)
            s = UsdShade.Shader.Define(stage, r + "/s"); s.CreateIdAttr("UsdPreviewSurface"); s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rng.uniform(.25, .95)))
            st = UsdShade.Shader.Define(stage, r + "/st"); st.CreateIdAttr("UsdPrimvarReader_float2"); st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            x = UsdShade.Shader.Define(stage, r + "/t"); x.CreateIdAttr("UsdUVTexture"); x.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(f)); [x.CreateInput(w, Sdf.ValueTypeNames.Token).Set("repeat") for w in ("wrapS", "wrapT")]
            x.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.CreateOutput("result", Sdf.ValueTypeNames.Float2)); s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(x.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
            m.CreateSurfaceOutput().ConnectToSource(s.CreateOutput("surface", Sdf.ValueTypeNames.Token)); self.mats.append((m, t))
        self.pano, self.lamp = [], []
        for e in range(n):
            b = f"/World/envs/env_{e}/Varia"; p = UsdGeom.Mesh.Define(stage, b + "/pano"); p.CreatePointsAttr([(X[0], Y[0], Z), (X[1], Y[0], Z), (X[1], Y[1], Z), (X[0], Y[1], Z)]); p.CreateFaceVertexCountsAttr([4]); p.CreateFaceVertexIndicesAttr([0, 1, 2, 3]); p.CreateNormalsAttr([(0, 0, 1)] * 4); p.CreateDoubleSidedAttr(True)
            UsdGeom.PrimvarsAPI(p).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying).Set([(0, 0), (2, 0), (2, 4), (0, 4)])
            l = UsdLux.SphereLight.Define(stage, b + "/luminaria"); l.CreateRadiusAttr(.12); t = UsdGeom.XformCommonAPI(l); self.pano.append(p); self.lamp.append((l, t))

    def troca(self, e, semente):
        """Aparência nova do robô e. A luz da sala é uma só por processo: muda para os dois robôs, em episódio já começado também."""
        rng = np.random.default_rng([semente, 7]); m, t = self.mats[int(rng.integers(N))]; ver = bool(rng.random() < .8)      # 1 em 5 fica com a bancada da cozinha
        UsdGeom.Imageable(self.pano[e]).GetVisibilityAttr().Set("inherited" if ver else "invisible"); UsdShade.MaterialBindingAPI.Apply(self.pano[e].GetPrim()).Bind(m)
        l, x = self.lamp[e]; k, f = float(rng.uniform(2700, 7500)), float(np.exp(rng.uniform(np.log(1500), np.log(30000)))); pos = (float(rng.uniform(-.5, .9)), float(rng.uniform(-1.1, 1.1)), float(rng.uniform(1.95, 2.35)))
        x.SetTranslate(pos); l.CreateIntensityAttr().Set(f); l.CreateColorAttr().Set(Gf.Vec3f(*map(float, kelvin(k)))); g = float(rng.uniform(450, 1400))
        if self.dome: self.dome.CreateIntensityAttr().Set(g)
        return {"mesa": t if ver else "bancada", "luminaria": round(f), "kelvin": round(k), "sala": round(g)}
