"""faz_suporte.py PASTA: suporte de mesa para a colher de medida (scoop): berço no formato da concha, cabo para cima. Peça fixa (o gera_dataset a prende na bancada)."""
import sys
from pathlib import Path
import numpy as np
BASE, VAO = .045, .031      # altura do fundo do berço; folga para a concha, que tem 2,8 cm de espessura
def pecas():
    """(centro, tamanho, giro em y)"""
    P = [((0, 0, BASE / 2), (.080, .060, BASE), 0)]                                             # pé
    P += [((0, s * (VAO / 2 + .003), BASE + .020), (.080, .006, .040), 0) for s in (-1, 1)]     # chapas da frente e de trás
    P += [((s * .0365, 0, BASE + .020), (.007, VAO, .040), 0) for s in (-1, 1)]                 # lados
    for g in (30, 55):                                                                          # fundo redondo: planos tangentes à concha (raio 3,1 cm)
        a = np.radians(g); r = .0312 + .003
        P += [((s * r * np.sin(a), 0, BASE + .0312 - r * np.cos(a)), (.016, VAO, .006), -s * g) for s in (-1, 1)]
    return P
def usda():
    cubo = lambda n, c, t, g, col: f'''
        def Cube "{n}" (prepend apiSchemas = [{'"PhysicsCollisionAPI", ' if col else ''}"MaterialBindingAPI"])
        {{
            double size = 1
            {'uniform token purpose = "guide"' if col else ''}
            rel material:binding{':physics' if col else ''} = </suporte/{'FisicaMat' if col else 'Looks/cor'}>
            double3 xformOp:translate = {tuple(float(x) for x in c)}
            float xformOp:rotateY = {g}
            float3 xformOp:scale = {t}
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateY", "xformOp:scale"]
        }}'''
    pc = pecas(); V = "".join(cubo(f"v{i}", *p, False) for i, p in enumerate(pc)); C = "".join(cubo(f"c{i}", *p, True) for i, p in enumerate(pc))
    return f'''#usda 1.0
(
    defaultPrim = "suporte"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "suporte" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])
{{
    float physics:mass = 0.5
    def Material "FisicaMat" (prepend apiSchemas = ["PhysicsMaterialAPI"])
    {{
        float physics:dynamicFriction = 0.3
        float physics:restitution = 0
        float physics:staticFriction = 0.3
    }}
    def "Looks"
    {{
        def Material "cor"
        {{
            token outputs:surface.connect = </suporte/Looks/cor/Shader.outputs:surface>
            def Shader "Shader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.10, 0.32, 0.55)
                float inputs:roughness = 0.5
                token outputs:surface
            }}
        }}
    }}
    def "Visual"
    {{{V}
    }}
    def "Colisao"
    {{{C}
    }}
}}
'''
if __name__ == "__main__":
    (Path(sys.argv[1]) / "suporte.usda").write_text(usda()); print("ok")
    # punho de 28 mm encaixado no cabo da colher: o cabo original (13 x 2 mm) gira solto dentro da mão fechada da Dex3
    p = Path(sys.argv[1]) / "scoop.usda"; t = p.read_text(); o = Path(sys.argv[1]) / "scoop_punho.usda"
    cil = lambda n, col: f'''
        def Cylinder "{n}" (prepend apiSchemas = [{'"PhysicsCollisionAPI", ' if col else ''}"MaterialBindingAPI"])
        {{
            uniform token axis = "X"
            double radius = 0.014
            double height = 0.062
            {'uniform token purpose = "guide"' if col else 'color3f[] primvars:displayColor = [(0.88, 0.45, 0.2)]'}
            {'rel material:binding:physics = </scoop/FisicaMat>' if col else ''}
            double3 xformOp:translate = (0.099, 0, 0.0255)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }}
'''
    i = t.index('{', t.index('def "Visual"')) + 1; t = t[:i] + cil("punho", False) + cil("punho_col", True) + t[i:]; t = t.replace("float physics:mass = 0.01", "float physics:mass = 0.03"); o.write_text(t); print("punho ok")
