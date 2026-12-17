#!/usr/bin/env python
"""WLA v12n (13/11/2026): o treino do cafe2 SEM INSTRUÇÃO — o WLA ouve sempre a mesma frase neutra. É o PISO do teste:
nos passos 02 e 03 (mesmo começo) ele não tem como saber o destino; se o v12a (com a frase) errar bem menos no fim do
movimento, o comando é necessário e o controle pelo ER-1 pode ser medido. Rode com lingua_contraste.prob 0."""
import runpy
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, ".")
sys.path.insert(0, str(AQUI))
from unifolm_wla.model.modules.vlm.QWen3 import _QWen3_VL_Interface as Q  # noqa: E402

NEUTRA = "Follow the command of the high-level controller."
_build = Q.build_qwenvl_inputs


def build(self, images, instructions, *a, **kw):
    return _build(self, images, [NEUTRA] * len(instructions), *a, **kw)


Q.build_qwenvl_inputs = build
print(f"🔇 v12n: o WLA ouve só '{NEUTRA}'", flush=True)
runpy.run_path(str(AQUI / "treina_wla_v9.py"), run_name="__main__")
