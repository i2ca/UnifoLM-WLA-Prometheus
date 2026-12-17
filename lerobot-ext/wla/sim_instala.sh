#!/bin/bash
# 17/12/2026 — instala o SIMULADOR DO CAFÉ (cena v2: G1 + Dex3 da NVIDIA, mesa branca, caneca e coador) num venv
# próprio. Só precisa de Python 3.10+ e do MuJoCo 3.2.6 (a versão do RoboCasa/GR00T de onde veio o G1).
# Uso: bash sim_instala.sh [pasta do venv]      (padrão ~/sim_cafe_env)
set -e
VENV="${1:-$HOME/sim_cafe_env}"
python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q "mujoco==3.2.6" "numpy<2.3" opencv-python-headless pyzmq scipy
AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CENA="$AQUI/../../unitree-g1-mujoco/cena_v2/nvidia/cena_appletoplate.xml"
[ -f "$CENA" ] || echo "AVISO: falta a cena compilada ($CENA) — atualize o repositório (git pull)"
cd "$AQUI" && MUJOCO_GL=${MUJOCO_GL:-egl} "$VENV/bin/python" sim_cafe_v2.py --foto /tmp/sim_cafe_teste.jpg \
  && echo "ok: venv em $VENV; fotos das câmeras em /tmp/sim_cafe_teste*.jpg"
