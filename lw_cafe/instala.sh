#!/bin/bash
# Instala tudo para a simulação do café (sem sudo). Pode rodar de novo: pula o que já existe. ~30 GB em disco.
#   LW_CONDA=pasta do conda (padrão ~/miniforge3)   LW_PROXY=http://host:porta (só se precisar)
set -eo pipefail; cd "$(dirname "$(readlink -f "$0")")"; AQUI=$PWD; C=${LW_CONDA:-$HOME/miniforge3}
[ -n "$LW_PROXY" ] && export http_proxy=$LW_PROXY https_proxy=$LW_PROXY HTTP_PROXY=$LW_PROXY HTTPS_PROXY=$LW_PROXY
export UV_HTTP_TIMEOUT=600 GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.https://github.com/.insteadOf GIT_CONFIG_VALUE_0=git@github.com:
echo "== 1/5 conda e LW-BenchHub (Isaac Sim 5.0 + Isaac Lab)"
if [ ! -x "$C/bin/conda" ]; then curl -fsSL -o /tmp/Miniforge3_$$.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh; bash /tmp/Miniforge3_$$.sh -b -p "$C"; fi
source "$C/etc/profile.d/conda.sh"
conda env list | grep -q "^lw_benchhub " || conda create -n lw_benchhub python=3.11 git-lfs pinocchio -c conda-forge -y
conda activate lw_benchhub; git lfs install
[ -d ~/lw_benchhub ] || { git clone https://github.com/LightwheelAI/LW-BenchHub ~/lw_benchhub; git -C ~/lw_benchhub checkout -q b2bcb2d; }
python -c "import isaacsim, isaaclab, lw_benchhub" 2>/dev/null || (cd ~/lw_benchhub && git lfs pull && bash ./install.sh)
echo "== 2/5 pacotes da ponte e do teste do WLA"
python -m pip install -q "pyzmq>=27" "websockets>=12" msgpack
echo "== 3/5 MuJoCo só para a cinemática, fora do ambiente (não troca o numpy do Isaac)"
[ -d libs/mujoco ] || python -m pip install -q --no-deps --target libs mujoco==3.11.0
echo "== 4/5 G1 + Dex3 oficial da Unitree (Hugging Face)"
python - <<'P'
import os
from huggingface_hub import snapshot_download
snapshot_download("unitreerobotics/unitree_sim_isaaclab_usds", repo_type="dataset", allow_patterns=["assets/robots/g1-29dof-dex3-base-fix-usd/**"], local_dir=os.path.expanduser("~/unitree_sim"))
P
echo "== 5/5 cozinhas da Lightwheel"
python - <<'P'
from lightwheel_sdk.loader import floorplan_loader as f
for i in range(1, 11):
    print("cozinha", i, f.acquire_usd(scene="robocasakitchen", backend="robocasa", layout_id=i, style_id=i).result()[0], flush=True)
P
echo "PRONTO. Teste: bash $AQUI/gera.sh ~/teste_cafe 1 6 --conta_tudo"
