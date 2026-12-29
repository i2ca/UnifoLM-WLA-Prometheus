# Comum a todos os scripts (source). LW_CONDA = pasta do conda; LW_PROXY = http://host:porta se a máquina só sai pela rede com proxy.
source "${LW_CONDA:-$HOME/miniforge3}/etc/profile.d/conda.sh"; conda activate lw_benchhub
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 no_proxy=127.0.0.1,localhost      # YES = você aceita a licença do Isaac Sim
[ -n "$LW_PROXY" ] && export https_proxy=$LW_PROXY http_proxy=$LW_PROXY
mkdir -p /dev/shm/lw_cafe; true
