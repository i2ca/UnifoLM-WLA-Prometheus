#!/bin/bash
# grava45.sh PASTA COTA [N]: cozinhas 4 e 5 ao mesmo tempo, N robôs em cada (padrão 2 = 4 simulações). Religa se cair ou travar; pode parar e religar, continua da cota.
cd ~/lw_cafe2; source ~/miniforge3/etc/profile.d/conda.sh; conda activate lw_benchhub
export LW_JEITO=2 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 https_proxy=http://127.0.0.1:8898 http_proxy=http://127.0.0.1:8898 no_proxy=127.0.0.1,localhost OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=$1; C=$2; N=${3:-2}; mkdir -p "$P"
mundo(){ L="$P/log_c$2.txt"; for t in $(seq 1 20); do echo "== $(date) cozinha $2 abrindo" >> "$L"
  python gera_dataset.py --headless --enable_cameras --kit_args=--/persistent/physics/numThreads=2 --pasta "$P" --cozinha $2 --mundo $1 --mundos 1 --n $N --cota $C --colados coador >> "$L" 2>&1 & pid=$!
  while kill -0 $pid 2>/dev/null; do sleep 10; [ $(( $(date +%s) - $(stat -c %Y "$L") )) -gt 600 ] && { echo "TRAVOU" >> "$L"; kill -9 $pid; }; done
  wait $pid && { echo "ACABOU cozinha $2 $(date)" >> "$L"; return 0; }; echo "CAIU, religando ($t)" >> "$L"; sleep 10; done; }
mundo 0 4 & sleep 15; mundo 1 5 & wait; echo "TUDO PRONTO $(date)" >> "$P/log_c5.txt"
