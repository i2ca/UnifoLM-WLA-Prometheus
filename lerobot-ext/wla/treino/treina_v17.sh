#!/bin/bash
# v17: v16 congelado + LoRA r16 no DiT. 2 GPUs x lote 4 x acumula 2 = 16 por passo.
#   screen -dmS wla_v17 bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino/treina_v17.sh      log: ~/treino_v17.log
R=$HOME/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino; cd ~/DEV/unifolm-wla-lora
export LOG=${LOG:-$HOME/treino_v17.log} WLA_TATO=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled PYTHONPATH=$R:$PWD
UNIFOLM_WLA=$PWD GPU=${GPUS:-0,1} NPROC=${NP:-2} LOTE=4 ACUMULA=2 LEITORES=12 PASSOS=${PASSOS:-2500} CONFIG=/data/mrwlker/wla_v17/prometheus_v17.yaml \
  DADOS=/data/mrwlker/wla_v17/dados_v17.yaml RUN_ID=${RUN:-prometheus_v17} TREINO_PY=$R/treina_wla_v17.py bash treina_lora_prometheus_dex3.sh "$@" > "$LOG" 2>&1
echo "ACABOU $(date +%T)" >> "$LOG"
