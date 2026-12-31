#!/bin/bash
# v18: v16 + LoRA no modelo inteiro, todos os dados, 2 GPUs x lote 4 x acumula 4 = 32 por passo, ~3 dias.
#   screen -dmS wla_v18 bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino/treina_v18.sh      log: ~/treino_v18.log
# caiu/reiniciou: o mesmo comando com RETOMA=1 na frente (continua do último checkpoint; o log antigo é guardado)
R=$HOME/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino; cd ~/DEV/unifolm-wla-lora
export LOG=${LOG:-$HOME/treino_v18.log} WLA_TATO=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled PYTHONPATH=$R:$PWD
[ -f "$LOG" ] && mv "$LOG" "$LOG.$(date +%Y%m%d-%H%M)"
UNIFOLM_WLA=$PWD GPU=${GPUS:-0,1} NPROC=${NP:-2} LOTE=4 ACUMULA=${ACUMULA:-4} LEITORES=12 PASSOS=${PASSOS:-20000} CONFIG=/data/mrwlker/wla_v18/prometheus_v18.yaml \
  DADOS=/data/mrwlker/wla_v18/dados_v18.yaml RUN_ID=${RUN:-prometheus_v18} TREINO_PY=$R/treina_wla_v18.py bash treina_lora_prometheus_dex3.sh ${RETOMA:+--trainer.is_resume true} "$@" > "$LOG" 2>&1
echo "ACABOU $(date +%F\ %T)" >> "$LOG"
