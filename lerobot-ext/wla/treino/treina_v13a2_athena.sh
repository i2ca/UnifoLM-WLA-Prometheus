#!/bin/bash
# 16/11/2026 v13a2: CONTINUA o v13a (passo 15000) nas GPUs 0 e 1 — o v13 viu ~240 mil amostras (~1,3 passada nos 186 mil
# quadros) contra ~700 mil da linhagem v7->v9b3r. +20000 passos x lote 4 x acum 4 x 2 GPUs = 640 mil amostras (~2,3 dias).
# Frase: ordem do ER-1 (~60%), frase do passo (~25%) e a NEUTRA do v13n (15%): o mesmo modelo serve com e sem orquestrador.
# Espera o ER-1 v4 (screens er1_v4 / er1_v4_replay) liberar a GPU 0.
#   screen -dmS treino_v13a2 bash -c 'bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino/treina_v13a2_athena.sh > ~/treino_v13a2.log 2>&1'
REPO=$HOME/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino
WLA=$HOME/DEV/unifolm-wla-lora
echo "espera o ER-1 v4 $(date +%T)"
while screen -ls | grep -qE "\.er1_v4(_replay)?\s"; do sleep 60; done
echo "começa $(date +%T)"
cd "$WLA" && env WLA_TATO=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
  GPU=0,1 NPROC=2 LOTE=4 ACUMULA=4 LEITORES=12 PASSOS=${PASSOS:-20000} \
  CONFIG=./unifolm_wla/config/training/prometheus_v13.yaml \
  DADOS=./unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_v13.yaml \
  RUN_ID=prometheus_v13a2 TREINO_PY=$REPO/treina_wla_v13.py \
  bash treina_lora_prometheus_dex3.sh --trainer.v2.split /data/mrwlker/wla_v13/split.json --trainer.teste_curto 0 \
    --trainer.partir_de playground/Checkpoints/prometheus_v13a/checkpoints/steps_15000_model.safetensors \
    --trainer.partir_de_com_lora true --trainer.num_warmup_steps 1000 --trainer.v13.rotulos.neutra 0.15
echo "FIM $(date +%T)"
