#!/bin/bash
# 17/11/2026 v13a3: AJUSTE FINO do v13a@15000 (o v13a2 reiniciou o lr em 1e-4 e ficou sacudindo em 2,2-2,6 cm).
# lr 20% do pico (2e-5; projetor 4e-5), aquecimento 300, cosseno até 1e-6, 15000 passos x lote 4 x acum 4 x 2 GPUs.
# Neutra 15% como no v13a2. Config: prometheus_v13a3.yaml.
#   screen -dmS treino_v13a3 bash -c 'bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino/treina_v13a3_athena.sh > ~/treino_v13a3.log 2>&1'
REPO=$HOME/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino
WLA=$HOME/DEV/unifolm-wla-lora
echo "começa $(date +%T)"
cd "$WLA" && env WLA_TATO=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
  GPU=0,1 NPROC=2 LOTE=4 ACUMULA=4 LEITORES=12 PASSOS=${PASSOS:-15000} \
  CONFIG=./unifolm_wla/config/training/prometheus_v13a3.yaml \
  DADOS=./unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_v13.yaml \
  RUN_ID=prometheus_v13a3 TREINO_PY=$REPO/treina_wla_v13.py \
  bash treina_lora_prometheus_dex3.sh --trainer.v2.split /data/mrwlker/wla_v13/split.json --trainer.teste_curto 0 \
    --trainer.partir_de playground/Checkpoints/prometheus_v13a/checkpoints/steps_15000_model.safetensors \
    --trainer.partir_de_com_lora true --trainer.num_warmup_steps 300 --trainer.v13.rotulos.neutra 0.15
echo "FIM $(date +%T)"
