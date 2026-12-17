#!/bin/bash
# 25/11/2026 v14: no robô o v9@1000 pegou a caneca bem melhor que o v13a3 (que hesita, abre e fecha e solta).
# Receita do v9 (frase do passo com variações, SEM as ordens do ER-1, contraste de frase desde o início) partindo do
# v9@1000, com os dados do v13 (cafe2 + v9 + v7 + medido). lr metade do v9 (5e-5; DiT 2,5e-5; projetor 1e-4),
# aquecimento 200, cosseno até 1e-6, 6000 passos x lote 4 x acum 4 x 1 GPU (GPU 0), checkpoint a cada 500.
#   screen -dmS treino_v14 bash -c 'bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino/treina_v14_athena.sh > ~/treino_v14.log 2>&1'
REPO=$HOME/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino
WLA=$HOME/DEV/unifolm-wla-lora
echo "começa $(date +%T)"
cd "$WLA" && env WLA_TATO=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
  GPU=0 NPROC=1 LOTE=4 ACUMULA=4 LEITORES=12 PASSOS=${PASSOS:-6000} \
  CONFIG=./unifolm_wla/config/training/prometheus_v14.yaml \
  DADOS=./unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_v13.yaml \
  RUN_ID=prometheus_v14 TREINO_PY=$REPO/treina_wla_v13.py \
  bash treina_lora_prometheus_dex3.sh --trainer.v2.split /data/mrwlker/wla_v13/split.json --trainer.teste_curto 0 \
    --trainer.partir_de playground/Checkpoints/prometheus_v9/checkpoints/steps_1000_model.safetensors \
    --trainer.partir_de_com_lora true --trainer.num_warmup_steps 200
echo "FIM $(date +%T)"
