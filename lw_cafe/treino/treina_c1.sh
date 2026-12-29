#!/bin/bash
# cafe_sim_c1: v16 final + cozinha 1 simulada (9 tarefas). GPUs 0 e 1, 4 quadros x 2 acumulados x 2 GPUs = 16 por passo.
#   screen -dmS cafe_sim_c1 bash ~/lw_cafe_treino/treina_c1.sh        log: ~/treino_sim_c1.log   (LOG=, GPUS=, NP=, extras = overrides)
cd ~/DEV/unifolm-wla-lora; L=${LOG:-$HOME/treino_sim_c1.log}; B=playground/Pretrained_models/UnifoLM-WLA-1.0-Base
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1} WANDB_MODE=disabled WLA_TATO=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_TIMEOUT=10000 PYTHONPATH=$HOME/lw_cafe_treino:$HOME/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino:$PWD
~/miniconda3/envs/unifolm-wla/bin/accelerate launch --main_process_port ${PORTA:-29671} --config_file unifolm_wla/config/deepseeds/deepspeed_zero2.yaml --num_processes ${NP:-2} ~/lw_cafe_treino/treina_sim.py \
  --config_yaml /data/mrwlker/cafe_sim_v1/cafe_sim_c1.yaml --framework.qwenvl.base_vlm $B/tokenizer --framework.qwenvl.attn_implementation sdpa --trainer.pretrained_checkpoint $B/checkpoints/model.safetensors "$@" > "$L" 2>&1
echo "ACABOU $? $(date +%T)" >> "$L"
