#!/bin/bash
# 16/11: espera o er1_v4 (screen) terminar e roda o replay das execuções do robô com o ER-1 v4 (GPU 0).
PY=~/miniconda3/envs/unifolm-wla/bin/python
V=~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla
S=/data/mrwlker/er1_v4
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 WLA_TATO=1
while screen -ls | grep -q "\.er1_v4\b"; do sleep 60; done
[ -f $S/lora/ep2/adaptador/adapter_model.safetensors ] || { echo "sem o adaptador ep2"; exit 1; }
cd ~/DEV/unifolm-wla-lora && $PY -u $V/treino/replay_ordens_er1.py --v4 1 --adaptador_er1 $S/lora/ep2/adaptador \
    --saida /data/mrwlker/replay_robo/replay_v4.jsonl --runs /data/mrwlker/replay_robo/20261116_141229 /data/mrwlker/replay_robo/20261116_132844 > ~/replay_v4.log 2>&1
cd /data/mrwlker/replay_robo && $PY portao.py replay_ordens_er1.jsonl replay_v4.jsonl
echo "FIM $(date +%T)"
