#!/bin/bash
# 13/11: ER-1 v3 preliminar (sem as gravações da mesa nova ainda) — GPUs 0 e 1 da Athena. Rodar num screen:
#   screen -dmS er1_v3 bash -c 'bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/er1/v3/er1_v3.sh > ~/er1_v3.log 2>&1'
PY=~/miniconda3/envs/unifolm-wla/bin/python
TR=~/miniconda3/envs/unifolm-wla/bin/torchrun
V=~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/er1/v3
S=/data/mrwlker/er1_lora/er1_v3
cd $V
echo "== 1. diálogos com ferramentas $(date +%T)"; $PY -u gera_ferramentas_v3.py || exit 1
echo "== 2. destilação com dica (GPU 0 e 1) $(date +%T)"
CUDA_VISIBLE_DEVICES=0 $PY -u destila_v3.py --parte 0 --partes 2 > ~/er1_v3_destila0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY -u destila_v3.py --parte 1 --partes 2 > ~/er1_v3_destila1.log 2>&1 &
wait
tail -1 ~/er1_v3_destila0.log ~/er1_v3_destila1.log
grep -q "^FIM" ~/er1_v3_destila0.log && grep -q "^FIM" ~/er1_v3_destila1.log || { echo "destilação falhou"; exit 1; }
echo "== 3. junta $(date +%T)"; $PY -u junta_v3.py || exit 1
echo "== 4. treino LoRA (GPU 0+1) $(date +%T)"
CUDA_VISIBLE_DEVICES=0,1 $TR --nproc_per_node 2 --master_port 29531 treina_er1_v3.py --dados ~/er1_v3/dados/treino.jsonl --saida $S || exit 1
echo "== 5. avaliação $(date +%T)"
( CUDA_VISIBLE_DEVICES=0 $PY -u avalia_v3.py --rotulo original; CUDA_VISIBLE_DEVICES=0 $PY -u avalia_v3.py --adaptador $S/ep1/adaptador --rotulo v3_ep1 ) &
( CUDA_VISIBLE_DEVICES=1 $PY -u avalia_v3.py --adaptador /data/mrwlker/er1_lora/er1_v2/ep2/adaptador --rotulo v2; CUDA_VISIBLE_DEVICES=1 $PY -u avalia_v3.py --adaptador $S/ep2/adaptador --rotulo v3_ep2 ) &
wait
echo "FIM $(date +%T)"
