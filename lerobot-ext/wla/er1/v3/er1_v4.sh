#!/bin/bash
# 16/11: ER-1 v4 = v3 + ordens por segundo só com a imagem de AGORA (ordens_v4.py). SÓ A GPU 0 da Athena.
#   screen -dmS er1_v4 bash -c 'bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/er1/v3/er1_v4.sh > ~/er1_v4.log 2>&1'
PY=~/miniconda3/envs/unifolm-wla/bin/python
TR=~/miniconda3/envs/unifolm-wla/bin/torchrun
V=~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/er1/v3
S=/data/mrwlker/er1_v4
V3=/data/mrwlker/er1_lora/er1_v3/ep2/adaptador
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
cd $V
echo "== 1. quadros + ordens $(date +%T)"; [ -s $S/val_ordens.jsonl ] || $PY -u ordens_v4.py gera --saida $S || exit 1
echo "== 2. junta com a v3 $(date +%T)"; $PY -u ordens_v4.py junta --saida $S --n-v3 6000 || exit 1
echo "== 3. espera a GPU 0 (replay) $(date +%T)"; while screen -ls | grep -q "\.replay"; do sleep 30; done
echo "== 4. linha de base: v3 sem treino de ordens $(date +%T)"; $PY -u ordens_v4.py avalia --saida $S --adaptador $V3 --rotulo v3
echo "== 5. treino (continua da v3, GPU 0) $(date +%T)"
$TR --nproc_per_node 1 --master_port 29541 treina_er1_v3.py --dados $S/treino.jsonl --saida $S/lora --inicia $V3 \
    --epocas 2 --lr 5e-5 --acumula 16 || exit 1
echo "== 6. avaliação $(date +%T)"
for e in 1 2; do $PY -u ordens_v4.py avalia --saida $S --adaptador $S/lora/ep$e/adaptador --rotulo v4_ep$e; done
echo "== 7. retenção do orquestrador (avalia_v3) $(date +%T)"; $PY -u avalia_v3.py --adaptador $S/lora/ep2/adaptador --rotulo v4_ep2
echo "== 8. replay das execuções do robô com o v4 $(date +%T)"
cd ~/DEV/unifolm-wla-lora && WLA_TATO=1 $PY -u $V/../../treino/replay_ordens_er1.py --v4 1 --adaptador_er1 $S/lora/ep2/adaptador \
    --saida /data/mrwlker/replay_robo/replay_v4.jsonl --runs /data/mrwlker/replay_robo/20261116_141229 /data/mrwlker/replay_robo/20261116_132844 > ~/replay_v4.log 2>&1
cd /data/mrwlker/replay_robo && $PY portao.py replay_ordens_er1.jsonl replay_v4.jsonl
echo "FIM $(date +%T)"
