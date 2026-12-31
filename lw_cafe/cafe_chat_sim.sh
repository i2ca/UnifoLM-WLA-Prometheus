#!/bin/bash
# cafe_chat_sim.sh [COZINHA]: roda na lcad232. Cena do café aberta para o painel_claude.py: colher no suporte, coador preso, sem hora para acabar (4 h por cena). Ao vivo em :8611. LW_J20: pulso esquerdo travado como no robô (rad).
cd "$(dirname "$0")"; source ~/miniforge3/etc/profile.d/conda.sh; conda activate lw_benchhub; P=$PWD/teste_chat/$(date +%m%d-%H%M%S); mkdir -p $P; ln -sfn $P teste_chat/ultimo
export LW_JEITO=2 LW_SUPORTE=1 LW_J20=.205 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python servidor_gemini.py --painel_chat --port 8631 --fotos $P > $P/servidor.txt 2>&1 & S=$!; trap 'kill $S 2>/dev/null' EXIT
for i in $(seq 1 30); do (echo > /dev/tcp/127.0.0.1/8631) 2>/dev/null && break; kill -0 $S 2>/dev/null || { cat $P/servidor.txt; exit 1; }; sleep 1; done
rm -f /dev/shm/lw_cafe/estado_*.json; python gera_dataset.py --headless --enable_cameras --kit_args=--/persistent/physics/numThreads=2 --pasta $P --cozinha ${1:-4} --n 1 --cota 50 --colados coador,suporte --tempo 100 --fora --wla ws://127.0.0.1:8631 --tarefas "=fazer o café" > $P/log.txt 2>&1
