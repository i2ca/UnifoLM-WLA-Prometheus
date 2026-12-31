#!/bin/bash
# gemini.sh "TAREFA" [TENTATIVAS] [--ensaio | --modelo ... | --pensa medium]: o Gemini controla o robô na simulação (cozinha 4, altura da mesa real). Ao vivo na página :8611.
#   tarefas: "pegar a caneca" "pegar a chaleira" "pegar a caneca do coador" "colocar a caneca no coador" "derramar" ...
#   chave: ~/.config/gemini_key (só você lê). O que ele pensa: ~/opus_robo.log     Resultado: teste_gemini/DATA/
cd "$(dirname "$0")"; source ~/miniforge3/etc/profile.d/conda.sh; conda activate lw_benchhub; T=${1:-pegar a caneca}; N=${2:-1}; P=teste_gemini/$(date +%m%d-%H%M%S); mkdir -p $P
export LW_JEITO=2 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 https_proxy=http://127.0.0.1:8898 http_proxy=http://127.0.0.1:8898 no_proxy=127.0.0.1,localhost OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python servidor_gemini.py --fotos $P "${@:3}" > $P/gemini.txt 2>&1 & S=$!; trap 'kill $S 2>/dev/null' EXIT
for i in $(seq 1 30); do (echo > /dev/tcp/127.0.0.1/8631) 2>/dev/null && break; kill -0 $S 2>/dev/null || { cat $P/gemini.txt; exit 1; }; sleep 1; done
rm -f /dev/shm/lw_cafe/estado_*.json; timeout 3000 python gera_dataset.py --headless --enable_cameras --kit_args=--/persistent/physics/numThreads=2 --pasta "$PWD/$P" --cozinha 4 --n 1 --cota $N --colados coador --tempo 6 $EXTRA_SIM --wla ws://127.0.0.1:8631 --tarefas "=$T" > $P/log.txt 2>&1
grep -a "^NOTA" $P/log.txt | cut -c1-200; echo "FIM $(date +%T) $P" | tee -a $P/log.txt
