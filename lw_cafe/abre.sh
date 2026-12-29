#!/bin/bash
# Abre as cozinhas em vários simuladores (cada um usa ~1 núcleo) com largada única. Uso: abre.sh 3|6|9|10 [pasta de vídeo ou ''] [opções]
cd "$(dirname "$(readlink -f "$0")")"; D=$PWD; for s in A B C D; do screen -S coz$s -X quit >/dev/null; done; sleep 2; rm -f /dev/shm/lw_cafe/estado_*.json
G=("8,4,5|caneca no coador,pegar a caneca,pegar a chaleira" "1,3,6|pegar a caneca,mudar a caneca de lugar,caneca no coador" "2,7,9|caneca no coador,mudar a caneca de lugar,pegar a caneca")
case $1 in 3) N=1;; 6) N=2;; 9) N=3;; 10) N=4; G[2]="2,7|caneca no coador,mudar a caneca de lugar"; G[3]="9,10|pegar a caneca,pegar a chaleira";; *) echo "use 3, 6, 9 ou 10"; exit 1;; esac
T=g$(date +%s); L=(A B C D)
for i in $(seq 0 $((N-1))); do
  V=""; [ -n "$2" ] && mkdir -p "$2" && V="--video $2/${L[$i]}.mp4"
  screen -dmS coz${L[$i]} bash -c "bash $D/roda.sh --cozinhas ${G[$i]%%|*} --acoes '${G[$i]##*|}' --largada $T:$N --kit_args=--/persistent/physics/numThreads=2 $V $3 > $D/coz${L[$i]}.log 2>&1"
done
