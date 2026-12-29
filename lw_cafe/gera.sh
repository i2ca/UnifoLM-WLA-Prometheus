#!/bin/bash
# gera.sh PASTA COZINHA COTA [opções]: 2 mundos de 3 robôs (6 simulações) na mesma cozinha; religa sozinho se um cair ou travar.
P0=$(realpath -m "$1"); cd "$(dirname "$(readlink -f "$0")")"; source ambiente.sh
P=$P0; K=$2; C=$3; shift 3; mkdir -p "$P"; rm -f /dev/shm/lw_cafe/estado_*.json
mundo(){ L="$P/log_c${K}_m$1.txt"; for t in $(seq 1 20); do
    echo "== $(date) mundo $1 abrindo" >> "$L"
    python gera_dataset.py --headless --enable_cameras --kit_args=--/persistent/physics/numThreads=2 --pasta "$P" --cozinha $K --cota $C --mundo $1 --mundos 2 "${@:2}" >> "$L" 2>&1 & pid=$!
    while kill -0 $pid 2>/dev/null; do sleep 10; [ $(( $(date +%s) - $(stat -c %Y "$L") )) -gt 600 ] && { echo "TRAVOU mundo $1 (10 min sem escrever)" >> "$L"; kill -9 $pid; }; done      # em andamento o log anda a cada ~40 s
    wait $pid && return 0; echo "CAIU mundo $1, religando ($t)" >> "$L"; sleep 10; done; return 1; }
mundo 0 "$@" & sleep 1; mundo 1 "$@" & wait
