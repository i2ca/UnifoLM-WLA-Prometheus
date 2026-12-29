#!/bin/bash
# ponte.sh [COZINHA] [caneca|chaleira|pote] [opções]: a simulação no lugar do robô, nas mesmas portas.
cd "$(dirname "$(readlink -f "$0")")"; source ambiente.sh
rm -f /dev/shm/lw_cafe/estado_*.json; exec python ponte_isaac.py --headless --enable_cameras --kit_args=--/persistent/physics/numThreads=2 --cozinha ${1:-1} --corrente ${2:-caneca} "${@:3}"
