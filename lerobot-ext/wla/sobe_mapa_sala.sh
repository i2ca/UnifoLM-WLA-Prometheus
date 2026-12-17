#!/bin/bash
# 09/11: o MAPA DA SALA (wla/mapa_sala.py: nvblox + FAST-LIO2) no ambiente separado do nvblox, porta 8605.
# Precisa do FAST-LIO no ar com a ponte ZMQ (screen "fastlio": roslaunch g1_lio_ponte fast_lio_g1.launch).
#   bash lerobot-ext/wla/sobe_mapa_sala.sh [--decai 2 ...]
B=~/nvblox_teste
export LD_LIBRARY_PATH=$B/inst/lib:$(cat $B/cudnn_dir.txt):$LD_LIBRARY_PATH GLOG_minloglevel=2
cd ~/DEV/UnifoLM-WLA-Prometheus
exec $B/env/bin/python -u lerobot-ext/wla/mapa_sala.py "$@"
