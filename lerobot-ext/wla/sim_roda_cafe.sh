#!/bin/bash
# 17/12/2026 — SIMULAÇÃO DO CAFÉ + MODELO numa máquina só (PC com GPU de ≥ 24 GB, ou a Athena):
#   1. sobe o simulador (cena v2, sem janela, vista web :8610) — ele finge ser o robô nas mesmas portas ZMQ
#      (câmeras 5555, ponte 6000-6007);
#   2. sobe o servidor do WLA v15 (:8601, ~13 GB de GPU, ~2 min para carregar);
#   3. roda o executor (o mesmo do robô real) contra o simulador, com a cabine em :8090.
# Depois abra http://localhost:8610 (o robô simulado) e http://localhost:8090 (cabine: botões "pegar caneca" e
# "caneca → coador"). Na Athena, do seu PC:  ssh -N -L 8610:localhost:8610 -L 8090:localhost:8090 <usuario>@<athena>
# Variáveis: SIM_PY (python do venv do sim), WLA_PY (python do env do unifolm-wla), UNIFOLM_WLA, CUDA_VISIBLE_DEVICES,
#            ALEATORIO=1 (sorteia caneca e coador), RUN/PASSO (outro modelo).
# Parar: Ctrl+C no executor; depois  kill $(cat /tmp/sim_cafe_$USER.pid) e pkill -u $USER -f "servidor_wla_[d]ex3"
set -e
AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_PY="${SIM_PY:-$HOME/sim_cafe_env/bin/python}"
export WLA_PY="${WLA_PY:-$(command -v python)}"
export UNIFOLM_WLA="${UNIFOLM_WLA:-$HOME/DEV/unifolm-wla}"
export RUN="${RUN:-prometheus_v15}" PASSO="${PASSO:-2500}"
export UNNORM="${UNNORM:-Prometheus_Cafe2}" RUIDO="${RUIDO:-0.3}"
export SERVIDOR_EXTRA="${SERVIDOR_EXTRA:---tato-sens-s 0 --atencao 0 --semente-fixa 1234}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"
for p in 5555 6000 6001 8601 8090 8610; do
  (echo > /dev/tcp/127.0.0.1/$p) 2>/dev/null && [ "$p" != 8601 ] && { echo "porta $p já em uso (outro sim/robô?)"; exit 1; }
done
cd "$AQUI"
MUJOCO_GL=${MUJOCO_GL:-egl} setsid nohup "$SIM_PY" -u sim_cafe_v2.py --web 8610 --aleatorio "${ALEATORIO:-0}" \
  > ~/sim_cafe.log 2>&1 < /dev/null &
echo $! > /tmp/sim_cafe_$USER.pid
echo "simulador subindo (log ~/sim_cafe.log) — vista: http://localhost:8610"
sleep 5
TERMINOU=0 FALA=0 exec bash "$AQUI/sobe_cabine_wla.sh" --robo 127.0.0.1 --voz nenhuma "$@"
