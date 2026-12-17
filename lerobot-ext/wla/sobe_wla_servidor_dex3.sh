#!/bin/bash
# Sobe o servidor do WLA AFINADO para a Dex3 (servidor_wla_dex3.py: base + LoRA do passo 8000 do treino da
# maçã, fig6d nos dedos) na porta 8601 e deixa carregado. O executor conecta com
#   roda_wla_real.py --servidor ws://127.0.0.1:8601 --pose maca --tarefa "Pick up the apple and place it on the black X."
# 16/11: SERVIDOR_EXTRA="--tato-sens-s 0 --atencao 0" desliga os diagnósticos (a cada ~10 s a consulta ficava 3x mais lenta)
# Uso: [RUN=<pasta do treino>] [FLUXO=4 AMOSTRAS=1 RUIDO=1.0] sobe_wla_servidor_dex3.sh [passo]      (padrão 8000)      Log: ~/wla_servidor_dex3.log
WLA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"            # esta pasta (lerobot-ext/wla)
UNIFOLM_WLA="${UNIFOLM_WLA:-$HOME/DEV/unifolm-wla}"                  # clone do unitreerobotics/unifolm-wla
PY="${WLA_PY:-$HOME/miniforge3/envs/wla/bin/python}"
PASSO=${1:-20000}
RUN=${RUN:-lora_prometheus_dex3_cotreino}   # 13/10: co-treino (os antigos foram apagados da PGX; estão na Athena)
# 09/11: a PGX nem sempre tem internet: o Depth Anything (profundidade de reserva) sai do cache local
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
for p in $(pgrep -f "servidor_wla_[d]ex3.py"); do kill $p; done
sleep 2
cd "$UNIFOLM_WLA"
setsid nohup "$PY" -u "$WLA_DIR"/servidor_wla_dex3.py \
    --ckpt_path playground/Pretrained_models/UnifoLM-WLA-1.0-Base/checkpoints/model.safetensors \
    --lora_run playground/Checkpoints/$RUN --lora_passo "$PASSO" \
    --passos-fluxo "${FLUXO:-4}" --amostras "${AMOSTRAS:-1}" --escala-ruido "${RUIDO:-1.0}" \
    --unnorm_key "${UNNORM:-Prometheus_G1_Dex3}" ${SERVIDOR_EXTRA:-} \
    --host 0.0.0.0 --port 8601 > ~/wla_servidor_dex3.log 2>&1 < /dev/null &   # 16/11: UNNORM=Prometheus_Cafe2 no v13
echo "servidor WLA Dex3 ($RUN, passo $PASSO) subindo (≈2 min) — ws://$(hostname -I | awk '{print $1}'):8601 — log ~/wla_servidor_dex3.log"
