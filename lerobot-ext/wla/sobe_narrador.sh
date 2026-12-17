#!/bin/bash
# 13/11: sobe o assistente AR (SEM robô) no notebook — confere/sobe o ER-1, a voz e o ouvido na PGX antes.
#   bash sobe_narrador.sh          # ASSISTENTE: você conversa com ele ("me ajuda a fazer um café")
#   bash sobe_narrador.sh narrar   # só narra o que você faz (versão antiga)
#   bash sobe_narrador.sh gravar   # SÓ GRAVADOR (sem voz/ER-1/PGX): botão flutuante grava e para
#   bash sobe_narrador.sh parar    # desliga
PGX=${PGX:-192.168.123.165}
MODO=${1:-assistente}
PY=~/miniconda3/envs/prometheus-vla/bin/python
W=~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla

[ "$MODO" = parar ] && { screen -S narrador_ar -X quit 2>/dev/null; echo "narrador desligado"; exit 0; }

# 13/11: SÓ GRAVADOR (vídeo + mãos + cabeça; botão flutuante grava/para; sem voz, sem ER-1): não precisa da PGX
if [ "$MODO" = gravar ]; then
  screen -S narrador_ar -X quit 2>/dev/null
  cd $W && screen -dmS narrador_ar bash -c "$PY -u assistente_ar.py --modo gravar > ~/narrador_ar.log 2>&1"
  sleep 5; grep -E "https://" ~/narrador_ar.log
  echo "modo: SÓ GRAVADOR | gravações em ~/assistente_ar/gravacoes | desligar: bash $W/sobe_narrador.sh parar"
  exit 0
fi

ping -c1 -W2 $PGX >/dev/null || { echo "❌ PGX ($PGX) fora da rede — ligue a PGX / confira o cabo (o assistente atual não foi mexido)"; exit 1; }
screen -S narrador_ar -X quit 2>/dev/null

# ER-1 (er1_pergunta.py, porta 8098): roda na screen cabine_er1 ou er1 da PGX
if curl -s -m3 "http://$PGX:8098/" >/dev/null; then
  echo "✅ ER-1 no ar na PGX"
else
  echo "⏳ subindo o ER-1 na PGX (screen er1, ~1 min para carregar)"
  ssh $PGX 'cd ~/DEV/unifolm-wla && screen -dmS er1 bash -c "~/miniforge3/envs/wla/bin/python -u ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/er1_pergunta.py --rgb > ~/er1_pergunta.log 2>&1"'
  for i in $(seq 1 30); do curl -s -m2 "http://$PGX:8098/" >/dev/null && break; sleep 4; done
  curl -s -m2 "http://$PGX:8098/" >/dev/null && echo "✅ ER-1 no ar" || echo "⚠️ o ER-1 ainda não respondeu (veja ~/er1_pergunta.log na PGX)"
fi

# voz (Kokoro, porta 8099 só em 127.0.0.1 da PGX; o narrador abre o túnel)
if ssh $PGX 'ss -ltn | grep -q ":8099 "'; then
  echo "✅ voz no ar na PGX"
else
  echo "⏳ subindo a voz na PGX (screen voz)"
  ssh $PGX 'cd ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla && screen -dmS voz bash -c "~/wla_testes/tts/kokoro_venv/bin/python -u voz_kokoro.py --porta 8099 > ~/voz_kokoro.log 2>&1"'
  sleep 8
fi

# ouvido (Whisper, porta 8097) para o assistente entender a sua fala
if [ "$MODO" = assistente ]; then
  if curl -s -m3 "http://$PGX:8097/" >/dev/null; then
    echo "✅ ouvido no ar na PGX"
  else
    echo "⏳ subindo o ouvido (Whisper) na PGX (screen ouvido, ~30 s)"
    ssh $PGX 'cd ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla && screen -dmS ouvido bash -c "~/miniforge3/envs/wla/bin/python -u ouvido_http.py --porta 8097 > ~/ouvido_http.log 2>&1"'
    for i in $(seq 1 20); do curl -s -m2 "http://$PGX:8097/" >/dev/null && break; sleep 3; done
  fi
  PROG="assistente_ar.py"
else
  PROG="narrador_ar.py --modo $MODO"
fi

cd $W && screen -dmS narrador_ar bash -c "$PY -u $PROG > ~/narrador_ar.log 2>&1"
sleep 5
grep -E "https://|⚠️" ~/narrador_ar.log
echo "modo: $MODO | log: tail -f ~/narrador_ar.log | desligar: bash $W/sobe_narrador.sh parar"
