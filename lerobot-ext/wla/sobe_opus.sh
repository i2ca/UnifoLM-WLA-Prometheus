#!/bin/bash
# 21/12/2026 — sobe o servidor OPUS 5.5 (servidor_opus.py) na porta do WLA (8601), numa screen "opus".
# Para o servidor do WLA antes (mesma porta). Credencial da API: ANTHROPIC_API_KEY no ambiente, ou o arquivo
# ~/.config/anthropic_key (só a chave, chmod 600), ou `ant auth login`.
#   bash sobe_opus.sh [--esforco low|medium|high] [--vel-cm 5]
# Depois a cabine:  TERMINOU=0 FALA=0 bash sobe_cabine_wla.sh --segura-fechada 0 --colocar-z-max 999
# Ver o que o Opus pensa:  tail -f ~/opus_robo.log      Parar:  screen -S opus -X quit
WLA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIFOLM_WLA="${UNIFOLM_WLA:-$HOME/DEV/unifolm-wla}"
PY="${WLA_PY:-$HOME/miniforge3/envs/wla/bin/python}"
if [ -z "$ANTHROPIC_API_KEY" ] && [ -f ~/.config/anthropic_key ]; then
    export ANTHROPIC_API_KEY="$(cat ~/.config/anthropic_key)"
fi
[ -z "$ANTHROPIC_API_KEY" ] && [ ! -d ~/.config/anthropic ] && { echo "❌ sem credencial da API (ANTHROPIC_API_KEY, ~/.config/anthropic_key ou ant auth login)"; exit 1; }
for p in $(pgrep -f "servidor_wla_[d]ex3.py"); do echo "parando o servidor do WLA ($p)"; kill $p; done
screen -S opus -X quit >/dev/null 2>&1
sleep 2
cd "$UNIFOLM_WLA" && screen -dmS opus bash -c "'$PY' -u '$WLA_DIR/servidor_opus.py' --port 8601 $* 2>&1 | tee -a ~/opus_servidor.log"
sleep 3
screen -ls | grep -q "\.opus" && echo "✅ Opus no ar em ws://$(hostname -I | awk '{print $1}'):8601 (screen opus; log ~/opus_robo.log)" \
  || { echo "❌ não subiu:"; tail -20 ~/opus_servidor.log; }
