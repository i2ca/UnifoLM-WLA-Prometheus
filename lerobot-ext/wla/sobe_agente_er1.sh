#!/bin/bash
# 15/11/2026: põe o AGENTE do ER-1 na PGX (rodar NO NOTEBOOK, com a PGX ligada). Não mexe no robô.
#   1. copia o adaptador ER-1 v3 (decide as ferramentas) para a PGX, se faltar
#   2. copia os arquivos do agente (com backup .bak-<data> dos que já existem lá)
#   3. reinicia o ER-1 (:8098) com o adaptador v3 e a cabine do ER-1 (:8092) no modo agente
#
#   bash sobe_agente_er1.sh                 # PGX na rede do robô (192.168.123.165)
#   PGX=100.98.88.106 bash sobe_agente_er1.sh   # pelo Tailscale
#   bash sobe_agente_er1.sh --antigo        # volta a cabine ao fluxo antigo (plano + CONFIRMAR)
set -u
PGX=${PGX:-192.168.123.165}
U=mrwlker@$PGX
AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADAP_LOCAL=${ADAP_LOCAL:-$HOME/DEV/unifolm-wla/playground/Checkpoints/er1_lora_v3/adaptador_ep2}
ADAP_PGX=DEV/unifolm-wla/playground/Checkpoints/er1_lora_v3/adaptador_ep2
REPO_PGX=DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla
D=$(date +%Y%m%d-%H%M)
AGENTE=1; [ "${1:-}" = "--antigo" ] && AGENTE=0

ping -c1 -W2 "$PGX" >/dev/null || { echo "❌ PGX ($PGX) fora da rede"; exit 1; }

echo "== 1. adaptador ER-1 v3"
if ssh "$U" "test -f $ADAP_PGX/adapter_model.safetensors"; then
  echo "   já está na PGX"
else
  [ -f "$ADAP_LOCAL/adapter_model.safetensors" ] || { echo "❌ falta o adaptador aqui: $ADAP_LOCAL"; exit 1; }
  ssh "$U" "mkdir -p $ADAP_PGX" && scp -q "$ADAP_LOCAL"/* "$U:$ADAP_PGX/" && echo "   copiado (253 MB)"
fi

echo "== 2. arquivos do agente (backup .bak-$D na PGX)"
ARQS="agente_er1.py testa_agente_er1.py cabine_er1.py er1_pergunta.py"
ssh "$U" "cd $REPO_PGX && for f in $ARQS; do [ -f \$f ] && cp \$f \$f.bak-$D; done; true"
scp -q $(for f in $ARQS; do echo "$AQUI/$f"; done) "$U:$REPO_PGX/"
ssh "$U" "mkdir -p $REPO_PGX/er1/v3 && [ -f $REPO_PGX/er1/v3/comum_v3.py ] && cp $REPO_PGX/er1/v3/comum_v3.py $REPO_PGX/er1/v3/comum_v3.py.bak-$D; true"
scp -q "$AQUI/er1/v3/comum_v3.py" "$U:$REPO_PGX/er1/v3/"
echo "   ok"

echo "== 3. ER-1 (:8098) com o adaptador v3"
ssh "$U" "cd $REPO_PGX && bash sobe_er1_pergunta.sh --adaptador ~/$ADAP_PGX" | tail -3

# 02/12: depois de reiniciar a PGX a voz Kokoro (:8099) não voltava e a cabine falava com o Piper
echo "== 3b. voz Kokoro (:8099)"
ssh "$U" "(echo > /dev/tcp/127.0.0.1/8099) 2>/dev/null && echo '   já está no ar' || { cd ~/$REPO_PGX && \
  screen -dmS voz bash -c '~/wla_testes/tts/kokoro_venv/bin/python -u voz_kokoro.py --porta 8099 > ~/voz_kokoro.log 2>&1' \
  && echo '   subindo (screen voz)'; }"

echo "== 4. cabine do ER-1 (:8092), agente=$AGENTE"
ssh "$U" "screen -S cabine_er1 -X quit 2>/dev/null; sleep 1; cd ~/DEV/unifolm-wla && screen -dmS cabine_er1 bash -c \
  '~/miniforge3/envs/wla/bin/python -u ~/$REPO_PGX/cabine_er1.py --agente $AGENTE > ~/cabine_er1.log 2>&1'"
for i in $(seq 1 15); do curl -s -m2 "http://$PGX:8092/estado" >/dev/null && break; sleep 2; done
curl -s -m3 "http://$PGX:8092/estado" | grep -q '"agente"' && echo "✅ cabine no ar: http://$PGX:8092" \
  || { echo "⚠️ a cabine não respondeu — veja ~/cabine_er1.log na PGX"; exit 1; }
echo
echo "No Studio: aba 'Conversa com o ER-1'. Para ele ANDAR: chave 'robô liberado' + (opcional) '🤖 a IA anda sem"
echo "perguntar' no Mapa 2D. Pela voz, também a chave '🎤 voz pode executar'. PARAR / pânico sempre à mão."
