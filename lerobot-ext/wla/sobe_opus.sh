#!/bin/bash
# 21/12/2026 — sobe o servidor OPUS (servidor_opus.py) na porta do WLA (8601), numa screen "opus".
# Para o servidor do WLA antes (mesma porta). Cérebro (padrão claude-code = a ASSINATURA pelo Claude Code, sem chave):
#   bash sobe_opus.sh                          # claude -p a cada tarefa da cabine (Claude Code instalado e logado)
#   bash sobe_opus.sh --cerebro nenhum         # só as ferramentas: você conversa no `claude` (MCP robo)
#   bash sobe_opus.sh --cerebro api            # SDK com chave (ANTHROPIC_API_KEY ou ~/.config/anthropic_key)
# Depois a cabine:  TERMINOU=0 FALA=0 bash sobe_cabine_wla.sh --segura-fechada 0 --colocar-z-max 999
# Ver o que o Opus pensa:  tail -f ~/opus_robo.log      Parar:  screen -S opus -X quit
WLA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIFOLM_WLA="${UNIFOLM_WLA:-$HOME/DEV/unifolm-wla}"
PY="${WLA_PY:-$HOME/miniforge3/envs/wla/bin/python}"
if [ -z "$ANTHROPIC_API_KEY" ] && [ -f ~/.config/anthropic_key ]; then
    export ANTHROPIC_API_KEY="$(cat ~/.config/anthropic_key)"
fi
if [[ " $* " == *" api "* ]] && [ -z "$ANTHROPIC_API_KEY" ] && [ ! -d ~/.config/anthropic ]; then
    echo "❌ --cerebro api sem credencial (ANTHROPIC_API_KEY, ~/.config/anthropic_key ou ant auth login)"; exit 1
fi
if [[ " $* " != *" api "* ]]; then
    unset ANTHROPIC_API_KEY   # claude-code / nenhum: a assinatura, nunca a chave
    command -v claude >/dev/null || [ -x ~/.local/bin/claude ] || echo "⚠️  Claude Code não instalado: curl -fsSL https://claude.ai/install.sh | bash"
fi
for p in $(pgrep -f "servidor_wla_[d]ex3.py"); do echo "parando o servidor do WLA ($p)"; kill $p; done
screen -S opus -X quit >/dev/null 2>&1
sleep 2
cd "$UNIFOLM_WLA" && screen -dmS opus bash -c "'$PY' -u '$WLA_DIR/servidor_opus.py' --port 8601 $* 2>&1 | tee -a ~/opus_servidor.log"
sleep 3
screen -ls | grep -q "\.opus" && echo "✅ Opus no ar em ws://$(hostname -I | awk '{print $1}'):8601 (screen opus; log ~/opus_robo.log)" \
  || { echo "❌ não subiu:"; tail -20 ~/opus_servidor.log; }
