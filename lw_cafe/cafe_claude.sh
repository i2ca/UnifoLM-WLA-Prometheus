#!/bin/bash
# cafe_claude.sh [opções do painel_claude.py]: o Claude faz o café na SIMULAÇÃO, com chat. Roda no notebook (login do Claude Code daqui) com a VPN ligada. Ctrl+C fecha a tela, o túnel e a simulação.
#   troca de cozinha: COZINHA=5 bash cafe_claude.sh        outro modelo: --modelo claude-opus-5-6
cd "$(dirname "$0")"; SIM=${SIM:-mrwlker@10.9.8.232}; X="ssh -o ConnectTimeout=8 -o LogLevel=ERROR $SIM"
claude auth status >/dev/null 2>&1 || { echo "o Claude está sem login neste notebook: rode  claude auth login"; exit 1; }
$X true 2>/dev/null || { echo "não alcancei a lcad232: a VPN está ligada?"; exit 1; }
$X "cd lw_cafe_teste && { screen -ls | grep -q '[.]cafe_chat' || screen -dmS cafe_chat bash cafe_chat_sim.sh ${COZINHA:-4}; }" 2>/dev/null
ssh -N -o LogLevel=ERROR -o ExitOnForwardFailure=yes -o ServerAliveInterval=5 -L 127.0.0.1:8662:127.0.0.1:8662 $SIM & T=$!
trap 'kill $T $S 2>/dev/null; $X "screen -S cafe_chat -X quit" >/dev/null 2>&1' EXIT; trap 'exit 0' INT TERM
python3 -u painel_claude.py "$@" & S=$!; echo "A cena leva ~1 min para abrir; a bolinha fica verde quando estiver pronta."; (sleep 2; xdg-open http://127.0.0.1:8620 >/dev/null 2>&1) & wait -n $S $T; echo "a tela ou o túnel caiu"
