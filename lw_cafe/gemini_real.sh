#!/bin/bash
# gemini_real.sh: o Gemini no lugar do WLA, no robô REAL (só caneca e coador). Roda no NOTEBOOK, que tem internet; um túnel o faz aparecer na PGX na porta 8601.
# Sozinho ele não mexe nada: o robô só anda quando VOCÊ abre a cabine na PGX e aperta um botão (comando impresso no fim). Ctrl+C aqui desliga.
cd "$(dirname "$0")"; PGX=${PGX:-mrwlker@192.168.123.165}; PY=${PY:-$HOME/miniconda3/envs/prometheus-teste/bin/python}
[[ " $* " == *" --ensaio "* || " $* " == *" --claude "* || " $* " == *" --painel_chat "* ]] || [ -s ~/.config/gemini_key ] || { echo "falta a chave neste notebook (~/.config/gemini_key)"; exit 1; }
(echo > /dev/tcp/127.0.0.1/8601) 2>/dev/null && { echo "a porta 8601 deste notebook já está em uso"; exit 1; }
ssh -o ConnectTimeout=6 $PGX 'ss -ltn | grep -q ":8601 "' 2>/dev/null; R=$?
[ $R = 0 ] && { echo "já há um modelo na porta 8601 da PGX: desligue-o antes"; exit 1; }; [ $R = 1 ] || { echo "não consegui falar com a PGX"; exit 1; }
[[ " $* " == *" --claude "* ]] && ! claude auth status >/dev/null 2>&1 && { echo "o Claude está sem login neste notebook: rode  claude auth login"; exit 1; }
# voz Kokoro na PGX (a mesma do ER-1); se já estiver no ar, usa a que está
ssh $PGX 'ss -ltn | grep -q ":8099 " || { cd ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla && screen -dmS voz bash -c "~/wla_testes/tts/kokoro_venv/bin/python -u voz_kokoro.py --porta 8099 > ~/voz_kokoro.log 2>&1"; }' 2>/dev/null
F=~/gemini_real/$(date +%m%d-%H%M%S); mkdir -p "$F"
$PY -u servidor_gemini.py --real --port 8601 --fotos "$F" "$@" > >(tee "$F/gemini.txt") 2>&1 & S=$!; T=; trap 'kill $S $T 2>/dev/null' EXIT; trap 'exit 0' INT TERM
for i in $(seq 1 20); do (echo > /dev/tcp/127.0.0.1/8601) 2>/dev/null && break; kill -0 $S 2>/dev/null || exit 1; sleep .5; done
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=5 -R 127.0.0.1:8601:127.0.0.1:8601 -L 127.0.0.1:8099:127.0.0.1:8099 $PGX 2>/dev/null & T=$!; sleep 3; kill -0 $T 2>/dev/null || { echo "o túnel para a PGX não abriu"; exit 1; }
echo; echo "PRONTO. O que o Gemini fizer aparece aqui; fotos em $F. Agora abra a cabine na PGX, com o pânico na mão."
wait -n $S $T; echo "o servidor ou o túnel caiu: o executor da PGX vai parar com erro"
