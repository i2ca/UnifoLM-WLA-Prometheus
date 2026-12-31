#!/bin/bash
# cafe_claude_real.sh: o chat do Claude no robô REAL (tela em http://127.0.0.1:8621). Roda no notebook. Sozinho não mexe nada: o robô só anda quando VOCÊ abre o executor na PGX e aperta um botão na cabine. Ctrl+C fecha tudo.
#   em inglês (Claude, voz e tela):  IDIOMA=en bash cafe_claude_real.sh        já no Opus: MODELO=claude-opus-5-6
#   duas mãos e tronco liberados; para voltar às travas antigas (só a direita, 5 cm/s, tronco parado): cafe_claude_real.sh --com_travas
cd "$(dirname "$0")"
claude auth status >/dev/null 2>&1 || { echo "o Claude está sem login neste notebook: rode  claude auth login"; exit 1; }
IDIOMA=${IDIOMA:-pt}; V0=; [ "$IDIOMA" = en ] && V0="--voz am_michael"
bash gemini_real.sh --painel_chat $V0 "$@" & G=$!; trap 'kill $G $S $V 2>/dev/null; wait $G 2>/dev/null' EXIT; trap 'exit 0' INT TERM
for i in $(seq 1 60); do (echo > /dev/tcp/127.0.0.1/8632) 2>/dev/null && break; kill -0 $G 2>/dev/null || exit 1; sleep .5; done
python3 -u painel_claude.py --porta 8621 --ferramentas 8632 --fora "" --cabine "http://${PGX_IP:-192.168.123.165}:8090" --idioma $IDIOMA ${MODELO:+--modelo $MODELO} & S=$!
(echo > /dev/tcp/127.0.0.1/8622) 2>/dev/null || { ${PY:-$HOME/miniconda3/envs/prometheus-teste/bin/python} -u cameras_ao_vivo.py & V=$!; }      # vídeo do robô sempre ao vivo na tela; se cair, o resto continua
E1="--braco-esquerdo ativo --esquerda-juntas --cintura yaw --cintura-yaw-max 0.6"; [[ " $* " == *" --com_travas "* ]] && E1="--braco-esquerdo parado --cintura parada"
echo; echo "NA PGX, com o pânico na mão, em lerobot-ext/wla:"; echo "  POSE=inicial bash sobe_cabine_wla.sh $E1 --peso-repouso 0.0002 --caixa-mao 0.30 0.50 0.50 0.40"; echo "Depois do Enter e da pose inicial, é só conversar na tela. \"Parar\" segura a posição; emergência é o cogumelo."
(sleep 2; xdg-open http://127.0.0.1:8621 >/dev/null 2>&1) & wait -n $S $G; echo "a tela ou o servidor caiu"
