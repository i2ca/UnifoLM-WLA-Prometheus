#!/bin/bash
# 29/12: troca SÓ o painel :8095 pelo código novo, sem derrubar a ponte (os braços continuam segurados). Não mexe o robô.
cd "$(dirname "$0")"
P=$(ss -ltnp | grep ':8095 ' | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
[ -n "$P" ] || { echo "o painel não está no ar: suba pelo init_prometheus-vla.sh"; exit 1; }
curl -s -m 3 http://127.0.0.1:8095/cintura.json | grep -q '"rodando": false' || { echo "o robô está indo para uma pose: espere parar e rode de novo"; exit 1; }
PY=$(readlink /proc/$P/exe); mapfile -d '' -t AMB < /proc/$P/environ      # mesmo python e mesmo ambiente do init
kill $P; for i in $(seq 1 20); do ss -ltn | grep -q ':8095 ' || break; sleep .3; done
nohup env -i "${AMB[@]}" $PY -u painel_diagnostico.py > ~/painel_diagnostico.log 2>&1 &
for i in $(seq 1 20); do sleep .5; curl -s -m 2 -o /dev/null http://127.0.0.1:8095/ && { echo "PRONTO: painel recarregado. Atualize a página no navegador."; exit 0; }; done
echo "FALHOU: veja ~/painel_diagnostico.log"; tail -5 ~/painel_diagnostico.log
