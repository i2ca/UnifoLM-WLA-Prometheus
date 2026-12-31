#!/bin/bash
# Teste no robô real pela cabine (http://<pgx>:8090), com um botão por tarefa e SEM limite de tempo:
# o robô só faz o que você apertar; "parar" segura a posição; emergência = cogumelo.
#   bash testa_tarefas_cafe.sh sim            modelo da cozinha simulada (cafe_sim_c1, PASSO=5000)
#   bash testa_tarefas_cafe.sh v16            modelo da mesa real (caneca, coador, chaleira)
#   bash testa_tarefas_cafe.sh v15            mesa real, sem a chaleira
#   ESQ=ativo bash testa_tarefas_cafe.sh sim  liga o braço esquerdo e os botões do pote
#   so_servidor no 2º argumento: carrega o modelo e não abre o robô.   Extras vão para o roda_wla_real.py.
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; M=${1:-sim}; shift; ESQ=${ESQ:-parado}
B=("pegar caneca=Pick up the white mug." "caneca → coador=Place the white mug under the coffee dripper." "pegar chaleira=Pick up the electric kettle by its handle.")
X=()
case "$M" in
  sim) export RUN=cafe_sim_c1 PASSO=${PASSO:-5000} UNNORM=Prometheus_Sim_Cafe SERVIDOR_EXTRA="--barras manter --tato-sens-s 0 --atencao 0"
       B+=("derramar no coador=Pour the kettle into the coffee dripper." "chaleira → base=Place the kettle on its base."
           "tirar caneca do coador=Pick up the white mug from under the coffee dripper." "caneca → bancada=Place the white mug on the counter.")
       [ "$ESQ" = ativo ] && B+=("abrir pote=Open the lid of the coffee jar." "fechar pote=Close the lid of the coffee jar.")
       X=(--colocar-z-max 999);;      # sem a ida à "partida do colocar" (era só da caneca; com a chaleira na mão bateria na mesa)
  v15) export RUN=prometheus_v15 PASSO=${PASSO:-2500} UNNORM=Prometheus_Cafe2 SERVIDOR_EXTRA="--tato-sens-s 0 --atencao 0"; B=("${B[@]:0:2}");;      # não treinou a chaleira
  v16) export RUN=prometheus_v16 PASSO=${PASSO:-2500} UNNORM=Prometheus_Cafe2 SERVIDOR_EXTRA="--tato-sens-s 0 --atencao 0";;
  *) echo "use: sim, v15 ou v16"; exit 1;;
esac
C=${UNIFOLM_WLA:-$HOME/DEV/unifolm-wla}/playground/Checkpoints/$RUN/checkpoints/steps_${PASSO}_model.safetensors
[ -s "$C" ] || { echo "falta o modelo nesta máquina: $C"; exit 1; }
if ! pgrep -af "servidor_wla_[d]ex3.py" | grep -q "Checkpoints/$RUN --lora_passo $PASSO "; then
  bash "$D/sobe_wla_servidor_dex3.sh" "$PASSO"; echo -n "carregando"
  for i in $(seq 1 90); do (echo > /dev/tcp/127.0.0.1/8601) 2>/dev/null && break; grep -q Traceback ~/wla_servidor_dex3.log && { tail -20 ~/wla_servidor_dex3.log; exit 1; }; echo -n .; sleep 3; done; echo
fi
(echo > /dev/tcp/127.0.0.1/8601) 2>/dev/null || { echo "o servidor do modelo não subiu: veja ~/wla_servidor_dex3.log"; exit 1; }
echo "modelo no ar: $RUN passo $PASSO"; [ "$1" = so_servidor ] && exit 0
TERMINOU=${TERMINOU:-0} FALA=0 exec bash "$D/sobe_cabine_wla.sh" --braco-esquerdo "$ESQ" "${X[@]}" --atalhos "${B[@]}" "$@"
