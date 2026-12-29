#!/bin/bash
# grava_tudo.sh PASTA COTA COZINHA...: uma cozinha de cada vez até a cota de cada tarefa. Pode parar e religar: continua de onde estava.
P=$(realpath -m "$1"); C=$2; shift 2; for k in "$@"; do echo "$(date '+%d/%m %H:%M') cozinha $k começou"; bash "$(dirname "$(readlink -f "$0")")/gera.sh" "$P" $k $C; echo "$(date '+%d/%m %H:%M') cozinha $k acabou"; done
echo "$(date '+%d/%m %H:%M') TUDO PRONTO"
