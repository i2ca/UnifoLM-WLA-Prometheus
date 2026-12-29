#!/bin/bash
# pagina.sh [HOST] [PORTA]: página ao vivo (só leitura). Padrão: só nesta máquina; HOST=0.0.0.0 abre para a rede.
cd "$(dirname "$(readlink -f "$0")")"; source ambiente.sh
exec python pagina.py --host "${1:-127.0.0.1}" --porta "${2:-8611}"
