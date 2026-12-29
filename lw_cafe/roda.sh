#!/bin/bash
# roda.sh [opções do cozinhas_web.py]: as cozinhas ao vivo com movimentos gravados (usado pelo abre.sh)
cd "$(dirname "$(readlink -f "$0")")"; source ambiente.sh
exec python cozinhas_web.py --headless --enable_cameras "$@"
