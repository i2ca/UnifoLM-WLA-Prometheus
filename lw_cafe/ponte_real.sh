#!/bin/bash
# ponte_real.sh [COZINHA 4|5] [caneca|chaleira]: a ponte com a altura da mesa real, tato e objetos nas posições do cafe3.
export LW_JEITO=2; exec bash "$(dirname "$0")/ponte.sh" ${1:-4} ${2:-caneca} --mesa_real "${@:3}"
