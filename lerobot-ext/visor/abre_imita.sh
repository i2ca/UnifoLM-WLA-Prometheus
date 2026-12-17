#!/bin/bash
# O robô te imita: vídeo do óculos | G1 do URDF fazendo a ação convertida (mesmo GLX do Studio no Wayland).
#   bash abre_imita.sh ~/assistente_ar/gravacoes/<sessão> [--salvar]
export QT_QPA_PLATFORM=xcb QT_XCB_GL_INTEGRATION=xcb_glx PYOPENGL_PLATFORM=glx PYQTGRAPH_QT_LIB=PyQt5
exec ~/DEV/visor_env/bin/python "$(dirname "$(readlink -f "$0")")/imita_gravacao.py" "$@"
