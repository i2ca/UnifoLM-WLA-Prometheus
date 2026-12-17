#!/bin/bash
# Abre o Prometheus Studio (Qt5 + OpenGL). No Wayland o Qt e o PyOpenGL têm que usar o MESMO GLX.
export QT_QPA_PLATFORM=xcb QT_XCB_GL_INTEGRATION=xcb_glx PYOPENGL_PLATFORM=glx PYQTGRAPH_QT_LIB=PyQt5
exec ~/DEV/visor_env/bin/python "$(dirname "$(readlink -f "$0")")/studio.py" "$@"
