#!/usr/bin/env python
"""
MCP DO PROMETHEUS (21/12/2026): as ferramentas do robô para o CLAUDE CODE (sem chave de API, na assinatura).
Precisa do pacote mcp 1.x (pip install "mcp<2"; no 2.x o FastMCP virou MCPServer).
Repassa cada ferramenta ao servidor_opus.py (HTTP local, porta 8612), que leva a mão direita do G1 pelo executor.

    # o servidor_opus.py e a cabine no ar; então, na PGX, uma vez:
    claude mcp add robo -- ~/miniforge3/envs/wla/bin/python ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/mcp_robo.py
    claude          # e peça: "pegue a caneca branca"
(com --cerebro claude-code o servidor_opus.py chama o `claude -p` sozinho a cada tarefa da cabine)
"""
import argparse
import base64
import json
import urllib.request

from mcp.server.fastmcp import FastMCP, Image

ap = argparse.ArgumentParser()
ap.add_argument("--porta", type=int, default=8612)
A = ap.parse_args()
URL = f"http://127.0.0.1:{A.porta}"
mcp = FastMCP("robo")


def _chama(nome, entrada=None):
    corpo = json.dumps({"nome": nome, "entrada": entrada or {}}).encode()
    req = urllib.request.Request(f"{URL}/ferramenta", data=corpo, headers={"Content-Type": "application/json"})
    try:
        r = json.loads(urllib.request.urlopen(req, timeout=60).read())
    except Exception as e:  # noqa: BLE001
        return f"servidor do robô fora do ar ({e}): suba o sobe_opus.sh e a cabine"
    res = r.get("resultado")
    if isinstance(res, list):   # blocos de texto/imagem (ver)
        out = []
        for b in res:
            if b.get("type") == "text":
                out.append(b["text"])
            elif b.get("type") == "image":
                out.append(Image(data=base64.b64decode(b["source"]["data"]), format="jpeg"))
        return out
    return ("ERRO: " if r.get("erro") else "") + str(res)


@mcp.tool()
def ver() -> list:
    """Imagens atuais (câmera da cabeça com a mão direita medida em vermelho e o alvo em verde, régua de pixels;
    câmera do punho direito) e o estado da mão (posição em cm na pelvis, dedos, pressão das almofadas)."""
    return _chama("ver")


@mcp.tool()
def apontar(u: float, v: float) -> str:
    """Converte o pixel (u = coluna, v = linha) da câmera da CABEÇA (640x480) em x, y, z (cm, pelvis: x frente,
    y esquerda, z cima), pela profundidade medida."""
    return _chama("apontar", {"u": u, "v": v})


@mcp.tool()
def mover_mao(x: float, y: float, z: float, velocidade_cm_s: float = 5.0) -> str:
    """Leva a mão direita até x, y, z (cm, pelvis) em linha reta e espera chegar ou parar. Perto de objetos use 2-3 cm/s."""
    return _chama("mover_mao", {"x": x, "y": y, "z": z, "velocidade_cm_s": velocidade_cm_s})


@mcp.tool()
def ajustar_mao(dx: float, dy: float, dz: float, velocidade_cm_s: float = 3.0) -> str:
    """Move a mão direita dx, dy, dz cm a partir da posição medida agora."""
    return _chama("ajustar_mao", {"dx": dx, "dy": dy, "dz": dz, "velocidade_cm_s": velocidade_cm_s})


@mcp.tool()
def girar_mao(roll: float, pitch: float, yaw: float) -> str:
    """Gira a mão direita (graus, eixos da pelvis), no máximo 30 graus por eixo por chamada."""
    return _chama("girar_mao", {"roll": roll, "pitch": pitch, "yaw": yaw})


@mcp.tool()
def girar_tronco(graus: float) -> str:
    """Gira a cintura (yaw) até 'graus' (absoluto, + = esquerda, -30..30): alcança objetos mais ao centro com a mão direita."""
    return _chama("girar_tronco", {"graus": graus})


@mcp.tool()
def dedos(fechamento: float) -> str:
    """Fecha a mão direita até 'fechamento' (0 = aberta, 1 = fechada) em ~1 s; devolve dedos e pressão."""
    return _chama("dedos", {"fechamento": fechamento})


@mcp.tool()
def concluir(sucesso: bool, resumo: str) -> str:
    """Termina a tarefa; a mão fica onde está."""
    return _chama("concluir", {"sucesso": sucesso, "resumo": resumo})


@mcp.tool()
def tarefa() -> str:
    """A tarefa atual da cabine, se o executor está vivo e o estado da mão."""
    try:
        return urllib.request.urlopen(f"{URL}/tarefa", timeout=5).read().decode()
    except Exception as e:  # noqa: BLE001
        return f"servidor do robô fora do ar ({e})"


if __name__ == "__main__":
    mcp.run()
