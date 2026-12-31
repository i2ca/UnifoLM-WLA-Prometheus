"""Página dos testes nas cozinhas: fica sempre no ar e mostra a simulação que estiver rodando (só leitura).
    python3 pagina.py --host 10.9.8.232 --porta 8611"""
import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer

AQUI, VIVO = Path(__file__).resolve().parent, Path("/dev/shm/lw_cafe")
VISTAS = {}      # câmeras pedidas nos últimos segundos: o simulador atualiza só essas depressa


def junta():
    """Vários simuladores ao mesmo tempo (um estado_*.json cada) viram um estado só."""
    es = sorted((json.loads(p.read_text()) for p in VIVO.glob("estado_*.json")), key=lambda e: -e["t"]); ag = time.time()
    if not es:
        return {"fase": "nenhum teste", "cozinhas": {}, "t": 0, "idade": 0}
    novos = [e for e in es if ag - e["t"] < 15 or (e["fase"] != "ao vivo" and "erro" not in e["fase"] and ag - e["t"] < 240)]
    vivos = [e for e in novos if e["fase"] == "ao vivo"]
    if not vivos:
        if novos:
            fs = [e["fase"] for e in novos]; pr = sum(f.startswith("pronto") for f in fs); ab = [f for f in fs if not f.startswith("pronto")]
            return {"nome": f"{sum(len(e['pedidas']) for e in novos)} cozinhas", "fase": f"{pr} de {len(fs)} simuladores prontos" + (f", {ab[0]}" if ab else ""), "cozinhas": {}, "t": ag, "idade": 0}
        return {**es[0], "idade": ag - es[0]["t"]}
    coz = {k: c for e in vivos for k, c in e["cozinhas"].items()}; falta = [e["fase"] for e in novos if e["fase"] != "ao vivo"]
    return {"nome": f"{len(coz)} cozinhas" + (f" (abrindo mais: {falta[0]})" if falta else ""), "fase": "ao vivo", "contas": max((e.get("contas") or {} for e in vivos), key=lambda c: sum(map(sum, c.values())), default={}), "fora": all(e.get("fora") for e in vivos), "t": vivos[0]["t"], "fps": min(e["fps"] for e in vivos),
            "cozinhas": dict(sorted(coz.items(), key=lambda x: int(x[0]))), "idade": ag - vivos[0]["t"]}


class Web(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        c = self.path.split("?")[0]
        try:
            if c == "/":
                tipo, corpo = "text/html; charset=utf-8", (AQUI / "cozinhas.html").read_bytes()
            elif c == "/estado":
                e = junta(); tipo, corpo = "application/json", json.dumps(e).encode()
            elif re.fullmatch(r"/jpg/[a-z_]+/[0-9]+", c):
                _, _, cam, k = c.split("/"); (VIVO / "olhando").write_text(cam); VISTAS[cam] = time.time(); (VIVO / "olhando_todas").write_text(" ".join(c for c, t in list(VISTAS.items()) if time.time() - t < 3)); tipo, corpo = "image/jpeg", (VIVO / f"{cam}_{k}.jpg").read_bytes()
            else:
                return self.send_error(404)
        except OSError:
            return self.send_error(404)
        self.send_response(200); self.send_header("Content-Type", tipo); self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(corpo))); self.end_headers()
        try:
            self.wfile.write(corpo)
        except (BrokenPipeError, ConnectionResetError):
            pass


class Servidor(ThreadingHTTPServer):
    def server_bind(self):      # sem a busca do nome da máquina no DNS, que atrasava a abertura
        TCPServer.server_bind(self); self.server_name, self.server_port = self.server_address[:2]


ap = argparse.ArgumentParser(); ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--porta", type=int, default=8611)
a = ap.parse_args(); print(f"http://{a.host}:{a.porta}", flush=True); Servidor((a.host, a.porta), Web).serve_forever()
