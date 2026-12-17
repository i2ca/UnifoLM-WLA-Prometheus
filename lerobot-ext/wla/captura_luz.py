#!/usr/bin/env python
"""CAPTURA DA LUZ DA CHALEIRA (05/11) — fotos rotuladas "acesa" / "apagada" da câmera da cabeça, para o ER-1 aprender
(e ser conferido) se a chaleira LIGOU.

Página em http://<pgx>:8604/ : a câmera ao vivo, os botões LUZ ACESA / LUZ APAGADA / PARAR e o recorte da chaleira.
Com um botão ligado, salva --fps fotos por segundo em <pasta>/acesa ou <pasta>/apagada (o nome tem a hora). O recorte
(frações x0,y0,x1,y1 da imagem, em volta da luz) fica em <pasta>/recorte.json e é desenhado sobre a imagem; o botão
"perguntar ao ER-1" faz a pergunta na hora, com o recorte, e mostra a resposta.

A imagem vem do servidor do ER-1 (er1_pergunta.py, /camera/head_stereo_left.jpg): ele já sobe com o init.

    python captura_luz.py [--pasta ~/luz_chaleira] [--er1 http://127.0.0.1:8098] [--fps 2] [--porta 8604]

Depois: valida_luz_er1.py (o ER-1 acerta?).
"""
import argparse
import json
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PERGUNTA = "Is the small red power light of the electric kettle turned on?"

PAGINA = """<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><title>Luz da chaleira</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--fundo:#0e1116;--card:#171b22;--texto:#e4e6eb;--apagado:#8b93a1;--verde:#3fb950;--vermelho:#f85149;--amarelo:#e3b341}
body{margin:0;background:var(--fundo);color:var(--texto);font:15px system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:14px 16px}
h1{font-size:18px;margin:0 0 10px}
.caixa{position:relative;background:#000;border-radius:8px;overflow:hidden}
.caixa img{width:100%;display:block}
#rec{position:absolute;border:2px solid var(--amarelo);pointer-events:none}
.bts{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}
button{font:inherit;padding:10px 16px;border-radius:8px;border:1px solid #333a45;background:var(--card);color:var(--texto);cursor:pointer}
button.on{outline:3px solid currentColor}
#acesa{color:var(--vermelho)} #apagada{color:var(--apagado)} #parar{color:var(--amarelo)}
.linha{display:flex;flex-wrap:wrap;gap:12px;align-items:center;color:var(--apagado)}
input{font:inherit;background:var(--card);color:var(--texto);border:1px solid #333a45;border-radius:6px;padding:6px 8px;width:190px}
#estado{font-size:17px;margin:6px 0}
#resp{margin-top:8px;font-size:16px}
</style></head><body><main>
<h1>Luz da chaleira — fotos para o ER-1</h1>
<div class="caixa"><img id="cam" alt="câmera da cabeça"><div id="rec"></div></div>
<div id="estado">parado</div>
<div class="bts">
  <button id="acesa" onclick="modo('acesa')">● LUZ ACESA</button>
  <button id="apagada" onclick="modo('apagada')">○ LUZ APAGADA</button>
  <button id="parar" onclick="modo('')">■ PARAR</button>
</div>
<div class="linha">recorte (x0,y0,x1,y1): <input id="rcampo"> <button onclick="salvaRecorte()">salvar recorte</button>
  <button onclick="pergunta()">perguntar ao ER-1</button> <span>arraste na imagem para desenhar o recorte</span></div>
<div id="resp"></div>
</main><script>
const $ = id => document.getElementById(id);
let rec = null, atual = '';
async function busca(u, o = {}, ms = 4000) {
  const ab = new AbortController(), t = setTimeout(() => ab.abort(), ms);
  try { return await fetch(u, {cache: 'no-store', ...o, signal: ab.signal}); } finally { clearTimeout(t); }
}
function desenha() {
  const r = $('rec'); if (!rec) { r.style.display = 'none'; return; }
  const [x0, y0, x1, y1] = rec; r.style.display = 'block';
  Object.assign(r.style, {left: x0 * 100 + '%', top: y0 * 100 + '%', width: (x1 - x0) * 100 + '%', height: (y1 - y0) * 100 + '%'});
}
const img = $('cam');
function liga() { img.__t = Date.now(); img.src = 'cam.jpg?t=' + img.__t; }
img.onload = () => setTimeout(liga, 150); img.onerror = () => setTimeout(liga, 1000);
setInterval(() => { if (Date.now() - img.__t > 4000) liga(); }, 1500); liga();
let ini = null;
img.parentElement.onmousedown = e => { const b = img.getBoundingClientRect(); ini = [(e.clientX - b.left) / b.width, (e.clientY - b.top) / b.height]; e.preventDefault(); };
window.onmouseup = e => { if (!ini) return; const b = img.getBoundingClientRect();
  const p = [(e.clientX - b.left) / b.width, (e.clientY - b.top) / b.height].map(v => Math.min(1, Math.max(0, v)));
  rec = [Math.min(ini[0], p[0]), Math.min(ini[1], p[1]), Math.max(ini[0], p[0]), Math.max(ini[1], p[1])].map(v => +v.toFixed(3));
  ini = null; $('rcampo').value = rec.join(','); desenha(); };
async function salvaRecorte() {
  rec = $('rcampo').value.split(',').map(Number); desenha();
  await busca('recorte', {method: 'POST', body: JSON.stringify(rec)});
}
async function modo(m) { await busca('modo?m=' + m, {method: 'POST'}); }
async function pergunta() {
  $('resp').textContent = 'perguntando...';
  try { const r = await (await busca('pergunta', {method: 'POST'}, 30000)).json();
    $('resp').textContent = r.erro ? 'erro: ' + r.erro : `ER-1: ${r.resposta} (${r.ms} ms)`; }
  catch (_) { $('resp').textContent = 'ER-1 não respondeu'; }
}
async function tique() {
  try { const e = await (await busca('estado.json')).json(); atual = e.modo;
    for (const k of ['acesa', 'apagada']) $(k).classList.toggle('on', e.modo === k);
    $('estado').textContent = (e.modo ? `GRAVANDO "${e.modo}"` : 'parado') + ` · acesa ${e.n.acesa} · apagada ${e.n.apagada}` + (e.erro ? ` · ⚠️ ${e.erro}` : '');
    if (!rec && e.recorte) { rec = e.recorte; $('rcampo').value = rec.join(','); desenha(); }
  } catch (_) { $('estado').textContent = 'página sem resposta'; }
  setTimeout(tique, 500);
}
tique();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pasta", default=str(Path.home() / "luz_chaleira"))
    ap.add_argument("--er1", default="http://127.0.0.1:8098")
    ap.add_argument("--cam", default="head_stereo_left")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--porta", type=int, default=8604)
    a = ap.parse_args()
    pasta = Path(a.pasta).expanduser()
    for k in ("acesa", "apagada"):
        (pasta / k).mkdir(parents=True, exist_ok=True)
    arq_rec = pasta / "recorte.json"
    estado = {"modo": "", "erro": "", "recorte": json.loads(arq_rec.read_text()) if arq_rec.exists() else None}
    url_cam = f"{a.er1}/camera/{a.cam}.jpg"

    def quadro():
        with urllib.request.urlopen(url_cam, timeout=2) as r:
            return r.read()

    def grava():
        while True:
            t0 = time.time()
            m = estado["modo"]
            if m:
                try:
                    jpg = quadro()
                    (pasta / m / time.strftime(f"%Y%m%d_%H%M%S_{int(t0 * 1000) % 1000:03d}.jpg")).write_bytes(jpg)
                    estado["erro"] = ""
                except Exception as e:  # noqa: BLE001
                    estado["erro"] = f"sem câmera ({e})"
            time.sleep(max(0.05, 1.0 / a.fps - (time.time() - t0)))

    threading.Thread(target=grava, daemon=True).start()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _manda(self, corpo, tipo, cod=200):
            self.send_response(cod)
            self.send_header("Content-Type", tipo)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(corpo)))
            self.end_headers()
            self.wfile.write(corpo)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            if u.path == "/":
                return self._manda(PAGINA.encode(), "text/html; charset=utf-8")
            if u.path == "/cam.jpg":
                try:
                    return self._manda(quadro(), "image/jpeg")
                except Exception:  # noqa: BLE001
                    return self._manda(b"sem camera", "text/plain", 503)
            if u.path == "/estado.json":
                n = {k: len(list((pasta / k).glob("*.jpg"))) for k in ("acesa", "apagada")}
                return self._manda(json.dumps({**estado, "n": n}).encode(), "application/json")
            self._manda(b"nao achei", "text/plain", 404)

        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            corpo = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
            if u.path == "/modo":
                m = urllib.parse.parse_qs(u.query).get("m", [""])[0]
                estado["modo"] = m if m in ("acesa", "apagada") else ""
                print(f"[captura] modo: {estado['modo'] or 'parado'}", flush=True)
                return self._manda(b'{"ok":true}', "application/json")
            if u.path == "/recorte":
                estado["recorte"] = [float(v) for v in json.loads(corpo)]
                arq_rec.write_text(json.dumps(estado["recorte"]))
                return self._manda(b'{"ok":true}', "application/json")
            if u.path == "/pergunta":
                q = {"q": PERGUNTA, "cam": a.cam, "lora": "0"}
                if estado["recorte"]:
                    q["recorte"] = ",".join(str(v) for v in estado["recorte"])
                try:
                    with urllib.request.urlopen(f"{a.er1}/pergunta?" + urllib.parse.urlencode(q), timeout=30) as r:
                        return self._manda(r.read(), "application/json")
                except Exception as e:  # noqa: BLE001
                    return self._manda(json.dumps({"erro": str(e)}).encode(), "application/json")
            self._manda(b"nao achei", "text/plain", 404)

    print(f"📷 captura da luz em http://0.0.0.0:{a.porta}/ -> {pasta} ({a.fps} fotos/s)", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.porta), H).serve_forever()


if __name__ == "__main__":
    main()
