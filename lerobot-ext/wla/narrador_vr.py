#!/usr/bin/env python
"""NARRADOR VR (13/11/2026) — SEM ROBÔ: o ER-1 da PGX vê pela câmera do PRÓPRIO ÓCULOS (ou do celular/notebook),
você faz as coisas com as suas mãos e ele fala no alto-falante do óculos o que você está fazendo.

    python3 narrador_vr.py            # depois, no navegador do Quest: https://<ip deste notebook>:8613
    (certificado autoassinado: "Avançado" -> "Continuar"; permitir a câmera; tocar em "Começar")

A página manda um quadro a cada poucos segundos; este servidor passa o quadro para a PGX (ssh, conexão reaproveitada),
pergunta ao ER-1 (er1_pergunta.py, porta 8098, &img=) e gera a voz no Kokoro (túnel ssh para a porta 8099 da PGX).
Cada quadro + frase fica em ~/narrador_vr/<data>/ (para depois ensinar o ER-1 / o WLA com as suas demonstrações).
"""
import argparse
import difflib
import json
import ssl
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent          # lerobot-ext (cert.pem / key.pem do teleop)
PERGUNTA = ("Esta imagem é a visão em primeira pessoa de uma pessoa usando as próprias mãos. Diga, em UMA frase curta "
            "em português começando com \"Você está\", o que a pessoa está fazendo agora e com qual objeto. Se as "
            "mãos não aparecem, diga o que está na frente dela.")

PAGINA = r"""<!doctype html><html lang=pt-BR><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Narrador ER-1</title><style>
:root{--bg:#0e1014;--card:#1a1d24;--txt:#eef0f4;--sub:#9aa3b2;--ok:#3ccf7a;--lento:#f2c14e;--fora:#ef5350;--acc:#6aa9ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:18px system-ui,sans-serif}
#tela{position:relative;max-width:1100px;margin:16px auto;aspect-ratio:16/9;background:#000;border-radius:14px;overflow:hidden}
video{width:100%;height:100%;object-fit:cover}
#topo{position:absolute;top:12px;left:12px;right:12px;display:flex;gap:8px;flex-wrap:wrap;justify-content:center}
.p{display:inline-flex;align-items:center;gap:7px;padding:6px 12px;border-radius:9px;background:rgba(20,22,28,.72);border:1px solid #333a46;font-size:16px}
.d{width:10px;height:10px;border-radius:50%;background:var(--fora)}
#leg{position:absolute;left:50%;transform:translateX(-50%);bottom:16px;width:86%;padding:12px 16px;border-radius:10px;
background:rgba(20,22,28,.82);border:1px solid #3a4250;font-size:22px;display:flex;gap:10px;align-items:center;transition:opacity .6s}
#leg small{margin-left:auto;color:var(--sub);font-size:14px;white-space:nowrap}
#mira{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:var(--sub)}
#ctl{max-width:1100px;margin:0 auto 16px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;padding:0 16px}
button,select{font-size:18px;padding:10px 18px;border-radius:9px;border:1px solid #3a4250;background:var(--card);color:var(--txt)}
#hist{max-width:1100px;margin:0 auto;padding:0 16px;color:var(--sub);font-size:15px;line-height:1.6}
</style>
<div id=tela><video id=v autoplay playsinline muted></video><div id=mira>toque em "Começar" e permita a câmera</div>
<div id=topo><span class=p id=pc><span class=d></span>câmera</span><span class=p id=pe><span class=d></span>ER-1</span>
<span class=p id=pv><span class=d></span>voz</span><span class=p id=pn>0 frases</span></div>
<div id=leg style="opacity:0"><span>🔊</span><span id=lt>…</span><small id=lh></small></div></div>
<div id=ctl><button id=b>Começar</button><select id=cam></select>
<label>a cada <select id=iv><option>2<option selected>3<option>5<option>8</select> s</label>
<label><input type=checkbox id=mudo> sem voz</label></div><div id=hist></div>
<script>
const $=id=>document.getElementById(id),au=new Audio();let rodando=false,stream=null,n=0,tLeg=0;
const dot=(id,c,txt)=>{const e=$(id);e.querySelector('.d').style.background=`var(--${c})`;if(txt)e.lastChild.textContent=txt};
async function listaCams(){const ds=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind=='videoinput');
 $('cam').innerHTML=ds.map((d,i)=>`<option value="${d.deviceId}">${d.label||'câmera '+(i+1)}</option>`).join('')}
async function abre(id){if(stream)stream.getTracks().forEach(t=>t.stop());
 stream=await navigator.mediaDevices.getUserMedia({video:id?{deviceId:{exact:id},width:1280,height:960}:{facingMode:'environment',width:1280,height:960},audio:false});
 $('v').srcObject=stream;$('mira').style.display='none';dot('pc','ok')}
$('cam').onchange=()=>abre($('cam').value).catch(e=>alert(e));
$('b').onclick=async()=>{au.muted=true;au.play().catch(()=>{});au.muted=false;
 if(rodando){rodando=false;$('b').textContent='Começar';return}
 try{await abre($('cam').value||null);await listaCams()}catch(e){$('mira').textContent='sem câmera: '+e;dot('pc','fora');return}
 rodando=true;$('b').textContent='Parar';laco()};
async function laco(){while(rodando){const t0=Date.now();try{
 const v=$('v'),c=document.createElement('canvas');c.width=640;c.height=Math.round(640*v.videoHeight/v.videoWidth)||480;
 c.getContext('2d').drawImage(v,0,0,c.width,c.height);const jpg=await new Promise(r=>c.toBlob(r,'image/jpeg',.85));
 const r=await (await fetch('/quadro?voz='+($('mudo').checked?0:1),{method:'POST',body:jpg})).json();
 if(r.erro){dot('pe','fora','ER-1: '+r.erro.slice(0,40))}else{
  dot('pe',r.ms>2500?'lento':'ok',`ER-1 ${(r.ms/1000).toFixed(1)} s`);dot('pv',r.voz?'ok':($('mudo').checked?'lento':'fora'));
  if(r.nova){n++;$('pn').textContent=n+' frases';$('lt').textContent=r.texto;$('lh').textContent=r.hora;$('leg').style.opacity=1;tLeg=Date.now();
   $('hist').innerHTML=`<div>${r.hora} — ${r.texto}</div>`+$('hist').innerHTML;
   if(r.wav){au.src=r.wav;au.play().catch(()=>{});await new Promise(ok=>{au.onended=ok;setTimeout(ok,12000)})}}}
 }catch(e){dot('pe','fora','ER-1 fora')}
 if(Date.now()-tLeg>8000)$('leg').style.opacity=.25;
 await new Promise(r=>setTimeout(r,Math.max(200,$('iv').value*1000-(Date.now()-t0))))}}
</script></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pgx", default="192.168.123.165")
    ap.add_argument("--porta", type=int, default=8613)
    ap.add_argument("--kokoro", default="http://127.0.0.1:8099")
    ap.add_argument("--voz", default="pm_alex")
    ap.add_argument("--vel", type=float, default=1.15)
    ap.add_argument("--repete", type=float, default=0.8, help="não repete frase com semelhança acima disso")
    a = ap.parse_args()

    pasta = Path.home() / "narrador_vr" / time.strftime("%Y%m%d")
    pasta.mkdir(parents=True, exist_ok=True)
    ctl = ["-o", "ControlMaster=auto", "-o", f"ControlPath={Path.home()}/.ssh/narrador_%r@%h", "-o", "ControlPersist=30m"]
    try:
        urllib.request.urlopen(f"{a.kokoro}/vozes", timeout=3).read()
    except Exception:
        print("🔌 túnel ssh para o Kokoro da PGX", flush=True)
        subprocess.run(["ssh", *ctl, "-fN", "-o", "ExitOnForwardFailure=yes", "-L",
                        f"{a.kokoro.rsplit(':', 1)[1]}:127.0.0.1:8099", a.pgx], check=False)
    trava, est = threading.Lock(), {"n": 0, "ant": "", "falas": {}}

    def pergunta(jpg: bytes) -> dict:
        with trava:                                   # um quadro por vez (o ER-1 é um só)
            est["n"] += 1
            n = est["n"]
            (pasta / f"{n:05d}.jpg").write_bytes(jpg)
            remoto = "/tmp/narrador_vr_quadro.jpg"
            p = subprocess.run(["ssh", *ctl, a.pgx, f"cat > {remoto}"], input=jpg, capture_output=True, timeout=10)
            if p.returncode:
                return {"erro": "ssh PGX: " + p.stderr.decode()[-80:]}
            url = f"http://{a.pgx}:8098/pergunta?" + urllib.parse.urlencode(
                {"livre": 1, "max": 45, "lora": 0, "img": remoto, "q": PERGUNTA})
            r = json.loads(urllib.request.urlopen(url, timeout=30).read())
            if r.get("erro"):
                return {"erro": r["erro"]}
            texto = (r.get("cru") or r.get("resposta") or "").strip()
            nova = bool(texto) and difflib.SequenceMatcher(None, texto.lower(), est["ant"].lower()).ratio() < a.repete
            if nova:
                est["ant"] = texto
            out = {"texto": texto, "ms": r.get("ms", 0), "nova": nova, "hora": time.strftime("%H:%M:%S"), "n": n}
            with open(pasta / "frases.jsonl", "a") as f:
                f.write(json.dumps({**out, "t": time.time(), "quadro": f"{n:05d}.jpg"}, ensure_ascii=False) + "\n")
            return out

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
            p = self.path.split("?")[0]
            if p.startswith("/fala/") and p[6:] in est["falas"]:
                return self._manda(est["falas"][p[6:]], "audio/wav")
            self._manda(PAGINA.encode(), "text/html; charset=utf-8")

        def do_POST(self):
            if not self.path.startswith("/quadro"):
                return self._manda(b"{}", "application/json", 404)
            jpg = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                r = pergunta(jpg)
            except Exception as e:
                r = {"erro": str(e)[:120]}
            if r.get("nova") and "voz=1" in self.path:
                try:
                    wav = urllib.request.urlopen(f"{a.kokoro}/fala?" + urllib.parse.urlencode(
                        {"texto": r["texto"], "voz": a.voz, "vel": a.vel}), timeout=10).read()
                    nome = f"{r['n']}.wav"
                    est["falas"] = {k: v for k, v in list(est["falas"].items())[-5:]}
                    est["falas"][nome] = wav
                    r.update(wav=f"/fala/{nome}", voz=True)
                except Exception as e:
                    print(f"   sem voz: {e}", flush=True)
            if "erro" in r:
                print(f"⚠️ {r['erro']}", flush=True)
            elif r.get("nova"):
                print(f"{r['hora']} ({r['ms']} ms) {r['texto']}", flush=True)
            self._manda(json.dumps(r, ensure_ascii=False).encode(), "application/json")

    srv = ThreadingHTTPServer(("0.0.0.0", a.porta), H)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(RAIZ / "cert.pem"), str(RAIZ / "key.pem"))
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    ips = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
    print("🎧 narrador VR (sem robô). No navegador do óculos:", flush=True)
    for ip in ips:
        if ip.startswith(("192.168.", "10.")):
            print(f"      https://{ip}:{a.porta}", flush=True)
    print(f"   quadros e frases em {pasta}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
