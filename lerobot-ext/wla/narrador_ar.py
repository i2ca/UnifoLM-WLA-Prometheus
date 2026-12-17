#!/usr/bin/env python
"""NARRADOR AR (13/11/2026) — SEM ROBÔ, dentro da realidade aumentada do Vuer (igual ao teleop): você vê o mundo real
pelo óculos, faz as coisas com as suas mãos, o ER-1 da PGX olha pela câmera do PRÓPRIO óculos e fala no alto-falante
do óculos o que você está fazendo. HUD preso à cabeça: status no topo, o que o ER-1 vê à esquerda, legenda embaixo.

    python3 narrador_ar.py           # no óculos: https://<ip deste notebook>:8014/ar -> permitir câmera -> "Enter VR/AR"
    python3 narrador_ar.py --modo cafe  # ele TE GUIA para fazer café, passo a passo, conferindo pela câmera
    Começa PAUSADO: segure a pinça da mão ESQUERDA 1 s (ou aperte X/A no controle) para ligar/pausar.
    No modo café, pinça da mão DIREITA 1 s (ou B/Y) = "já fiz", pula para o próximo passo.
    Para subir tudo (confere ER-1 e voz na PGX): bash sobe_narrador.sh [cafe|parar]

Como funciona: o script injetado no index.html do Vuer (client_build) abre a câmera do óculos e manda um quadro a cada
poucos segundos para /narrador_ar/quadro (mesma origem); aqui o quadro vai por ssh para a PGX, o ER-1 (er1_pergunta.py,
porta 8098, &img=) descreve e o Kokoro (túnel ssh, porta 8099) gera a voz, que a página toca. As poses das MÃOS e da
CABEÇA (hand tracking do Vuer) vão junto de cada quadro em ~/narrador_ar/<data>/frases.jsonl — material para depois
ensinar o ER-1 / o WLA com as suas demonstrações.
"""
import argparse
import asyncio
import difflib
import json
import subprocess
import textwrap
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from aiohttp import web
from PIL import Image, ImageDraw, ImageFont
from vuer import Vuer
from vuer.schemas import Hands, ImageBackground, MotionControllers

RAIZ = Path(__file__).resolve().parent.parent          # lerobot-ext (cert.pem / key.pem do teleop)
PERGUNTA = ("Esta imagem é a visão em primeira pessoa de uma pessoa usando as próprias mãos. Diga, em UMA frase curta "
            "em português começando com \"Você está\", o que a pessoa está fazendo agora e com qual objeto. Se as "
            "mãos não aparecem, diga o que está na frente dela.")
# 13/11: MODO CAFÉ — o ER-1 guia a pessoa passo a passo e confere pela câmera (2 "sim" seguidos = passo feito).
# (instrução falada, pergunta sim/não em inglês para o ER-1 conferir ou None = só a pessoa confirma, espera em s)
CAFE = [
    ("Ligue a chaleira elétrica apertando o botão dela.", "Is the light of the electric kettle on?", 0),
    ("Abra o pote de café: tire a tampa e deixe em cima da mesa.", "Is the lid of the brown coffee jar off the jar?", 0),
    ("Coloque duas colheres de pó de café dentro do coador. Quando terminar, faça a pinça com a mão direita.", None, 0),
    ("Feche o pote de café com a tampa.", "Is the brown coffee jar closed with its lid?", 0),
    ("Pegue a caneca branca e coloque embaixo do coador.", "Is the white mug under the coffee dripper?", 0),
    ("Agora espere a água ferver. A luz da chaleira apaga quando ferver.", "Is the light of the electric kettle off?", 0),
    ("Pegue a chaleira pela alça e derrame a água devagar no coador.", "Is there water in the coffee dripper?", 0),
    ("Coloque a chaleira de volta na base.", "Is the electric kettle on its base?", 0),
    ("Espere o café terminar de pingar na caneca.", None, 40),
    ("Pegue a caneca com o café e coloque em cima do X.", "Is the white mug on the X mark?", 0),
]
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FN = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
VERDE, AMARELO, VERMELHO, CINZA = (60, 207, 122), (242, 193, 78), (239, 83, 80), (130, 136, 150)


def fonte(t, negrito=False):
    return ImageFont.truetype(FN if negrito else F, t)


def desenha_topo(st):
    im = Image.new("RGB", (1100, 74), (18, 20, 26))
    d = ImageDraw.Draw(im)
    agora = time.time()
    cam = VERDE if agora - st["t_quadro"] < 3 * st["intervalo"] + 3 else VERMELHO
    if st["erro"]:
        er1, txt_er1 = VERMELHO, "ER-1 fora"
    else:
        er1 = AMARELO if st["ms"] > 2500 else VERDE if st["ms"] else CINZA
        txt_er1 = f"ER-1 {st['ms'] / 1000:.1f} s" if st["ms"] else "ER-1 …"
    maos = VERDE if agora - st["t_maos"] < 1.0 else CINZA
    if not st["ativo"]:
        itens = [(AMARELO, "PAUSADO: pinça esq. 1 s ou X")]
    elif st["modo"] == "cafe":
        itens = [(VERDE, f"CAFÉ passo {min(st['passo'] + 1, len(CAFE))}/{len(CAFE)}"), (None, "pinça dir. = feito")]
    else:
        itens = [(VERDE, "NARRANDO")]
    itens += [(cam, "câmera"), (er1, txt_er1), (VERDE if st["voz"] else CINZA, "voz"), (maos, "mãos"),
             (None, f"{st['frases']} frases")]
    x = 14
    for cor, txt in itens:
        w = d.textlength(txt, font=fonte(30)) + (64 if cor else 28)
        d.rounded_rectangle((x, 10, x + w, 64), 12, fill=(32, 36, 46), outline=(70, 78, 94), width=2)
        if cor:
            d.ellipse((x + 16, 28, x + 34, 46), fill=cor)
        d.text((x + (46 if cor else 14), 19), txt, font=fonte(30), fill=(238, 240, 244))
        x += w + 12
    return np.asarray(im.crop((0, 0, int(x) + 2, 74)))


def desenha_legenda(texto, hora):
    im = Image.new("RGB", (1200, 150), (18, 20, 26))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((2, 2, 1197, 147), 16, outline=(90, 100, 120), width=3)
    linhas = textwrap.wrap(texto or "…", 52)[:2]
    for i, l in enumerate(linhas):
        d.text((30, 22 + i * 56 + (28 if len(linhas) == 1 else 0)), l, font=fonte(44), fill=(238, 240, 244))
    d.text((1060, 108), hora, font=fonte(24), fill=(150, 160, 175))
    return np.asarray(im)


def pagina_propria(v):
    """13/11: o assistente/narrador usa uma CÓPIA da página do Vuer com o script dele (assistente_ar_pagina.js);
    a página original (a do teleop) fica intacta."""
    import shutil
    import vuer
    orig = Path(vuer.__file__).parent / "client_build"
    dest = Path.home() / ".cache" / "assistente_ar_client"
    if not (dest / "assets").exists():
        shutil.copytree(orig, dest, dirs_exist_ok=True)
    html = (orig / "index.html").read_text()
    if "narrador" in html:                                   # segurança: nunca herdar um script antigo
        raise SystemExit(f"a página original do Vuer tem script do narrador: {orig / 'index.html'}")
    js = (Path(__file__).resolve().parent / "assistente_ar_pagina.js").read_text()
    (dest / "index.html").write_text(html.replace("      </body>", f"        <script>{js}</script>\n      </body>"))
    v.client_root = dest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pgx", default="192.168.123.165")
    ap.add_argument("--porta", type=int, default=8014)
    ap.add_argument("--intervalo", type=float, default=3.0)
    ap.add_argument("--kokoro", default="http://127.0.0.1:8099")
    ap.add_argument("--voz", default="pm_alex")
    ap.add_argument("--vel", type=float, default=1.15)
    ap.add_argument("--repete", type=float, default=0.8)
    ap.add_argument("--modo", choices=["narrar", "cafe"], default="narrar",
                    help="narrar = descreve o que você faz; cafe = te guia passo a passo para fazer café")
    ap.add_argument("--sem-previa", action="store_true", help="não mostra o painel 'o que o ER-1 vê'")
    a = ap.parse_args()

    pasta = Path.home() / "narrador_ar" / time.strftime("%Y%m%d")
    pasta.mkdir(parents=True, exist_ok=True)
    ctl = ["-o", "ControlMaster=auto", "-o", f"ControlPath={Path.home()}/.ssh/narrador_%r@%h", "-o", "ControlPersist=30m"]
    try:
        urllib.request.urlopen(f"{a.kokoro}/vozes", timeout=3).read()
    except Exception:
        print("🔌 túnel ssh para o Kokoro da PGX", flush=True)
        subprocess.run(["ssh", *ctl, "-fN", "-o", "ExitOnForwardFailure=yes", "-L",
                        f"{a.kokoro.rsplit(':', 1)[1]}:127.0.0.1:8099", a.pgx], check=False)

    st = {"t_quadro": 0.0, "t_maos": 0.0, "ms": 0, "erro": "", "voz": False, "frases": 0, "texto": "",
          "hora": "", "t_texto": 0.0, "ant": "", "n": 0, "intervalo": a.intervalo, "falas": {},
          "maos": None, "cabeca": None, "previa": None,
          "ativo": False, "pinca_t0": None, "botao_ant": False, "aviso_wav": None,
          "modo": a.modo, "passo": 0, "seguidos": 0, "t_passo": 0.0, "t_instr": 0.0, "instrucao": "",
          "pinca_d_t0": None, "botao_b_ant": False}
    trava = threading.Lock()

    def pergunta(jpg: bytes) -> dict:
        with trava:
            st["n"] += 1
            n = st["n"]
            (pasta / f"{n:05d}.jpg").write_bytes(jpg)
            maos, cabeca = st["maos"], st["cabeca"]
            remoto = "/tmp/narrador_ar_quadro.jpg"
            p = subprocess.run(["ssh", *ctl, a.pgx, f"cat > {remoto}"], input=jpg, capture_output=True, timeout=10)
            if p.returncode:
                return {"erro": "ssh PGX: " + p.stderr.decode()[-80:]}
            r = json.loads(urllib.request.urlopen(f"http://{a.pgx}:8098/pergunta?" + urllib.parse.urlencode(
                {"livre": 1, "max": 45, "lora": 0, "img": remoto, "q": PERGUNTA}), timeout=30).read())
            if r.get("erro"):
                return {"erro": r["erro"]}
            texto = (r.get("cru") or r.get("resposta") or "").strip()
            nova = bool(texto) and difflib.SequenceMatcher(None, texto.lower(), st["ant"].lower()).ratio() < a.repete
            out = {"texto": texto, "ms": r.get("ms", 0), "nova": nova, "hora": time.strftime("%H:%M:%S"), "n": n}
            if nova:
                st["ant"] = texto
                try:
                    wav = urllib.request.urlopen(f"{a.kokoro}/fala?" + urllib.parse.urlencode(
                        {"texto": texto, "voz": a.voz, "vel": a.vel}), timeout=10).read()
                    st["falas"] = dict(list(st["falas"].items())[-5:])
                    st["falas"][f"{n}.wav"] = wav
                    out["wav"] = f"/narrador_ar/fala/{n}.wav"
                    st["voz"] = True
                except Exception as e:
                    st["voz"] = False
                    print(f"   sem voz: {e}", flush=True)
            with open(pasta / "frases.jsonl", "a") as f:
                f.write(json.dumps({**out, "t": time.time(), "quadro": f"{n:05d}.jpg", "maos": maos, "cabeca": cabeca},
                                   ensure_ascii=False) + "\n")
            return out

    def anuncia(txt, instrucao=False):
        """Fala no óculos na próxima resposta de /quadro (e mostra na legenda)."""
        print(f"🔊 {txt}", flush=True)
        st["t_instr"] = time.time()
        if instrucao:
            st["instrucao"] = txt
        try:
            st["aviso_wav"] = urllib.request.urlopen(f"{a.kokoro}/fala?" + urllib.parse.urlencode(
                {"texto": txt, "voz": a.voz, "vel": a.vel}), timeout=10).read()
            st["voz"] = True
        except Exception:
            st["aviso_wav"], st["voz"] = None, False

    def alterna():
        st["ativo"] = not st["ativo"]
        st["ant"] = ""
        if st["modo"] != "cafe":
            anuncia("Narrador ligado." if st["ativo"] else "Narrador pausado.")
        elif st["ativo"]:
            if st["passo"] >= len(CAFE):
                st["passo"] = 0
            st.update(seguidos=0, t_passo=time.time())
            ini = "Vamos fazer café. " if st["passo"] == 0 else "Continuando. "
            anuncia(f"{ini}Passo {st['passo'] + 1} de {len(CAFE)}: {CAFE[st['passo']][0]}", instrucao=True)
        else:
            anuncia("Café pausado.")

    def avanca(manual=False):
        st["passo"] += 1
        st.update(seguidos=0, t_passo=time.time())
        if st["passo"] >= len(CAFE):
            st["ativo"] = False
            anuncia("Pronto! Seu café está feito. Bom café!", instrucao=True)
        else:
            anuncia(f"{'Certo' if manual else 'Muito bem'}. Passo {st['passo'] + 1} de {len(CAFE)}: "
                    f"{CAFE[st['passo']][0]}", instrucao=True)

    def manual():
        with trava:
            if st["ativo"] and st["modo"] == "cafe":
                avanca(manual=True)

    def passo_cafe(jpg: bytes) -> dict:
        with trava:
            st["n"] += 1
            n = st["n"]
            (pasta / f"{n:05d}.jpg").write_bytes(jpg)
            k = st["passo"]
            instr, q, espera = CAFE[k]
            out, agora = {"n": n, "passo": k + 1, "ms": st["ms"]}, time.time()
            if espera:
                if agora - st["t_passo"] > espera:
                    avanca()
            elif q:
                remoto = "/tmp/narrador_ar_quadro.jpg"
                p = subprocess.run(["ssh", *ctl, a.pgx, f"cat > {remoto}"], input=jpg, capture_output=True, timeout=10)
                if p.returncode:
                    return {"erro": "ssh PGX: " + p.stderr.decode()[-80:]}
                r = json.loads(urllib.request.urlopen(f"http://{a.pgx}:8098/pergunta?" + urllib.parse.urlencode(
                    {"img": remoto, "q": q}), timeout=30).read())
                if r.get("erro"):
                    return {"erro": r["erro"]}
                out.update(ms=r.get("ms", 0), pergunta=q, sim=r.get("sim"))
                st["seguidos"] = st["seguidos"] + 1 if r.get("sim") else 0
                print(f"   passo {k + 1}: {q} -> {r.get('resposta')} ({st['seguidos']}/2)", flush=True)
                if st["seguidos"] >= 2:
                    avanca()
            if st["passo"] == k and agora - st["t_instr"] > 25:      # parado no mesmo passo: repete a instrução
                anuncia(f"Ainda no passo {k + 1}: {instr}", instrucao=True)
            with open(pasta / "frases.jsonl", "a") as f:
                f.write(json.dumps({**out, "modo": "cafe", "t": agora, "quadro": f"{n:05d}.jpg", "maos": st["maos"],
                                    "cabeca": st["cabeca"]}, ensure_ascii=False) + "\n")
            return out

    async def r_ar(req):
        h = req.host
        raise web.HTTPFound(f"https://{h}/?ws=wss://{h}")

    async def r_aviso(_):
        wav = st.get("aviso_servido")
        return web.Response(body=wav, content_type="audio/wav") if wav else web.Response(status=404)

    async def r_ativo(_):
        return web.json_response({"intervalo": a.intervalo})

    async def r_erro(req):
        print(f"⚠️ câmera do óculos: {await req.text()}", flush=True)
        return web.json_response({})

    async def r_fala(req):
        wav = st["falas"].get(req.match_info["nome"])
        return web.Response(body=wav, content_type="audio/wav") if wav else web.Response(status=404)

    async def r_quadro(req):
        jpg = await req.read()
        st["t_quadro"] = time.time()
        if st["aviso_wav"]:                      # confirmação falada do liga/desliga
            st["aviso_servido"], st["aviso_wav"] = st["aviso_wav"], None
            return web.json_response({"pausado": not st["ativo"], "wav": f"/narrador_ar/aviso.wav?{time.time():.0f}"})
        if not st["ativo"]:
            return web.json_response({"pausado": True})
        if not a.sem_previa:
            try:
                import cv2
                st["previa"] = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            except Exception:
                pass
        try:
            r = await asyncio.get_running_loop().run_in_executor(
                None, passo_cafe if st["modo"] == "cafe" else pergunta, jpg)
        except Exception as e:
            r = {"erro": str(e)[:120]}
        st["erro"] = r.get("erro", "")
        if st["modo"] == "cafe":
            if not st["erro"]:
                st["ms"] = r.get("ms") or st["ms"]
            else:
                print(f"⚠️ {st['erro']}", flush=True)
            if st["aviso_wav"]:
                st["aviso_servido"], st["aviso_wav"] = st["aviso_wav"], None
                r["wav"] = f"/narrador_ar/aviso.wav?{time.time():.0f}"
            return web.json_response(r)
        if st["erro"]:
            print(f"⚠️ {st['erro']}", flush=True)
        else:
            st["ms"] = r["ms"]
            if r["nova"]:
                st.update(texto=r["texto"], hora=r["hora"], t_texto=time.time(), frases=st["frases"] + 1)
                print(f"{r['hora']} ({r['ms']} ms) {r['texto']}", flush=True)
        return web.json_response(r)

    v = Vuer(host="0.0.0.0", port=a.porta, cert=str(RAIZ / "cert.pem"), key=str(RAIZ / "key.pem"),
             queries=dict(grid=False), queue_len=3)
    pagina_propria(v)
    v._add_route("/narrador_ar/ativo", r_ativo)
    v._add_route("/ar", r_ar)
    v._add_route("/narrador_ar/aviso.wav", r_aviso)
    v._add_route("/narrador_ar/erro", r_erro, method="POST")
    v._add_route("/narrador_ar/quadro", r_quadro, method="POST")
    v._add_route("/narrador_ar/fala/{nome}", r_fala)

    def lista(x):
        return np.asarray(x, dtype=float).round(4).tolist() if x is not None else None

    @v.add_handler("HAND_MOVE")
    async def on_hand(event, session):
        val = event.value or {}
        st["maos"] = {k: lista(val.get(k)) for k in ("left", "right") if val.get(k) is not None}
        st["t_maos"] = time.time()
        pinca = bool((val.get("leftState") or {}).get("pinch"))
        if pinca and st["pinca_t0"] is None:
            st["pinca_t0"] = time.time()
        elif pinca and st["pinca_t0"] and time.time() - st["pinca_t0"] > 1.0:
            st["pinca_t0"] = 0.0                     # 0 = já alternou; só arma de novo quando soltar
            await asyncio.get_running_loop().run_in_executor(None, alterna)
        elif not pinca:
            st["pinca_t0"] = None
        pd = bool((val.get("rightState") or {}).get("pinch"))           # pinça DIREITA 1 s = "feito" (modo café)
        if pd and st["pinca_d_t0"] is None:
            st["pinca_d_t0"] = time.time()
        elif pd and st["pinca_d_t0"] and time.time() - st["pinca_d_t0"] > 1.0:
            st["pinca_d_t0"] = 0.0
            await asyncio.get_running_loop().run_in_executor(None, manual)
        elif not pd:
            st["pinca_d_t0"] = None

    @v.add_handler("CONTROLLER_MOVE")
    async def on_ctrl(event, session):
        val = event.value or {}
        b = any(bool((val.get(k) or {}).get(x)) for k in ("leftState", "rightState") for x in ("aButton",))
        if b and not st["botao_ant"]:
            await asyncio.get_running_loop().run_in_executor(None, alterna)
        st["botao_ant"] = b
        bb = any(bool((val.get(k) or {}).get("bButton")) for k in ("leftState", "rightState"))   # B/Y = "feito"
        if bb and not st["botao_b_ant"]:
            await asyncio.get_running_loop().run_in_executor(None, manual)
        st["botao_b_ant"] = bb

    @v.add_handler("CAMERA_MOVE")
    async def on_cam(event, session):
        try:
            st["cabeca"] = lista(event.value["camera"]["matrix"])
        except Exception:
            pass

    @v.spawn(start=False)
    async def sessao(session):
        session.upsert([Hands(stream=True, key="hands", hideLeft=True, hideRight=True),
                        MotionControllers(stream=True, key="motionControllers", left=True, right=True)], to="bgChildren")
        # 13/11: só manda o que MUDOU (antes eram 3 imagens a 10 Hz -> fila no websocket e atraso no óculos)
        enviado = {}
        while True:
            agora = time.time()
            idade = agora - st["t_texto"]
            cam_ok = agora - st["t_quadro"] < 3 * st["intervalo"] + 3
            sig_topo = (st["ativo"], cam_ok, bool(st["erro"]), round(st["ms"] / 500), st["voz"],
                        agora - st["t_maos"] < 1.0, st["frases"])
            cafe = st["modo"] == "cafe" and st["instrucao"] and (st["ativo"] or agora - st["t_instr"] < 15)
            leg_txt = st["instrucao"] if cafe else st["texto"]
            if cafe:
                idade = 0.0
            sig_leg = (leg_txt, idade < 8) if leg_txt and idade < 12 else None
            sig_prev = st["t_quadro"] if st["previa"] is not None and agora - st["t_quadro"] < 10 else None
            fila, tirar = [], []
            if enviado.get("topo") != sig_topo:
                topo = desenha_topo(st)
                fila.append(ImageBackground(topo, aspect=topo.shape[1] / topo.shape[0], height=0.055, distanceToCamera=0,
                                            position=[0, 0.30, -1.0], format="jpeg", quality=80, key="hud-topo",
                                            interpolate=True, opacity=0.85))
                enviado["topo"] = sig_topo
            if enviado.get("leg") != sig_leg:
                if sig_leg is None:
                    tirar.append("hud-legenda")
                else:
                    fila.append(ImageBackground(desenha_legenda(leg_txt, "" if cafe else st["hora"]), aspect=1200 / 150, height=0.10,
                                                distanceToCamera=0, position=[0, -0.27, -1.0], format="jpeg", quality=80,
                                                key="hud-legenda", interpolate=True, opacity=0.88 if idade < 8 else 0.35))
                enviado["leg"] = sig_leg
            if enviado.get("prev") != sig_prev:
                if sig_prev is None:
                    tirar.append("hud-previa")
                else:
                    pv = st["previa"]
                    pv = pv[::2, ::2] if pv.shape[1] > 400 else pv          # 320 px: é só uma miniatura
                    fila.append(ImageBackground(pv, aspect=pv.shape[1] / pv.shape[0], height=0.16, distanceToCamera=0,
                                                position=[-0.45, 0.10, -1.0], format="jpeg", quality=70,
                                                key="hud-previa", interpolate=True, opacity=0.8))
                enviado["prev"] = sig_prev
            if fila:
                session.upsert(fila, to="bgChildren")
            if tirar:
                session.remove @ tirar
            await asyncio.sleep(0.2)

    ips = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
    print("🥽 narrador AR (sem robô). No navegador do óculos:", flush=True)
    for ip in ips:
        if ip.startswith(("192.168.", "10.")):
            print(f"      https://{ip}:{a.porta}/ar", flush=True)
    print("   (o /ar já põe o ?ws=wss://... que o Vuer precisa para o HUD e as mãos funcionarem)", flush=True)
    print(f"   quadros, frases e poses das mãos em {pasta}", flush=True)
    v.run()


if __name__ == "__main__":
    main()
