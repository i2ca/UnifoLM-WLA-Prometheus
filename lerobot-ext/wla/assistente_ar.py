#!/usr/bin/env python
"""ASSISTENTE AR (13/11/2026) — SEM ROBÔ. Você conversa com o ER-1 pelo óculos (realidade aumentada do Vuer):
"Prometheus, me ajuda a fazer um café". Ele OLHA a mesa pela câmera do óculos, decide o que você deve fazer, fala de
um jeito natural, acompanha o que você já fez (histórico) e confere cada etapa pela câmera.

    bash sobe_narrador.sh            (sobe tudo: ER-1, voz e ouvido na PGX + este servidor)
    no óculos: https://<ip do notebook>:8014/ar  -> permitir câmera e microfone -> Enter VR/AR

Fala (microfone do óculos -> Whisper na PGX, ouvido_http.py :8097):
    "me ajuda a fazer um café"  começa a guiar      "já fiz" / "pronto"   próxima etapa
    "pausa" / "espera"          para de conferir    "continua"            volta a conferir
    "cancela o café"            encerra             qualquer outra coisa  ele responde olhando a cena
Botão flutuante (embaixo à esquerda): encoste a ponta do indicador DIREITO (ou do controle direito) para pausar /
continuar. O X do controle esquerdo faz o mesmo.
Cada quadro, fala, resposta e as poses das mãos/cabeça vão para ~/assistente_ar/<data>/conversa.jsonl.
"""
import argparse
import asyncio
import json
import re
import struct
import subprocess
import threading
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from aiohttp import web
from vuer import Vuer
from vuer.schemas import Hands, ImageBackground, MotionControllers

from narrador_ar import AMARELO, CINZA, VERDE, VERMELHO, desenha_legenda, fonte  # noqa: F401  (HUD)

RAIZ = Path(__file__).resolve().parent.parent
PERSONA = ("Você é o Prometheus, um assistente simpático do laboratório LCAD da UFES. Você está vendo, pelos óculos "
           "da pessoa, a visão em primeira pessoa dela.")
# a receita: (o que fazer, pergunta sim/não para conferir pela câmera, ou None = a pessoa diz que fez; espera em s)
CAFE = [
    ("ligar a chaleira elétrica no botão", "Is the light of the electric kettle on?", 0),
    ("abrir o pote de café e deixar a tampa na mesa", "Is the lid of the brown coffee jar off the jar?", 0),
    ("colocar duas colheres de pó de café no coador", None, 0),
    ("fechar o pote de café", "Is the brown coffee jar closed with its lid?", 0),
    ("colocar a caneca branca embaixo do coador", "Is the white mug under the coffee dripper?", 0),
    ("esperar a água ferver (a luz da chaleira apaga)", "Is the light of the electric kettle off?", 0),
    ("derramar a água quente devagar no coador", "Is there water in the coffee dripper?", 0),
    ("colocar a chaleira de volta na base", "Is the electric kettle on its base?", 0),
    ("esperar o café terminar de pingar", None, 40),
    ("levar a caneca com o café para cima do X", "Is the white mug on the X mark?", 0),
]


BOTAO = np.array([-0.20, -0.13, -0.42])   # botão de pausa flutuando (referencial da cabeça, m): embaixo à esquerda


def desenha_botao(pausado, perto):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (260, 260), (18, 20, 26))
    d = ImageDraw.Draw(im)
    cor = (60, 160, 100) if pausado else (200, 70, 70)
    d.ellipse((10, 10, 250, 250), fill=cor if perto else (32, 36, 46), outline=cor, width=10)
    if pausado:                                    # ▶ continuar
        d.polygon([(100, 70), (100, 170), (180, 120)], fill=(238, 240, 244))
        txt = "continuar"
    else:                                          # ❚❚ pausar
        d.rectangle((90, 70, 115, 170), fill=(238, 240, 244))
        d.rectangle((145, 70, 170, 170), fill=(238, 240, 244))
        txt = "pausar"
    w = d.textlength(txt, font=fonte(30))
    d.text(((260 - w) / 2, 185), txt, font=fonte(30), fill=(238, 240, 244))
    return np.asarray(im)


def desenha_botao_grava(gravando, perto):
    """13/11 modo só-gravador: ● gravar / ■ parar."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (260, 260), (18, 20, 26))
    d = ImageDraw.Draw(im)
    cor = (220, 60, 60)
    d.ellipse((10, 10, 250, 250), fill=cor if perto else (32, 36, 46), outline=cor, width=10)
    if gravando:
        d.rectangle((88, 68, 172, 152), fill=(238, 240, 244))
        txt = "parar"
    else:
        d.ellipse((80, 60, 180, 160), fill=cor if not perto else (238, 240, 244))
        txt = "gravar"
    w = d.textlength(txt, font=fonte(30))
    d.text(((260 - w) / 2, 185), txt, font=fonte(30), fill=(238, 240, 244))
    return np.asarray(im)


def bipe(freqs, dur=0.12):
    """WAV curto (16 kHz) com uma sequência de tons: o aviso do modo só-gravador (sem voz)."""
    import io
    import wave
    sr = 16000
    x = np.concatenate([0.35 * np.sin(2 * np.pi * f * np.arange(int(sr * dur)) / sr) * np.hanning(int(sr * dur))
                        for f in freqs])
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())
    return b.getvalue()


def sem_acento(t):
    return "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")


GRAVA = re.compile(r"\b(come[cç]a|comecar|inicia|iniciar|liga|ligar|pode)\w*\s+(a\s+)?grava|\bvou gravar\b|"
                   r"\bgrava(r)?\s+(agora|isso|o cafe)\b|\bcome[cç]ar a gravar\b", re.I)
PARA_GRAV = re.compile(r"\b(terminei|acabei|parar? (a )?grava\w*|fim da grava\w*|pode parar|para de gravar)\b", re.I)


def intencao(t):
    s = sem_acento(t)
    if re.search(r"\bcafe\b", s) and re.search(r"cancel|desist|nao quero|para o cafe|parar o cafe", s):
        return "cancela"
    if re.search(r"\bcafe\b", s) and re.search(r"ajud|faz|vamos|quero|ensina|preparar|como", s):
        return "cafe"
    if re.search(r"\b(ja fiz|fiz|pronto|feito|terminei|acabei|proximo|proxima|consegui)\b", s):
        return "feito"
    if re.search(r"\b(pausa|pause|pausar|espera|perai|para um pouco)\b", s):
        return "pausa"
    if re.search(r"\b(continua|continuar|volta|voltei|bora)\b", s):
        return "continua"
    return "conversa"


def desenha_topo(st):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (1500, 74), (18, 20, 26))
    d = ImageDraw.Draw(im)
    agora = time.time()
    if st["tarefa"] == "cafe":
        estado = (VERDE, f"café: etapa {st['passo'] + 1}/{len(CAFE)}")
    elif st.get("so_grava"):
        estado = (CINZA, "toque no botão vermelho para gravar")
    else:
        estado = (CINZA, 'diga: "me ajuda a fazer um café"')
    g = st.get("grav")
    if g and st.get("so_grava"):
        estado = (VERMELHO, "GRAVANDO")                 # só-gravador: sem cronômetro
    elif g:
        s_ = int(time.time() - g["t0"])
        estado = (VERMELHO, f"GRAVANDO {s_ // 60:02d}:{s_ % 60:02d} · diga terminei")
    elif st["pausado"]:
        estado = (AMARELO, "PAUSADO (botão ou \"continua\")")
    ouv = {"ouvindo": VERDE, "entendendo": AMARELO, "falando": AMARELO}.get(st["ouvido"], CINZA)
    itens = [estado,
             (VERDE if agora - st["t_quadro"] < 12 else VERMELHO, "câmera"),
             (VERMELHO if st["erro"] else (AMARELO if st["ms"] > 3000 else VERDE if st["ms"] else CINZA),
              "ER-1 fora" if st["erro"] else (f"ER-1 {st['ms'] / 1000:.1f} s" if st["ms"] else "ER-1")),
             (ouv, {"falando": "falando", "entendendo": "entendendo"}.get(st["ouvido"], "microfone")),
             (VERDE if agora - st["t_maos"] < 1.0 else CINZA, "mãos")]
    x = 14
    for cor, txt in itens:
        w = d.textlength(txt, font=fonte(30)) + 64
        d.rounded_rectangle((x, 10, x + w, 64), 12, fill=(32, 36, 46), outline=(70, 78, 94), width=2)
        d.ellipse((x + 16, 28, x + 34, 46), fill=cor)
        d.text((x + 46, 19), txt, font=fonte(30), fill=(238, 240, 244))
        x += w + 12
    return np.asarray(im.crop((0, 0, int(x) + 2, 74)))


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
    ap.add_argument("--intervalo", type=float, default=3.0, help="s entre quadros da câmera")
    ap.add_argument("--kokoro", default="http://127.0.0.1:8099")
    ap.add_argument("--voz", default="pm_alex")
    ap.add_argument("--vel", type=float, default=1.1)
    ap.add_argument("--cutuca", type=float, default=35.0, help="s parado na mesma etapa até ele comentar de novo")
    ap.add_argument("--modo", choices=["assistente", "gravar"], default="assistente",
                    help="gravar = SÓ gravador: botão flutuante grava/para, sem fala, sem ER-1 (não precisa da PGX)")
    a = ap.parse_args()
    SO_GRAVA = a.modo == "gravar"

    pasta = Path.home() / "assistente_ar" / time.strftime("%Y%m%d")
    pasta.mkdir(parents=True, exist_ok=True)
    ctl = ["-o", "ControlMaster=auto", "-o", f"ControlPath={Path.home()}/.ssh/narrador_%r@%h", "-o", "ControlPersist=30m"]
    try:
        if not SO_GRAVA:                               # o só-gravador não usa voz nem a PGX
            urllib.request.urlopen(f"{a.kokoro}/vozes", timeout=3).read()
    except Exception:
        subprocess.run(["ssh", *ctl, "-fN", "-o", "ConnectTimeout=5", "-o", "ExitOnForwardFailure=yes", "-L",
                        f"{a.kokoro.rsplit(':', 1)[1]}:127.0.0.1:8099", a.pgx], check=False)

    st = {"t_quadro": 0.0, "t_maos": 0.0, "ms": 0, "erro": "", "ouvido": "microfone", "jpg": None, "previa": None,
          "maos": None, "cabeca": None, "tarefa": None, "passo": 0, "pausado": False, "seguidos": 0,
          "t_passo": 0.0, "t_falou": 0.0, "feitos": [], "historico": [], "legenda": "", "t_legenda": 0.0,
          "fila_wav": [], "falas": {}, "n": 0, "dedo_perto": False, "botao_armado": True,
          "x_ant": False, "t_x": 0.0, "so_grava": SO_GRAVA, "grav": None, "grav_ult": {}, "cont": {"quadro": 0, "ouvi": 0, "mao": 0, "controle": 0, "cabeca": 0}}
    trava = threading.Lock()          # um uso do ER-1 por vez

    def log(**kw):
        with open(pasta / "conversa.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "hora": time.strftime("%H:%M:%S"), **kw, "maos": st["maos"],
                                "cabeca": st["cabeca"]}, ensure_ascii=False) + "\n")

    def envia_quadro():
        jpg = st["jpg"]
        if jpg is None:
            return None
        remoto = "/tmp/assistente_ar_quadro.jpg"
        p = subprocess.run(["ssh", *ctl, a.pgx, f"cat > {remoto}"], input=jpg, capture_output=True, timeout=10)
        if p.returncode:
            raise RuntimeError("ssh PGX: " + p.stderr.decode()[-80:])
        return remoto

    def er1(q, livre=True, max_tokens=90, com_imagem=True):
        img = envia_quadro() if com_imagem else None
        par = {"q": q, "lora": 0 if livre else ""}
        if livre:
            par.update(livre=1, max=max_tokens)
        if img:
            par["img"] = img
        else:
            par["cam"] = ""
        r = json.loads(urllib.request.urlopen(f"http://{a.pgx}:8098/pergunta?" + urllib.parse.urlencode(
            {k: v for k, v in par.items() if v != ""}), timeout=40).read())
        if r.get("erro"):
            raise RuntimeError(r["erro"])
        st["ms"], st["erro"] = r.get("ms", 0), ""
        return r

    def fala(texto):
        texto = re.sub(r"\s+", " ", texto).strip().strip('"')
        if not texto:
            return
        if SO_GRAVA:                                   # só-gravador: nada de voz; bipe de início/fim
            st["n"] += 1
            nome = f"{st['n']}.wav"
            st["falas"][nome] = bipe([660, 880] if st["grav"] else [880, 660, 440])
            st["fila_wav"].append(f"/narrador_ar/fala/{nome}")
            print(f"🔔 {texto}", flush=True)
            return
        st["historico"].append(("Prometheus", texto))
        st.update(legenda=texto, t_legenda=time.time(), t_falou=time.time())
        print(f"🤖 {texto}", flush=True)
        log(quem="prometheus", texto=texto, tarefa=st["tarefa"], passo=st["passo"])
        try:
            wav = urllib.request.urlopen(f"{a.kokoro}/fala?" + urllib.parse.urlencode(
                {"texto": texto, "voz": a.voz, "vel": a.vel}), timeout=15).read()
            st["n"] += 1
            nome = f"{st['n']}.wav"
            st["falas"] = dict(list(st["falas"].items())[-8:])
            st["falas"][nome] = wav
            st["fila_wav"].append(f"/narrador_ar/fala/{nome}")
        except Exception as e:  # noqa: BLE001
            print(f"   sem voz: {e}", flush=True)

    def contexto():
        h = "\n".join(f"{q}: {t}" for q, t in st["historico"][-6:] if q != "(sistema)")
        c = PERSONA + "\n"
        if st["tarefa"] == "cafe":
            feitos = "; ".join(CAFE[i][0] for i in st["feitos"]) or "nenhuma ainda"
            c += (f"Você está ajudando a pessoa a fazer café. Já feito: {feitos}. Agora ela precisa: "
                  f"{CAFE[st['passo']][0]}.\n")
        if h:
            c += f"Conversa até agora:\n{h}\n"
        return c

    REGRA = ("Responda em português do Brasil, falando direto com a pessoa (você), de forma natural e curta: no máximo "
             "duas frases, sem listas e sem repetir a pergunta.")

    def instrui(abertura=""):
        """O ER-1 olha a mesa e diz, com as palavras dele, o que fazer agora."""
        q = (contexto() + abertura + f"Olhe a imagem: diga para a pessoa \"{CAFE[st['passo']][0]}\", dizendo onde "
             "está o objeto se você o vê. Fale SÓ desta etapa, não das próximas. " + REGRA)
        fala(er1(q)["cru"])

    def avanca(por):
        st["feitos"].append(st["passo"])
        st["historico"].append(("(sistema)", f"etapa feita ({por}): {CAFE[st['passo']][0]}"))
        log(quem="sistema", texto=f"etapa {st['passo'] + 1} feita ({por})")
        st["passo"] += 1
        st.update(seguidos=0, t_passo=time.time())
        if st["passo"] >= len(CAFE):
            fala(er1(contexto() + "A pessoa terminou todas as etapas e o café está pronto. Comemore com ela em uma "
                     "frase curta e natural.", com_imagem=False)["cru"])
            st["tarefa"] = None
        else:
            instrui("A pessoa acabou de terminar uma etapa. Elogie rapidamente e, ")

    def pausa(liga):
        """Pausa geral (botão flutuante ou voz): não confere, não comenta e só escuta o "continua"."""
        st["pausado"] = liga
        log(quem="sistema", texto="pausado" if liga else "continuou")
        if liga:
            fala("Pausado. Toque no botão ou diga continua quando quiser.")
        elif st["tarefa"] == "cafe":
            st["t_passo"] = time.time()
            instrui("A pessoa voltou da pausa. ")
        else:
            fala("Voltei. Pode falar comigo.")

    def botao():
        with trava:
            if SO_GRAVA:                               # só-gravador: o botão (ou X) grava / para
                (para_gravacao if st["grav"] else inicia_gravacao)("(botão)")
            else:
                pausa(not st["pausado"])

    # ── GRAVAÇÃO de demonstração (13/11): vídeo+áudio do óculos (MediaRecorder, em pedaços) + mãos/cabeça a cada
    #    evento do Vuer + a narração transcrita. Começa por voz ("começa a gravar"), para com "terminei".
    #    maos.bin: registros de 3209 bytes = <d t (s, relógio do notebook)> <B bits: 1 esq, 2 dir> 400 f32 esq + 400 f32
    #    dir (25 juntas x matriz 4x4 coluna-maior, a do Vuer, em metros, mundo do óculos); cabeca.bin: <d t> 16 f32.
    def inicia_gravacao(texto=""):
        nome = time.strftime("%Y%m%d_%H%M%S")
        d = Path.home() / "assistente_ar" / "gravacoes" / nome
        d.mkdir(parents=True, exist_ok=True)
        g = {"nome": nome, "pasta": d, "t0": time.time(), "maos": open(d / "maos.bin", "ab"),
             "cabeca": open(d / "cabeca.bin", "ab"), "n_maos": 0, "n_cab": 0, "pedacos": 0, "t_video0": None,
             "pedido": texto}
        st["grav"] = g
        st["grav_ult"][nome] = g
        log(quem="sistema", texto=f"gravação {nome} começou")
        fala("Gravando. Pode fazer e ir narrando o que faz; quando acabar, diga terminei.")

    def para_gravacao(texto=""):
        g = st["grav"]
        if not g:
            return
        st["grav"] = None
        g["t_fim"] = time.time()
        for k in ("maos", "cabeca"):
            g[k].close()
        meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in g.items() if k not in ("maos", "cabeca")}
        meta.update(formato_maos="registro 3209 B: <d t><B bits 1=esq 2=dir> 400 f32 esq + 400 f32 dir (25x4x4 col-maior)",
                    formato_cabeca="registro 72 B: <d t> 16 f32 (4x4 col-maior)", fim_pedido=texto)
        (g["pasta"] / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        dur = g["t_fim"] - g["t0"]
        print(f"⏹️ gravação {g['nome']}: {dur:.0f} s, {g['n_maos']} quadros de mãos, {g['pedacos']} pedaços de vídeo",
              flush=True)
        log(quem="sistema", texto=f"gravação {g['nome']} terminou ({dur:.0f} s)")
        fala(f"Pronto, parei de gravar. Foram {int(dur)} segundos.")

    def ouviu(texto):
        with trava:
            st["historico"].append(("Pessoa", texto))
            log(quem="pessoa", texto=texto)
            g = st["grav"]
            if g:                                       # gravando: só narração (rótulo) ou "terminei"
                with open(g["pasta"] / "fala.jsonl", "a") as fh:
                    fh.write(json.dumps({"t": time.time(), "texto": texto}, ensure_ascii=False) + "\n")
                print(f"📝 narração: {texto}", flush=True)
                if PARA_GRAV.search(sem_acento(texto)):
                    para_gravacao(texto)
                return
            if GRAVA.search(sem_acento(texto)):
                inicia_gravacao(texto)
                return
            if SO_GRAVA:                               # só-gravador: não conversa
                return
            i = intencao(texto)
            print(f"🗣️ {texto}  [{i}]", flush=True)
            if i == "cafe" and st["tarefa"] != "cafe":
                st.update(tarefa="cafe", passo=0, feitos=[], pausado=False, seguidos=0, t_passo=time.time())
                instrui(f"A pessoa pediu: \"{texto}\". Diga que vai ajudar, comente em poucas palavras o que você vê de "
                        "útil na mesa e, ")
            elif i == "cancela" and st["tarefa"]:
                st["tarefa"] = None
                fala("Tudo bem, paramos o café por aqui. Se quiser retomar, é só me pedir.")
            elif i == "feito" and st["tarefa"] == "cafe":
                avanca("a pessoa disse")
            elif st["pausado"] and i != "continua":
                print("   (pausado: ignorei)", flush=True)
            elif i == "pausa":
                pausa(True)
            elif i == "continua":
                pausa(False)
            elif len(re.findall(r"\w+", texto)) < 2:
                print("   (curto demais: ignorei)", flush=True)
            else:
                fala(er1(contexto() + f"A pessoa disse agora: \"{texto}\". Se ela pergunta o que está fazendo ou vendo, "
                         "responda começando com \"Você está\" e descreva SÓ o que aparece de verdade na imagem; se as mãos dela não "
                         "aparecem, diga que não vê as mãos e o que está na frente dela. Se não for sobre o café, responda "
                         "normalmente, sem falar das etapas. " + REGRA)["cru"])

    def confere():
        """Com a tarefa ativa: confere a etapa atual pela câmera; parado demais, o ER-1 comenta o que vê."""
        if st["tarefa"] != "cafe" or st["pausado"] or st["grav"] or not trava.acquire(blocking=False):
            return
        try:
            instr, q, espera = CAFE[st["passo"]]
            agora = time.time()
            if espera:
                if agora - st["t_passo"] > espera:
                    avanca("tempo")
                return
            if q:
                r = er1(q, livre=False)
                st["seguidos"] = st["seguidos"] + 1 if r.get("sim") else 0
                print(f"   👁️ etapa {st['passo'] + 1}: {q} -> {r.get('resposta')} ({st['seguidos']}/2)", flush=True)
                log(quem="verifica", texto=q, sim=r.get("sim"), passo=st["passo"])
                if st["seguidos"] >= 2:
                    avanca("vi pela câmera")
                    return
            if agora - max(st["t_passo"], st["t_falou"]) > a.cutuca:
                instrui("A pessoa ainda não terminou esta etapa. Sem bronca, ajude: ")
        except Exception as e:  # noqa: BLE001
            st["erro"] = str(e)[:80]
            print(f"⚠️ {e}", flush=True)
        finally:
            trava.release()

    # ── rotas (a página do Vuer chama, mesma origem) ──
    async def r_ar(req):
        raise web.HTTPFound(f"https://{req.host}/?ws=wss://{req.host}")

    async def r_ativo(_):
        return web.json_response({"intervalo": a.intervalo, "ouvir": not SO_GRAVA})   # só-gravador: sem microfone

    async def r_erro(req):
        print(f"⚠️ óculos: {await req.text()}", flush=True)
        return web.json_response({})

    async def r_fala(req):
        wav = st["falas"].get(req.match_info["nome"])
        return web.Response(body=wav, content_type="audio/wav") if wav else web.Response(status=404)

    def resposta():
        g = st["grav"]
        r = {"gravar": bool(g), "sessao": g["nome"] if g else None}
        if st["fila_wav"]:
            r["wav"] = st["fila_wav"].pop(0)
        return web.json_response(r)

    async def r_quadro(req):
        st["jpg"] = await req.read()
        st["cont"]["quadro"] += 1
        st["t_quadro"] = time.time()
        try:
            st["previa"] = cv2.cvtColor(cv2.imdecode(np.frombuffer(st["jpg"], np.uint8), cv2.IMREAD_COLOR),
                                        cv2.COLOR_BGR2RGB)
        except Exception:
            pass
        if not st["fila_wav"]:
            await asyncio.get_running_loop().run_in_executor(None, confere)
        return resposta()

    async def r_ouvi(req):
        wav = await req.read()
        st["cont"]["ouvi"] += 1
        print(f"   🎙️ trecho de fala recebido ({len(wav) // 32000:.1f} s)", flush=True)
        st["ouvido"] = "entendendo"
        try:
            r = await asyncio.get_running_loop().run_in_executor(None, lambda: json.loads(urllib.request.urlopen(
                urllib.request.Request(f"http://{a.pgx}:8097/transcreve", data=wav), timeout=30).read()))
            texto = (r.get("texto") or "").strip()
            if len(re.sub(r"\W", "", texto)) >= 3 and not re.fullmatch(r"(?i)\W*(obrigad[oa]|legendas?.*)\W*", texto):
                await asyncio.get_running_loop().run_in_executor(None, ouviu, texto)
            else:
                print(f"   (ruído: {texto!r})", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"⚠️ ouvido: {e}", flush=True)
        st["ouvido"] = "ouvindo"
        return resposta()

    async def r_video(req):
        """Pedaços do vídeo (webm) do óculos, em ordem; ?fim=1 fecha. Aceita até 60 s depois do 'terminei'."""
        nome = req.query.get("sessao", "")
        g = st["grav_ult"].get(nome)
        corpo = await req.read()
        if g is None:
            return web.json_response({"ok": False})
        if req.query.get("fim"):
            print(f"🎬 vídeo {nome} fechado ({(g['pasta'] / 'video.webm').stat().st_size // 1024} KB)"
                  if (g["pasta"] / "video.webm").exists() else f"🎬 vídeo {nome}: nada recebido", flush=True)
            return web.json_response({"ok": True})
        if g["t_video0"] is None:
            g["t_video0"] = time.time() - float(req.query.get("dur", "1.0"))
            (g["pasta"] / "video_inicio.txt").write_text(f"{g['t_video0']:.3f}\n")
        with open(g["pasta"] / "video.webm", "ab") as fh:
            fh.write(corpo)
        g["pedacos"] += 1
        return web.json_response({"ok": True})

    async def r_gravacao(req):
        """Plano B sem voz: GET /narrador_ar/gravacao?acao=inicia|para (do notebook: curl -k https://localhost:8014/...)."""
        acao = req.query.get("acao", "")
        if acao == "inicia" and not st["grav"]:
            await asyncio.get_running_loop().run_in_executor(None, inicia_gravacao, "(manual)")
        elif acao == "para" and st["grav"]:
            await asyncio.get_running_loop().run_in_executor(None, para_gravacao, "(manual)")
        g = st["grav"]
        return web.json_response({"gravando": bool(g), "sessao": g["nome"] if g else None})

    async def r_estado(req):
        d = await req.json()
        if st["ouvido"] != "entendendo":
            st["ouvido"] = d.get("ouvido", st["ouvido"])
        if "mic" in d:
            print(f"   🎙️ mic: {d.get('mic')} | áudio {d.get('audio')} | nível {d.get('nivel')} (limiar {d.get('limiar')})"
                  f" | câmera {d.get('camera')} ({d.get('fps')} fps) | trilha {d.get('trilha')}", flush=True)
        return resposta()

    v = Vuer(host="0.0.0.0", port=a.porta, cert=str(RAIZ / "cert.pem"), key=str(RAIZ / "key.pem"),
             queries=dict(grid=False), queue_len=3)
    pagina_propria(v)
    v._add_route("/ar", r_ar)
    v._add_route("/narrador_ar/ativo", r_ativo)
    v._add_route("/narrador_ar/erro", r_erro, method="POST")
    v._add_route("/narrador_ar/quadro", r_quadro, method="POST")
    v._add_route("/narrador_ar/ouvi", r_ouvi, method="POST")
    v._add_route("/narrador_ar/estado", r_estado, method="POST")
    v._add_route("/narrador_ar/fala/{nome}", r_fala)
    v._add_route("/narrador_ar/video", r_video, method="POST")
    v._add_route("/narrador_ar/gravacao", r_gravacao)

    visto = set()

    def lista(x):
        if x is None:
            return None
        if type(x).__name__ not in visto:
            visto.add(type(x).__name__)
            amostra = x[:3] if hasattr(x, "__getitem__") else x
            print(f"   🔎 formato da pose: {type(x).__name__} len={len(x) if hasattr(x, '__len__') else '?'} "
                  f"amostra={amostra!r} tipos={[type(e).__name__ for e in (x[:3] if isinstance(x, list) else [])]}",
                  flush=True)
        buf = None
        if hasattr(x, "code") and hasattr(x, "data"):          # msgpack ExtType: código 0 com 1 byte = "undefined"
            if len(x.data) < 4:                                # (mão não rastreada / controle ausente)
                return None
            buf = bytes(x.data)
        elif isinstance(x, (bytes, bytearray, memoryview)):    # Float32Array binário
            buf = bytes(x)
        elif isinstance(x, (list, tuple)) and x and all(isinstance(e, (bytes, bytearray)) for e in x):
            buf = b"".join(bytes(e) for e in x)
        elif isinstance(x, dict) and x and all(str(k).isdigit() for k in x):   # {"0": v0, "1": v1, ...}
            return [round(float(x[k]), 4) for k in sorted(x, key=lambda k: int(k))]
        if buf is not None:
            if len(buf) % 4:
                raise ValueError(f"pose binária com {len(buf)} bytes")
            return np.frombuffer(buf, dtype=np.float32).round(4).tolist()
        return np.asarray(x, dtype=float).round(4).tolist()

    def toque(ponta):
        """ponta (mundo) perto do botão flutuante -> pausa/continua (arma de novo só depois de afastar)."""
        cab = st["cabeca"]
        if cab is None or ponta is None:
            return
        H = np.array(cab).reshape(4, 4, order="F")
        d = float(np.linalg.norm(np.asarray(ponta) - (H[:3, :3] @ BOTAO + H[:3, 3])))
        st["dedo_perto"] = d < 0.12
        if d < 0.06 and st["botao_armado"] and time.time() - st.get("t_botao", 0.0) > 2.0:   # 13/11: sem toque duplo
            st["botao_armado"] = False
            st["t_botao"] = time.time()
            asyncio.get_running_loop().run_in_executor(None, botao)
        elif d > 0.10:
            st["botao_armado"] = True

    @v.add_handler("CONTROLLER_MOVE")
    async def on_ctrl(event, session):
        st["cont"]["controle"] += 1
        val = event.value or {}
        try:
            ls = val.get("leftState")
            x = bool(ls.get("aButton")) if isinstance(ls, dict) else False   # X do controle esquerdo (igual ao teleop)
            agora = time.time()
            if x and not st["x_ant"] and agora - st["t_x"] > 1.0:
                st["t_x"] = agora
                print("   🔘 X apertado", flush=True)
                asyncio.get_running_loop().run_in_executor(None, botao)
            st["x_ant"] = x
        except Exception as e:  # noqa: BLE001
            print(f"⚠️ X: {e}", flush=True)
        try:
            dir_ = lista(val.get("right"))
            if dir_ and len(dir_) >= 16 and any(dir_):
                toque(dir_[12:15])                                    # ponta do controle direito no botão
        except Exception:
            pass

    @v.add_handler("HAND_MOVE")
    async def on_hand(event, session):
        try:
            val = event.value or {}
            st["maos"] = {k: lista(val.get(k)) for k in ("left", "right") if val.get(k) is not None}
            st["t_maos"] = time.time()
            g = st["grav"]
            if g:
                esq, dir_g = st["maos"].get("left"), st["maos"].get("right")
                bits = (1 if esq and len(esq) == 400 else 0) | (2 if dir_g and len(dir_g) == 400 else 0)
                z = [0.0] * 400
                g["maos"].write(struct.pack("<dB", st["t_maos"], bits)
                                + struct.pack("<800f", *((esq if bits & 1 else z) + (dir_g if bits & 2 else z))))
                g["n_maos"] += 1
            st["cont"]["mao"] += 1
            dir_ = st["maos"].get("right")
            if dir_ and len(dir_) >= 160:
                toque(dir_[9 * 16 + 12: 9 * 16 + 15])                  # ponta do indicador direito (junta 9)
        except Exception:
            pass

    @v.add_handler("CAMERA_MOVE")
    async def on_cam(event, session):
        try:
            st["cabeca"] = lista(event.value["camera"]["matrix"])
            st["cont"]["cabeca"] += 1
            g = st["grav"]
            if g and st["cabeca"] and len(st["cabeca"]) == 16:
                g["cabeca"].write(struct.pack("<d16f", time.time(), *st["cabeca"]))
                g["n_cab"] += 1
        except Exception:
            pass

    @v.spawn(start=False)
    async def sessao(session):
        session.upsert([Hands(stream=True, key="hands", hideLeft=True, hideRight=True),
                        MotionControllers(stream=True, key="motionControllers", left=True, right=True)], to="bgChildren")
        enviado, t_diag = {}, time.time()
        while True:
            try:
                agora = time.time()
                if agora - t_diag > 15:
                    t_diag = agora
                    print(f"   📊 últimos 15 s: {st['cont']}", flush=True)
                    st["cont"] = {k: 0 for k in st["cont"]}
                sig_topo = (st["tarefa"], st["passo"], st["pausado"], agora - st["t_quadro"] < 12, bool(st["erro"]),
                            round(st["ms"] / 500), st["ouvido"], agora - st["t_maos"] < 1.0,
                            (bool(st["grav"]) if SO_GRAVA else int(agora - st["grav"]["t0"])) if st["grav"] else None)
                idade = agora - st["t_legenda"]
                fixa = st["tarefa"] == "cafe"
                sig_leg = (st["legenda"], fixa or idade < 10) if st["legenda"] and (fixa or idade < 15) else None
                sig_prev = st["t_quadro"] if st["previa"] is not None and agora - st["t_quadro"] < 12 else None
                fila, tirar = [], []
                if enviado.get("topo") != sig_topo:
                    topo = desenha_topo(st)
                    fila.append(ImageBackground(topo, aspect=topo.shape[1] / topo.shape[0], height=0.055,
                                                distanceToCamera=0, position=[0, 0.30, -1.0], format="jpeg", quality=80,
                                                key="hud-topo", interpolate=True, opacity=0.85))
                    enviado["topo"] = sig_topo
                if enviado.get("leg") != sig_leg:
                    if sig_leg is None:
                        tirar.append("hud-legenda")
                    else:
                        fila.append(ImageBackground(desenha_legenda(st["legenda"], ""), aspect=1200 / 150, height=0.10,
                                                    distanceToCamera=0, position=[0, -0.27, -1.0], format="jpeg",
                                                    quality=80, key="hud-legenda", interpolate=True,
                                                    opacity=0.88 if sig_leg[1] else 0.35))
                    enviado["leg"] = sig_leg
                if enviado.get("prev") != sig_prev:
                    if sig_prev is None:
                        tirar.append("hud-previa")
                    else:
                        pv = st["previa"][::2, ::2]
                        fila.append(ImageBackground(pv, aspect=pv.shape[1] / pv.shape[0], height=0.16,
                                                    distanceToCamera=0, position=[-0.45, 0.10, -1.0], format="jpeg",
                                                    quality=70, key="hud-previa", interpolate=True, opacity=0.8))
                    enviado["prev"] = sig_prev
                sig_bot = (bool(st["grav"]) if SO_GRAVA else st["pausado"], st["dedo_perto"])
                if enviado.get("bot") != sig_bot:
                    fila.append(ImageBackground((desenha_botao_grava if SO_GRAVA else desenha_botao)(*sig_bot), aspect=1.0, height=0.06, distanceToCamera=0,
                                                position=BOTAO.tolist(), format="jpeg", quality=85, key="hud-botao",
                                                interpolate=True, opacity=0.9))
                    enviado["bot"] = sig_bot
                if fila:
                    session.upsert(fila, to="bgChildren")
                if tirar:
                    session.remove @ tirar
            except AssertionError:
                return                                   # o óculos desconectou
            await asyncio.sleep(0.2)

    ips = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
    print("🥽 assistente AR (sem robô). No navegador do óculos:", flush=True)
    for ip in ips:
        if ip.startswith(("192.168.", "10.")):
            print(f"      https://{ip}:{a.porta}/ar", flush=True)
    print(f"   conversa, quadros e poses das mãos em {pasta}", flush=True)
    v.run()


if __name__ == "__main__":
    main()
