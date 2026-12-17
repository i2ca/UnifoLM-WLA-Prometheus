#!/usr/bin/env python
"""NARRADOR ER-1 (13/11/2026) — durante a teleoperação, o ER-1 da PGX olha as câmeras a cada poucos segundos, descreve
em uma frase o que você está fazendo e FALA no seu ouvido. É só um teste de leitura: não manda nada para o robô
(só lê as câmeras pelo er1_pergunta.py da PGX, que já fica no ar na screen cabine_er1).

    python3 narrador_er1.py                        # fala no ALTO-FALANTE DO ÓCULOS (junto com o teleop/record)
    python3 narrador_er1.py --intervalo 3 --cam head_stereo_left --som-notebook

Como chega no óculos: grava ~/narrador_er1/vivo/ultima.json + fala_N.wav; o televuer serve essa pasta em
https://<notebook>:8012/narrador/ e um script no index.html do Vuer toca cada fala nova (precisa de um toque/clique
na página, o "Enter VR" já vale). Cada frase também fica em ~/narrador_er1/<data>.jsonl com a hora, para alinhar
com os episódios gravados.

Precisa na PGX: er1_pergunta.py (porta 8098) e voz_kokoro.py (porta 8099, screen "voz", só em 127.0.0.1: o
narrador abre um túnel ssh sozinho). Sem o Kokoro, só o --som-notebook fala (spd-say).
"""
import argparse
import difflib
import json
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

PERGUNTA = ("As mãos deste robô estão sendo controladas por uma pessoa à distância. Olhe as imagens e diga, em UMA "
            "frase curta em português começando com \"Você está\", o que as mãos do robô estão fazendo agora e com "
            "qual objeto. Se as mãos estiverem paradas, diga isso.")



def pega(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pgx", default="192.168.123.165")
    ap.add_argument("--cam", default="head_stereo_left,wrist_right", help="câmeras (vírgula = imagens separadas)")
    ap.add_argument("--intervalo", type=float, default=4.0, help="segundos entre perguntas")
    ap.add_argument("--escala", type=float, default=0.5)
    ap.add_argument("--voz", default="pm_alex")
    ap.add_argument("--vel", type=float, default=1.15)
    ap.add_argument("--som-notebook", action="store_true", help="também toca no som do notebook")
    ap.add_argument("--kokoro", default="http://127.0.0.1:8099", help="Kokoro (túnel ssh para a PGX)")
    ap.add_argument("--repete", type=float, default=0.8, help="não fala de novo frase com semelhança acima disso")
    a = ap.parse_args()

    er1 = f"http://{a.pgx}:8098/pergunta?" + urllib.parse.urlencode(
        {"livre": 1, "max": 45, "lora": 0, "escala": a.escala, "cam": a.cam, "q": PERGUNTA})
    log = Path.home() / "narrador_er1" / f"{time.strftime('%Y%m%d')}.jsonl"
    log.parent.mkdir(exist_ok=True)
    vivo = log.parent / "vivo"
    vivo.mkdir(exist_ok=True)
    falando = threading.Event()
    livre_em = [0.0]   # o óculos ainda está tocando a fala anterior até essa hora
    try:
        pega(f"{a.kokoro}/vozes", 3)
    except Exception:
        print("🔌 abrindo túnel ssh para o Kokoro da PGX", flush=True)
        porta = a.kokoro.rsplit(":", 1)[1]
        subprocess.run(["ssh", "-fN", "-o", "ExitOnForwardFailure=yes", "-L", f"{porta}:127.0.0.1:8099", a.pgx], check=False)
        time.sleep(1.5)

    def publica(n, texto, wav):
        """ultima.json + fala_N.wav na pasta servida pelo televuer (troca atômica: o óculos nunca lê pela metade)."""
        nome = f"fala_{n}.wav" if wav else ""
        if wav:
            (vivo / nome).write_bytes(wav)
        tmp = vivo / "ultima.json.tmp"
        tmp.write_text(json.dumps({"n": n, "t": time.time(), "texto": texto, "wav": nome}, ensure_ascii=False))
        tmp.replace(vivo / "ultima.json")
        for velho in vivo.glob("fala_*.wav"):
            if velho.name != nome and time.time() - velho.stat().st_mtime > 60:
                velho.unlink(missing_ok=True)

    def fala(texto, n):
        wav = b""
        try:
            wav = pega(f"{a.kokoro}/fala?" + urllib.parse.urlencode({"texto": texto, "voz": a.voz, "vel": a.vel}), 10)
        except Exception as e:
            print(f"   (sem Kokoro: {e})", flush=True)
        publica(n, texto, wav)
        if wav:
            livre_em[0] = time.time() + max(0, len(wav) - 44) / (24000 * 2) + 1.0   # wav 24 kHz 16 bits mono
        if not a.som_notebook:
            return
        falando.set()
        try:
            if wav:
                with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                    f.write(wav)
                    f.flush()
                    subprocess.run(["pw-play", f.name], check=False)
            else:
                subprocess.run(["spd-say", "-w", "-l", "pt", texto], check=False)
        finally:
            falando.clear()

    print(f"🧠 narrador ER-1: {a.cam} a cada {a.intervalo:.0f} s | log {log} | Ctrl+C para parar", flush=True)
    anterior, n = "", 0
    while True:
        t0 = time.time()
        try:
            r = json.loads(pega(er1))
            texto = (r.get("cru") or r.get("resposta") or "").strip()
            if r.get("erro") or not texto:
                print(f"⚠️ {r.get('erro', 'resposta vazia')}", flush=True)
            else:
                igual = difflib.SequenceMatcher(None, texto.lower(), anterior.lower()).ratio() >= a.repete
                hora = time.strftime("%H:%M:%S")
                print(f"{hora} ({r.get('ms')} ms){' [igual, calado]' if igual else ''} {texto}", flush=True)
                with open(log, "a") as f:
                    f.write(json.dumps({"t": time.time(), "hora": hora, "texto": texto, "cam": a.cam,
                                        "imagem_pgx": r.get("imagem"), "falou": not igual}, ensure_ascii=False) + "\n")
                if not igual and not falando.is_set() and time.time() >= livre_em[0]:
                    n += 1
                    anterior = texto
                    threading.Thread(target=fala, args=(texto, n), daemon=True).start()
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"⚠️ ER-1 não respondeu: {e}", flush=True)
        try:
            time.sleep(max(0.2, a.intervalo - (time.time() - t0)))
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
