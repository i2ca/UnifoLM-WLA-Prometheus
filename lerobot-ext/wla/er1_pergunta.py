#!/usr/bin/env python
"""
ER-1 PERGUNTA SIM/NÃO — o UnifoLM-ER-1 fica carregado e responde perguntas sobre a câmera AGORA
=============================================================================================
Para checar se uma tarefa foi CONCLUÍDA olhando a imagem (ex.: "Is the white cup under the coffee
strainer?"). Pega o quadro mais novo da câmera (cameras_wla_server, porta 5555), pergunta ao ER-1 e
devolve a resposta. Cada pergunta fica salva em ~/er1_perguntas/ (imagem + resposta).

    GET /pergunta?q=<pergunta em inglês>[&cam=head_stereo_left[,wrist_right]][&livre=1][&escala=0.5][&lora=0|1]
        -> {"resposta": "yes", "sim": true, "ms": 850, "imagem": ".../0003.jpg", "cru": "..."}
        (&max=N limita o tamanho da resposta livre; sem livre=1 a pergunta ganha "Answer only yes or no."; com livre=1 a resposta é texto livre)
        (05/11) &img=<caminho de um JPEG na PGX> usa essa foto no lugar da câmera; &recorte=x0,y0,x1,y1 (frações da imagem)
        recorta e amplia essa região antes de perguntar -- a luz da chaleira tem poucos pixels na cabeça
    GET /traduz?t=<texto>   tradução para PT-BR (só texto)
    GET /ultima.jpg    a imagem da última pergunta

    cd ~/DEV/unifolm-wla && ~/miniforge3/envs/wla/bin/python \\
        ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/er1_pergunta.py          # porta 8098
    curl "http://127.0.0.1:8098/pergunta?q=Is%20the%20white%20cup%20under%20the%20coffee%20strainer%3F"

O ER-1 disputa a GPU com o WLA: pergunte de vez em quando (a cada poucos segundos), não a cada consulta.
"""
import argparse
import base64
import json
import re
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch
try:
    import zmq
except ImportError:   # 15/11: a Athena não tem pyzmq (testes só com &img=)
    zmq = None
from PIL import Image

import os  # noqa: E402

ER1 = os.environ.get("ER1_MODELO", "playground/Pretrained_models/UnifoLM-ER-1")   # 15/11: Athena = /data/mrwlker/UnifoLM-ER-1


class Cameras:
    """Último quadro de cada câmera da mensagem do cameras_wla_server (JPEG em BGR, como o OpenCV).
    02/10: guarda o JPEG cru e só decodifica a câmera pedida (antes decodificava 4 câmeras a 30 Hz), e se
    nada chega por 2 s refaz o socket — o receptor ficou parado com o stream no ar e toda pergunta voltava
    "sem imagem recente"."""

    def __init__(self, robo, porta):
        self.robo, self.porta = robo, porta
        self.jpg, self.t = {}, {}
        threading.Thread(target=self._laco, daemon=True).start()

    @property
    def bgr(self):
        return {n: self.quadro(n) for n in self.jpg}

    def quadro(self, nome):
        b = self.jpg.get(nome)
        return None if b is None else cv2.imdecode(np.frombuffer(base64.b64decode(b), np.uint8), cv2.IMREAD_COLOR)

    def _laco(self):
        if zmq is None:   # 15/11: sem pyzmq (Athena, testes com &img=): sem câmera ao vivo
            print("[ER-1] sem pyzmq: só perguntas com &img=", flush=True)
            return
        while True:
            s = zmq.Context.instance().socket(zmq.SUB)
            s.setsockopt_string(zmq.SUBSCRIBE, "")
            s.setsockopt(zmq.RCVHWM, 2)
            s.setsockopt(zmq.RCVTIMEO, 2000)
            s.setsockopt(zmq.LINGER, 0)
            s.connect(f"tcp://{self.robo}:{self.porta}")
            while True:
                try:
                    m = json.loads(s.recv_multipart()[0])
                except zmq.Again:
                    print("[ER-1] câmera muda há 2 s: reconectando", flush=True)
                    break
                except Exception:
                    continue
                for nome, b in (m.get("images") or {}).items():
                    if isinstance(b, str):
                        self.jpg[nome] = b
                        self.t[nome] = time.time()
            s.close()


def junta_vertical(quadros):
    """11/11: várias câmeras numa imagem SÓ, uma embaixo da outra (1ª em cima), todas na largura da 1ª. Tira as
    faixas pretas (a câmera da cabeça vem centrada num quadro 640x480). Uso: cam=head_panoramica+head_stereo_left."""
    larg = min(q.shape[1] for q in quadros)
    partes = []
    for q in quadros:
        claro = np.where(q.max(axis=2).mean(axis=1) > 12)[0]      # linhas que não são faixa preta
        if len(claro) > 20:
            q = q[claro[0]:claro[-1] + 1]
        partes.append(cv2.resize(q, (larg, round(q.shape[0] * larg / q.shape[1])), interpolation=cv2.INTER_AREA))
    return np.vstack(partes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robo", default="192.168.123.164")
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--adaptador", default=str(Path.home() / "DEV/unifolm-wla/playground/Checkpoints/er1_lora_prometheus/adaptador_ep2"),
                    help="LoRA do ER-1 treinado na nossa cena (94,9%% nas perguntas de teste); '' = só o original. "
                         "Ligado nas perguntas com lora=1; desligado na descrição livre e na tradução")
    ap.add_argument("--lora-livre", action="store_true",
                    help="11/11: a conversa LIVRE (e o stream) também usa o adaptador (ER-1 v2: EPIC + LCAD); "
                         "sem isto o adaptador só entra nas perguntas sim/não")
    ap.add_argument("--rgb", action="store_true", help="se as cores saírem trocadas (maçã azul), use isto")
    ap.add_argument("--pasta", default=str(Path.home() / "er1_perguntas"))
    a = ap.parse_args()
    pasta = Path(a.pasta)
    pasta.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForImageTextToText, AutoProcessor
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(ER1)
    modelo = AutoModelForImageTextToText.from_pretrained(ER1, dtype=torch.bfloat16, device_map="cuda").eval()
    import contextlib
    tem_lora = bool(a.adaptador) and Path(a.adaptador).exists()
    if tem_lora:
        from peft import PeftModel
        modelo = PeftModel.from_pretrained(modelo, a.adaptador).eval()
        print(f"ER-1 + adaptador {a.adaptador}", flush=True)

    def sem_lora():
        return modelo.disable_adapter() if tem_lora else contextlib.nullcontext()
    print(f"ER-1 carregado em {time.time() - t0:.0f} s", flush=True)
    cams = Cameras(a.robo, 5555)
    trava = threading.Lock()
    estado = {"n": len(list(pasta.glob("*.json"))), "ultima": None}

    def recorta(b, recorte, lado=448):
        """05/11: recorte=(x0, y0, x1, y1) em frações -> a região ampliada (o lado maior vira `lado` px)."""
        h, w = b.shape[:2]
        x0, y0, x1, y1 = recorte
        c = b[int(y0 * h):max(int(y1 * h), int(y0 * h) + 2), int(x0 * w):max(int(x1 * w), int(x0 * w) + 2)]
        f = lado / max(c.shape[:2])
        return cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)

    def monta(q, cam, livre, escala=1.0, img=None, recorte=None):
        """(msgs, bgr) da pergunta, ou ({"erro": ...}, None) sem imagem recente."""
        # cam pode ser várias, separadas por vírgula (02/10: cabeça + punho direito para a narração): vão em ordem
        bgrs = []
        if img:   # 05/11: uma foto salva (captura_luz.py) no lugar da câmera
            lidas = [cv2.imread(i) for i in img.split("+")]   # 11/11: a.jpg+b.jpg = juntas numa imagem só
            if any(x is None for x in lidas):
                return {"erro": f"não consegui ler a imagem {img}"}, None
            b = lidas[0] if len(lidas) == 1 else junta_vertical(lidas)
            # 11/11: o arquivo tem as cores DE VERDADE (as fotos das perguntas agora também são salvas assim)
            bgrs = [b if not a.rgb else cv2.cvtColor(b, cv2.COLOR_BGR2RGB)]   # -> convenção da câmera
            cam = ""
        for c in [c for c in cam.split(",") if c]:   # 30/10: cam vazia = pergunta só de texto (robô desligado)
            if "+" in c:   # 11/11: head_panoramica+head_stereo_left = as duas juntas numa imagem só
                partes = [(cams.quadro(x), cams.t.get(x, 0)) for x in c.split("+")]
                t = min(tt for _, tt in partes)
                b = junta_vertical([q for q, _ in partes]) if all(q is not None for q, _ in partes) else None
            else:
                t = cams.t.get(c, 0)
                b = cams.quadro(c)
            if b is None or time.time() - t > 2.0:
                r = {"erro": f"sem imagem recente da câmera '{c}' (há {time.time() - t:.0f} s; chegando: {sorted(cams.jpg)})"}
                print(f"[ER-1] {r['erro']}", flush=True)
                return r, None
            bgrs.append(b)
        if recorte:
            bgrs = [recorta(b, recorte) for b in bgrs]
        if escala != 1.0:   # imagem menor = menos tokens = o ER-1 disputa menos a GPU com o WLA (02/10)
            bgrs = [cv2.resize(b, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA) for b in bgrs]
        rgbs = [b if a.rgb else cv2.cvtColor(b, cv2.COLOR_BGR2RGB) for b in bgrs]
        bgr = (np.hstack([cv2.resize(b, (bgrs[0].shape[1], bgrs[0].shape[0])) for b in bgrs]) if bgrs
               else None)   # só para salvar
        texto = q if livre else f"{q}\nLook carefully at the image. Answer only yes or no."
        msgs = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(x)} for x in rgbs]
                 + [{"type": "text", "text": texto}]}]
        return msgs, bgr

    def pergunta(q, cam, livre, max_tokens=120, escala=1.0, lora=None, img=None, recorte=None):
        msgs, bgr = monta(q, cam, livre, escala, img, recorte)
        if bgr is None and isinstance(msgs, dict):
            return msgs
        with trava:
            entrada = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt").to(modelo.device)
            tq = time.perf_counter()
            with torch.inference_mode():
                usa = ((not livre) or a.lora_livre) if lora is None else lora   # padrão: adaptador só no sim/não
                with (contextlib.nullcontext() if usa else sem_lora()):
                    saida = modelo.generate(**entrada, max_new_tokens=8 if not livre else max_tokens, do_sample=False)
            ms = round((time.perf_counter() - tq) * 1000)
            cru = proc.decode(saida[0, entrada["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            estado["n"] += 1
            n = estado["n"]
        m = re.search(r"\b(yes|no)\b", cru.lower())
        r = {"pergunta": q, "camera": img or cam, "recorte": recorte, "resposta": m.group(1) if m else cru, "sim": (m.group(1) == "yes") if m else None,
             "ms": ms, "cru": cru, "hora": time.strftime("%H:%M:%S")}
        if bgr is not None:
            img = pasta / f"{n:04d}.jpg"
            # 11/11: salva com as cores de verdade (com --rgb o quadro está em RGB e a foto saía com o laranja AZUL)
            cv2.imwrite(str(img), bgr[:, :, ::-1] if a.rgb else bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            r["imagem"] = str(img)
            estado["ultima"] = img
        (pasta / f"{n:04d}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
        print(f"[ER-1] {r['hora']} {ms} ms | {cam} | {q} -> {r['resposta']}", flush=True)
        return r

    def pergunta_stream(q, cam, max_tokens, escreve):
        """30/10: resposta LIVRE em pedaços, enquanto gera (a cabine começa a falar na 1ª frase). Sem adaptador."""
        from transformers import TextIteratorStreamer
        msgs, bgr = monta(q, cam, True)
        if bgr is None and isinstance(msgs, dict):
            escreve(json.dumps(msgs, ensure_ascii=False))
            return
        with trava:
            entrada = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt").to(modelo.device)
            st = TextIteratorStreamer(proc.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=120)
            tq = time.perf_counter()
            erro = []

            def gera():
                try:
                    with torch.inference_mode(), (contextlib.nullcontext() if a.lora_livre else sem_lora()):
                        modelo.generate(**entrada, max_new_tokens=max_tokens, do_sample=False, streamer=st)
                except Exception as e:  # noqa: BLE001
                    erro.append(repr(e))
                    st.end()
            th = threading.Thread(target=gera, daemon=True)
            th.start()
            txt, primeiro = "", None
            for pedaco in st:
                if pedaco:
                    primeiro = primeiro or round((time.perf_counter() - tq) * 1000)
                    txt += pedaco
                    escreve(pedaco)
            th.join()
            ms = round((time.perf_counter() - tq) * 1000)
        print(f"[ER-1] stream {ms} ms (1º pedaço {primeiro} ms) | {cam or 'sem câmera'} | {q[-60:]!r} -> {txt[:80]!r}"
              + (f" | ERRO {erro[0]}" if erro else ""), flush=True)

    def traduz(texto):
        """Só texto, sem imagem: traduz para português do Brasil (histórico de falas da cabine, 02/10)."""
        msgs = [{"role": "user", "content": [{"type": "text", "text":
                 "Translate to Brazilian Portuguese. Reply with only the translation, nothing else.\n\n" + texto}]}]
        with trava:
            entrada = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt").to(modelo.device)
            tq = time.perf_counter()
            with torch.inference_mode():
                with sem_lora():
                    saida = modelo.generate(**entrada, max_new_tokens=80, do_sample=False)
            ms = round((time.perf_counter() - tq) * 1000)
            pt = proc.decode(saida[0, entrada["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"[ER-1] tradução {ms} ms | {texto} -> {pt}", flush=True)
        return {"texto": texto, "pt": pt, "ms": ms}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def _manda(self, corpo, tipo, codigo=200):
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(corpo)))
            self.end_headers()
            self.wfile.write(corpo)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(u.query, keep_blank_values=True)   # cam= vazia = só texto
            if u.path == "/pergunta" and qs.get("q"):
                r = pergunta(qs["q"][0], qs.get("cam", ["head_stereo_left"])[0], qs.get("livre", ["0"])[0] == "1",
                             int(qs.get("max", ["120"])[0]), float(qs.get("escala", ["1"])[0]),
                             {"1": True, "0": False}.get(qs.get("lora", [""])[0]), qs.get("img", [None])[0],
                             tuple(float(v) for v in qs["recorte"][0].split(",")) if qs.get("recorte", [""])[0] else None)
                return self._manda(json.dumps(r, ensure_ascii=False).encode(), "application/json")
            if u.path == "/pergunta_stream" and qs.get("q"):
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()   # HTTP/1.0: o corpo vai até fechar a conexão

                def escreve(t):
                    self.wfile.write(t.encode())
                    self.wfile.flush()
                return pergunta_stream(qs["q"][0], qs.get("cam", [""])[0], int(qs.get("max", ["200"])[0]), escreve)
            if u.path == "/traduz" and qs.get("t"):
                return self._manda(json.dumps(traduz(qs["t"][0]), ensure_ascii=False).encode(), "application/json")
            if u.path.startswith("/camera/") and u.path.endswith(".jpg"):   # 28/10: a câmera sem o executor do WLA
                nome = urllib.parse.unquote(u.path[8:-4])
                nomes = nome.split("+")   # 11/11: a+b = as duas juntas
                qs_ = [cams.quadro(x) for x in nomes]
                img = None if any(q is None for q in qs_) else (qs_[0] if len(qs_) == 1 else junta_vertical(qs_))
                if img is None or time.time() - min(cams.t.get(x, 0) for x in nomes) > 2:
                    return self._manda(b"sem imagem", "text/plain", 404)
                # o servidor de câmeras manda RGB (por isso o --rgb); o JPEG do navegador quer BGR (caneca amarela
                # saía azul sem a troca)
                ok, jpg = cv2.imencode(".jpg", img[:, :, ::-1] if a.rgb else img, [cv2.IMWRITE_JPEG_QUALITY, 75])
                return self._manda(jpg.tobytes(), "image/jpeg")
            if u.path == "/ultima.jpg" and estado["ultima"]:
                return self._manda(Path(estado["ultima"]).read_bytes(), "image/jpeg")
            self._manda(b"use /pergunta?q=...", "text/plain", 404)

    srv = ThreadingHTTPServer(("0.0.0.0", a.porta), H)
    print(f"🧠 ER-1 pergunta sim/não em http://0.0.0.0:{a.porta}/pergunta?q=... | imagens em {pasta}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
