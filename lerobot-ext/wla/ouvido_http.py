#!/usr/bin/env python
"""OUVIDO HTTP (13/11/2026): Whisper large-v3-turbo (o mesmo do ouvido_g1.py) servido por HTTP na PGX, para o
assistente AR (assistente_ar.py) transcrever o que a pessoa fala no microfone do ÓCULOS.

    POST /transcreve   corpo = WAV PCM 16 bits mono (qualquer taxa; reamostra para 16 kHz)  -> {"texto": ..., "ms": ...}
    POST /transcreve?ts=1   áudio longo, com {"trechos": [{"timestamp": [ini, fim], "text": ...}]} (13/11)

    ~/miniforge3/envs/wla/bin/python ouvido_http.py --porta 8097      (screen "ouvido" na PGX)
"""
import argparse
import io
import json
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--porta", type=int, default=8097)
    ap.add_argument("--modelo", default="openai/whisper-large-v3-turbo")
    a = ap.parse_args()
    import torch
    from transformers import pipeline
    t0 = time.time()
    asr = pipeline("automatic-speech-recognition", model=a.modelo, dtype=torch.float16, device="cuda:0")
    trava = threading.Lock()
    print(f"🎤 Whisper pronto em {time.time() - t0:.0f} s", flush=True)

    def transcreve(wav: bytes, ts: bool = False) -> dict:
        with wave.open(io.BytesIO(wav)) as w:
            sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
            x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            x = x.reshape(-1, ch).mean(1)
        if sr != 16000:
            x = np.interp(np.arange(0, len(x), sr / 16000), np.arange(len(x)), x).astype(np.float32)
        if len(x) < 16000 * 0.3 or np.abs(x).max() < 0.01:
            return {"texto": "", "ms": 0}
        tq = time.perf_counter()
        with trava:
            if ts:   # 13/11: gravação inteira (minutos) com o tempo de cada frase (processa_gravacao_ar.py)
                r = asr({"raw": x, "sampling_rate": 16000}, chunk_length_s=30, batch_size=8, return_timestamps=True,
                        generate_kwargs={"language": "portuguese", "task": "transcribe"})
                return {"texto": r["text"].strip(), "ms": round((time.perf_counter() - tq) * 1000),
                        "trechos": [{"timestamp": list(c["timestamp"]), "text": c["text"]} for c in r.get("chunks", [])]}
            r = asr({"raw": x, "sampling_rate": 16000},
                    generate_kwargs={"language": "portuguese", "task": "transcribe"})
        return {"texto": r["text"].strip(), "ms": round((time.perf_counter() - tq) * 1000)}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            corpo = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                r = transcreve(corpo, ts="ts=1" in self.path)
            except Exception as e:  # noqa: BLE001
                r = {"texto": "", "erro": str(e)[:120]}
            print(f"🎤 {r}", flush=True)
            b = json.dumps(r, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            b = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

    ThreadingHTTPServer(("0.0.0.0", a.porta), H).serve_forever()


if __name__ == "__main__":
    main()
