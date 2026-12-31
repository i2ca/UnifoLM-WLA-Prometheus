# voz.py TEXTO SAIDA.wav VOZ: só o texto, porque instrução de estilo na frente o modelo lê em voz alta (29/12). Fala do próprio Gemini (TTS), pelo proxy da lcad232
import sys,json,base64,wave,requests,time
from pathlib import Path
def so_som(b):
    """O 3.8 devolve um WAV inteiro com a etiqueta C2PA no fim; tocada como som, vira um estouro (29/12). Fica só o bloco de áudio."""
    i=12
    while b[:4]==b"RIFF" and i+8<=len(b):
        n=int.from_bytes(b[i+4:i+8],"little")
        if b[i:i+4]==b"data": return b[i+8:i+8+n]
        i+=8+n+(n&1)
    return b
def fala(txt,arq,voz,estilo="",proxy="http://127.0.0.1:8898",voltas=3,modelos=("gemini-3.8-flash-tts","gemini-3.1-flash-tts-preview","gemini-2.5-flash-preview-tts","gemini-3.8-flash-lite-tts")):
    k=(Path.home()/".config/gemini_key").read_text().strip()
    for i in range(voltas):
        for m in modelos:
            r=requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",headers={"x-goog-api-key":k},proxies={"https":proxy} if proxy else None,timeout=60,json={"contents":[{"parts":[{"text":estilo+txt}]}],"generationConfig":{"responseModalities":["AUDIO"],"speechConfig":{"voiceConfig":{"prebuiltVoiceConfig":{"voiceName":voz}}}}})
            if r.status_code==200:
                p=r.json()["candidates"][0].get("content",{}).get("parts",[{}])[0].get("inlineData")
                if p:
                    b=so_som(base64.b64decode(p["data"])); sr=int(p["mimeType"].split("rate=")[1].split(";")[0]) if "rate=" in p["mimeType"] else 24000
                    w=wave.open(arq,"wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(b); w.close(); return m,len(b)/2/sr
            print(m,r.status_code,r.text[:160].replace("\n"," ") if r.status_code!=200 else "vazio",flush=True)
        if i<voltas-1: time.sleep(20)
    raise SystemExit("sem voz")
if __name__=="__main__": print(fala(*sys.argv[1:4]))
