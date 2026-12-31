"""cameras_ao_vivo.py: as câmeras do robô direto para a tela do painel, sempre ao vivo, mesmo sem executor nem tarefa. Só escuta (porta 5555); não manda nada ao robô.
Uma conexão por aba (websocket): 1 byte com o número da câmera + o JPEG. Quem está atrasado pula quadros. Sem ninguém olhando, desliga a escuta."""
import argparse, asyncio, base64, json, time
import zmq, zmq.asyncio
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed
CAMERAS = ["head_stereo_left", "head_panoramica", "wrist_left", "wrist_right", "head_depth"]      # a ordem é o número usado na tela
ap = argparse.ArgumentParser(); ap.add_argument("--robo", default="192.168.123.164"); ap.add_argument("--porta", type=int, default=8622); ap.add_argument("--painel", type=int, default=8621); ap.add_argument("--fps", type=float, default=15); a = ap.parse_args()
quadros, abas, novo = {}, set(), asyncio.Condition()


async def escuta():
    ctx = zmq.asyncio.Context.instance(); s, ult = None, 0.
    while True:
        if not abas:
            if s: s.close(0); s = None
            await asyncio.sleep(.2); continue
        if s is None:
            s = ctx.socket(zmq.SUB); s.setsockopt(zmq.CONFLATE, 1); s.setsockopt(zmq.SUBSCRIBE, b""); s.connect(f"tcp://{a.robo}:5555"); chegou = time.monotonic()
        if not await s.poll(1000):
            if time.monotonic() - chegou > 5: s.close(0); s = None      # o robô reiniciou: conecta de novo
            continue
        m = await s.recv(); chegou = time.monotonic()
        if chegou - ult < .9 / a.fps: continue
        ult = chegou
        try: im = json.loads(m)["images"]
        except (ValueError, KeyError): continue
        async with novo: quadros.update({i: bytes([i]) + base64.b64decode(im[c]) for i, c in enumerate(CAMERAS) if im.get(c)}); novo.notify_all()


async def aba(ws):
    abas.add(ws)
    try:
        while True:
            async with novo: await novo.wait(); q = list(quadros.values())
            for b in q: await ws.send(b)
    except ConnectionClosed: pass
    finally: abas.discard(ws)


async def main():
    async with serve(aba, "127.0.0.1", a.porta, compression=None, write_limit=200_000, origins=[f"http://{h}:{a.painel}" for h in ("127.0.0.1", "localhost")]):
        print(f"câmeras ao vivo: ws://127.0.0.1:{a.porta}", flush=True); await escuta()
try: asyncio.run(main())
except KeyboardInterrupt: pass
