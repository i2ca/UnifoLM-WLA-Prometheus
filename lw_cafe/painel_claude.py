"""painel_claude.py: tela para conversar com o Claude enquanto ele controla o robô (simulação ou real) e depurar o que ele faz.
Roda no NOTEBOOK, com o login do Claude Code daqui. Uma sessão só, sempre aberta: dá para mandar mensagem no meio da ação.
    bash cafe_claude.sh        (abre a simulação na lcad232, o túnel e esta tela em http://127.0.0.1:8620)"""
import argparse, base64, json, os, queue, subprocess, sys, tempfile, threading, time, urllib.request, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
AQUI = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--porta", type=int, default=8620); ap.add_argument("--ferramentas", type=int, default=8662); ap.add_argument("--modelo", default="claude-sonnet-5-6"); ap.add_argument("--esforco", default="low"); ap.add_argument("--idioma", default="pt", choices=["pt", "en"], help="en: o Claude fala e escreve em inglês, e a tela também")
ap.add_argument("--mudo", type=float, default=20., help="s sem sinal do Claude até retomar sozinho"); ap.add_argument("--fora", default="http://10.9.8.232:8611/jpg/", help="página da simulação, para a câmera de fora"); ap.add_argument("--pasta", default=""); ap.add_argument("--cabine", default="", help="robô real: endereço da cabine; a mensagem do chat libera o robô sozinha")
MODELOS = {"claude-haiku-5-5": "Haiku 5.5", "claude-sonnet-5-6": "Sonnet 5.6", "claude-opus-5-6": "Opus 5.6"}
PASTA = None; VEZ = str(int(time.time()))


def robo(nome, e=None, espera=90):
    q = urllib.request.Request(f"http://127.0.0.1:{a.ferramentas}/ferramenta", data=json.dumps({"nome": nome, "entrada": e or {}}).encode(), headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(q, timeout=espera).read())
    if r.get("erro"): raise RuntimeError(str(r["resultado"])[:200])
    return r["resultado"]


TELA_EN = {"Prometheus com Claude": "Prometheus with Claude", "Conversa nova": "New conversation", "Descansar braços": "Rest arms", ">Parar<": ">Stop<", ">Enviar<": ">Send<", "pensa muito": "thinks a lot", "pensa médio": "thinks some", "pensa pouco (rápido)": "thinks little (fast)",
    "Peça, pergunte ou corrija. Enter envia; pode mandar no meio da ação.": "Ask or correct. Enter sends; you can write during a motion.", "De fora (só você vê)": "External (only you see it)", "Panorâmica": "Panoramic", "Punho direito": "Right wrist", "Punho esquerdo": "Left wrist", "Profundidade": "Depth",
    "Faça um café completo": "Make a full coffee", "Pegue a caneca": "Pick up the mug", "Ponha a caneca no coador": "Put the mug under the dripper", "Pegue a colher do suporte": "Take the spoon from its stand", "O que você está vendo?": "What do you see?", "O que deu errado?": "What went wrong?", ">Contexto": ">Context", ">Cabeça ": ">Head ", "Usar câmera do PC": "Use PC camera"}


def pagina():
    h = (AQUI / "painel_claude.html").read_text()
    if a.idioma == "en":
        for k, v in TELA_EN.items(): h = h.replace(k, v)
    return h.encode()


def fala_robo(txt):
    try: robo("_fala", {"texto": txt}, espera=5)
    except Exception as x: print("voz:", x, flush=True)


class Sessao:
    """O processo `claude` e a lista de eventos que a tela mostra."""
    def __init__(s):
        s.ev, s.cond, s.trava = [], threading.Condition(), threading.RLock(); s.modelo, s.esforco = a.modelo, a.esforco; s.proc = None; s.d = Path(tempfile.mkdtemp()); s.log = open(PASTA / "eventos.jsonl", "a"); s.limpa(); threading.Thread(target=s.vigia, daemon=True).start()

    def limpa(s): s.id, s.nova = str(uuid.uuid4()), True; s.ctx, s.janela, s.ocupado, s.turno_t, s.nomes, s.ch, s.pensa, s.age, s.ult = 0, 0, False, 0., {}, {}, 0., 0., 0.

    vida, feitas, ditas, voltas = 0., [], [], 0      # último sinal do Claude; o que a resposta em curso já fez; o que a pessoa disse nela; retomadas neste pedido

    def vigia(s):
        """30/12: duas vezes a resposta do Claude parou no meio da transmissão e a tela esperou para sempre. Sem sinal dele por MUDO segundos (e sem ferramenta em curso), reabre a mesma conversa e conta o que já foi feito."""
        while True:
            time.sleep(1)
            try:
                with s.trava:
                    if not s.ocupado or s.ch or time.time() - s.vida < a.mudo: continue
                    if s.voltas >= 3: s.fecha(); s.ocupado = False; s.poe("erro", texto="O Claude parou de responder 3 vezes seguidas. A mão ficou onde estava; mande a mensagem de novo."); s.situa(); fala_robo("I lost my connection. Please call me again." if a.idioma == "en" else "Perdi a conexão. Me chama de novo, por favor."); continue
                    s.voltas += 1; s.poe("aviso", texto=f"O Claude ficou {a.mudo:.0f} s sem responder; retomando sozinho ({s.voltas}ª vez).")
                    msg = "[Aviso do programa, não da pessoa] A conexão caiu no meio da sua resposta e a conversa foi reaberta. " + ("Ações suas que JÁ foram executadas e podem não aparecer acima, em ordem: " + " | ".join(s.feitas) + ". Não as repita. " if s.feitas else "") + ("A pessoa disse neste pedido: " + " / ".join(s.ditas) + ". " if s.ditas else "") + "Continue o pedido de onde parou, sem comentar a queda; se precisar, comece com ver()."
                    s.fecha(); s.abre(); s.vida = time.time(); s.proc.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": msg}}) + "\n"); s.proc.stdin.flush(); s.situa()
            except Exception as x: s.poe("erro", texto=f"não consegui retomar: {type(x).__name__}: {x}"); s.vida = time.time()

    def poe(s, tipo, **k):
        with s.cond:
            e = {"n": len(s.ev), "h": time.strftime("%H:%M:%S"), "tipo": tipo, **k}; s.ev.append(e); s.cond.notify_all(); s.log.write(json.dumps(e, ensure_ascii=False) + "\n"); s.log.flush()

    def situa(s): s.poe("situacao", ocupado=s.ocupado, ctx=s.ctx, janela=s.janela, modelo=s.modelo, esforco=s.esforco, pensa=round(s.pensa, 1), age=round(s.age, 1))

    def abre(s):
        import importlib, servidor_textos as X; importlib.reload(X); real = json.loads(robo("_estado"))["real"]      # mudou as instruções: vale na próxima conversa
        (s.d / "f.json").write_text(json.dumps(X.FERRAMENTAS_REAL if real else X.FERRAMENTAS)); (s.d / "mcp.json").write_text(json.dumps({"mcpServers": {"robo": {"command": sys.executable, "args": [str(AQUI / "mcp_gemini.py"), str(a.ferramentas), str(s.d / "f.json")]}}}))
        cmd = ["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--include-partial-messages", "--model", s.modelo, "--effort", s.esforco, "--tools", "", "--mcp-config", str(s.d / "mcp.json"), "--strict-mcp-config",
               "--allowedTools", "mcp__robo", "--setting-sources", "", "--system-prompt", X.sistema(real, a.idioma), *(("--session-id", s.id) if s.nova else ("--resume", s.id))]
        s.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=s.d, env={k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"})
        s.nova = False; threading.Thread(target=s.le, args=(s.proc,), daemon=True).start()

    def fecha(s):
        p, s.proc = s.proc, None
        if p and p.poll() is None:
            p.terminate()
            try: p.wait(5)
            except subprocess.TimeoutExpired: p.kill()

    def libera(s):
        """Robô real em espera (sem tarefa na cabine): dá a tarefa "livre", que só o põe para ouvir as ferramentas. Só acontece quando a pessoa manda mensagem: "parar" da cabine e parada por temperatura continuam valendo até lá."""
        def vivo():
            try: return json.loads(robo("_estado", espera=5))["vivo"]
            except (RuntimeError, ValueError): return False      # ValueError: logo que abre, ele ainda responde em texto (30/12: a primeira mensagem se perdia)
            #      # em espera, o servidor responde com ERRO ("o executor não está consultando"): é justamente quando precisa liberar
        try:
            if not a.cabine or vivo(): return True
            urllib.request.urlopen(urllib.request.Request(a.cabine + "/tarefa", data=b'{"texto": "livre"}', headers={"Content-Type": "application/json"}), timeout=4).read()
            for _ in range(50):
                time.sleep(.5)
                if vivo(): return True
            s.poe("erro", texto="O robô ainda não está pronto. Na PGX, veja se falta apertar Enter ou se ele ainda está indo para a pose inicial, e mande a mensagem de novo.")
        except Exception as x: s.poe("erro", texto=f"Não alcancei o executor na PGX: ele está aberto? ({x})")
        return False

    def manda(s, texto):
        if not s.libera(): return
        with s.trava:
            s.poe("pessoa", texto=texto)
            try: robo("_segue", espera=5)
            except Exception as x: return s.poe("erro", texto=f"o robô não respondeu: {x}")
            if s.proc is None or s.proc.poll() is not None: s.abre()
            if not s.ocupado: s.turno_t = s.ult = time.time(); s.pensa = s.age = 0.; s.voltas = 0; s.ditas = []; s.feitas = []; s.vida = time.time()
            s.ditas = s.ditas + [texto]
            s.ocupado = True; s.proc.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": texto}}) + "\n"); s.proc.stdin.flush(); s.situa()

    def para(s):
        """Segura a mão na hora e interrompe o Claude; a conversa continua na próxima mensagem."""
        try: robo("_parar", espera=5)
        except Exception as x: s.poe("erro", texto=f"não consegui parar o robô: {x}")
        with s.trava: s.fecha(); s.ocupado = False; s.ch = {}; s.poe("aviso", texto="Parado. A mão ficou onde estava."); s.situa()

    def le(s, proc):
        for l in proc.stdout:
            try: ev = json.loads(l)
            except ValueError:
                if "unrecognized_model" in l or not l.strip(): continue
                s.poe("erro", texto=l.strip()[:300]); continue
            if proc is not s.proc: return
            s.vida = time.time()
            try: s.trata(ev)
            except Exception as x: s.poe("erro", texto=f"{type(x).__name__}: {x}")
        if proc is s.proc and s.ocupado: s.ocupado = False; s.poe("erro", texto="o Claude fechou sozinho; mande outra mensagem para continuar"); s.situa()

    def trata(s, ev):
        t, ag = ev.get("type"), time.time()
        if t == "stream_event":
            d = ev["event"].get("delta", {})
            if ev["event"].get("type") == "message_start": s.feitas = []      # a resposta anterior chegou inteira: já está gravada na conversa
            if d.get("type") == "text_delta": s.poe("pedaco", texto=d["text"])
            elif d.get("type") == "thinking_delta" and d.get("thinking"): s.poe("pedaco_pensa", texto=d["thinking"])
        elif t == "assistant":
            m = ev["message"]; u = m.get("usage") or {}; s.ctx = sum(u.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")) or s.ctx
            for b in m.get("content", []):
                if b["type"] == "text" and b["text"].strip():
                    s.poe("claude", texto=b["text"].strip())
                    if a.cabine: threading.Thread(target=fala_robo, args=(b["text"],), daemon=True).start()
                elif b["type"] == "tool_use":
                    if not s.ch: s.pensa += ag - s.ult
                    e = dict(b["input"]); fala = e.pop("fala", ""); s.ch[b["id"]] = ag; s.nomes[b["id"]] = b["name"].split("__")[-1] + json.dumps(e, ensure_ascii=False); s.poe("acao", id=b["id"], nome=b["name"].split("__")[-1], entrada=e, fala=fala, pensou=round(ag - s.ult, 1) if len(s.ch) == 1 else 0)
            s.situa()
        elif t == "user" and isinstance(ev["message"].get("content"), list):
            for b in ev["message"]["content"]:
                if b.get("type") != "tool_result": continue
                c = b.get("content"); c = [{"type": "text", "text": c}] if isinstance(c, str) else c or []; fotos = []
                for i, x in enumerate(y for y in c if y["type"] == "image"):
                    n = f"{time.strftime('%H%M%S')}_{b['tool_use_id'][-6:]}_{i}.jpg"; (PASTA / n).write_bytes(base64.b64decode(x["source"]["data"])); fotos.append(n)
                t0 = s.ch.pop(b["tool_use_id"], ag); ini = max(t0, s.ult); s.age += max(0, ag - ini); s.ult = ag; s.feitas = s.feitas + [f"{s.nomes.pop(b['tool_use_id'], 'ação')} -> " + " ".join(x["text"] for x in c if x["type"] == "text")[:160]]; s.poe("retorno", id=b["tool_use_id"], texto="\n".join(x["text"] for x in c if x["type"] == "text"), fotos=fotos, levou=round(ag - ini, 1))
        elif t == "result":
            s.janela = max([m.get("contextWindow", 0) for m in (ev.get("modelUsage") or {}).values()] or [s.janela]); s.ocupado = False; s.ch = {}
            s.poe("fim", ok=not ev.get("is_error"), texto="" if not ev.get("is_error") else str(ev.get("result") or ev.get("subtype"))[:300], turnos=ev.get("num_turns"), total=round(ag - s.turno_t, 1), pensa=round(s.pensa, 1), age=round(s.age, 1)); s.situa()


class Fotos:
    """Cópia única das câmeras, atualizada só enquanto alguém olha a tela."""
    def __init__(f): f.i, f.est, f.olhou = {}, {"vivo": False}, 0.; threading.Thread(target=f.laco, daemon=True).start()

    def laco(f):
        while True:
            if time.time() - f.olhou > 5: time.sleep(.3); continue
            try: f.est = json.loads(robo("_estado", espera=6)); f.i.update({k: base64.b64decode(v) for k, v in json.loads(robo("_foto", espera=8)).items()})
            except Exception as x: f.est = {"vivo": False, "erro": str(x)[:120]}
            if a.fora and not f.est.get("real"):
                for c in ("fora", "head_panoramica"):
                    try: f.i[c] = urllib.request.urlopen(f"{a.fora}{c}/1", timeout=3).read()
                    except Exception: pass
            time.sleep(.35)


class Web(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *_): pass

    def manda(self, corpo, tipo="application/json", cod=200):
        corpo = corpo if isinstance(corpo, bytes) else json.dumps(corpo, ensure_ascii=False).encode(); self.send_response(cod); self.send_header("Content-Type", tipo); self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(corpo))); self.end_headers(); self.wfile.write(corpo)

    def do_GET(self):
        c, _, q = self.path.partition("?")
        try:
            if c == "/": return self.manda(pagina(), "text/html; charset=utf-8")
            if c == "/estado": F.olhou = time.time(); return self.manda({**F.est, "modelos": MODELOS, "modelo": S.modelo, "esforco": S.esforco, "pasta": str(PASTA)})
            if c.startswith("/cam/"): F.olhou = time.time(); im = F.i.get(c[5:]); return self.manda(im, "image/jpeg") if im else self.manda({}, cod=404)
            if c.startswith("/foto/"): return self.manda((PASTA / Path(c).name).read_bytes(), "image/jpeg")
            if c == "/eventos":
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store"); self.send_header("Connection", "close"); self.end_headers(); r, _, u = (self.headers.get("Last-Event-ID") or "").partition("-"); n = int(u) + 1 if r == VEZ else 0      # programa reiniciado: a página recomeça do zero
                while True:
                    with S.cond:
                        if n >= len(S.ev): S.cond.wait(10)
                        novos = S.ev[n:]
                    self.wfile.write(b": .\n\n" if not novos else "".join(f"id: {VEZ}-{e['n']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n" for e in novos).encode()); self.wfile.flush(); n += len(novos)
        except (BrokenPipeError, ConnectionResetError): return
        except OSError: pass
        self.manda({}, cod=404)

    def do_POST(self):
        if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"): return self.manda({}, cod=403)      # outra página aberta no navegador não manda no robô
        e = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"); c = self.path
        if c == "/chat" and str(e.get("texto", "")).strip(): S.manda(e["texto"].strip())
        elif c == "/parar": S.para()
        elif c == "/descansa":
            if S.ocupado: return self.manda({"erro": "ele está trabalhando: espere ou aperte Parar"}, cod=409)
            if S.libera():
                S.poe("aviso", texto="Indo para a posição de descanso…"); robo("_segue", espera=5)
                try: r = robo("descansar", espera=60)
                except Exception as x: r = f"não deu: {x}"
                S.poe("aviso", texto=str(r if isinstance(r, str) else r[0].get("text", "")).split(". ")[0][:200])
        elif c == "/modelo" and e.get("modelo") in MODELOS and e.get("esforco") in ("low", "medium", "high"):
            with S.trava:
                if S.ocupado: return self.manda({"erro": "espere ele terminar ou aperte Parar"}, cod=409)
                S.fecha(); S.modelo, S.esforco = e["modelo"], e["esforco"]; S.poe("aviso", texto=f"Agora é o {MODELOS[S.modelo]}, esforço {S.esforco}. A conversa continua."); S.situa()
        elif c in ("/conversa", "/cena"):
            if S.ocupado: S.para()
            with S.trava:
                if c == "/cena": robo("_cena", espera=5); S.poe("aviso", texto="Cena nova: a nota da anterior aparece em cima, e os objetos mudam de lugar.")
                S.fecha(); S.limpa(); S.poe("aviso", texto="Conversa nova: ele esqueceu tudo o que veio antes."); S.situa()
        else: return self.manda({"erro": "pedido desconhecido"}, cod=404)
        self.manda({"ok": True})


if __name__ == "__main__":
    a = ap.parse_args(); PASTA = Path(a.pasta or Path.home() / "painel_claude" / time.strftime("%m%d-%H%M%S")); PASTA.mkdir(parents=True, exist_ok=True); sys.path.insert(0, str(AQUI)); S, F = Sessao(), Fotos(); S.situa()
    print(f"tela: http://127.0.0.1:{a.porta}    registro: {PASTA}", flush=True)
    try: ThreadingHTTPServer(("127.0.0.1", a.porta), Web).serve_forever()
    finally: S.fecha()
