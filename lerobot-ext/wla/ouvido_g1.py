"""OUVIDO do G1 (28/10): o microfone interno do robô -> fala em texto -> "Prometheus, ..." vira pergunta.

O painel do robô liga o microfone (voice API 1008 {"mode": 1}); o arranjo de 4 microfones manda PCM 16 kHz mono s16
por multicast UDP 239.168.123.161:5555. Aqui (na PGX, na rede do robô):
  1. detector de voz Silero (VAD): junta um trecho de fala até ~0,8 s de silêncio (no máx. --max-s);
  2. Whisper large-v3-turbo (transformers, GPU) em português;
  3. PALAVRA DE ATIVAÇÃO: só reage ao que começa com (ou contém) "Prometheus" — o Whisper escreve Prometeu,
     Prometeus, Prometius...; "Prometheus" sozinho abre uma janela de --janela-s para a pergunta vir na fala seguinte;
  4. enquanto o robô fala, o ouvido fica SURDO (senão ele se ouve e responde a si mesmo).

    o = Ouvido(ao_ouvir=lambda texto: ..., estado=lambda e: ...)   # estado: "ouvindo", "entendendo", "acordou"
    o.surdo_ate(time.time() + duracao_da_fala)
"""
import re
import socket
import struct
import threading
import time
import unicodedata

import numpy as np

GRUPO, PORTA = "239.168.123.161", 5555
SR = 16000
# Prometheus / Prometeu / Prometeus / Prometius / Prometeo (e não "prometo")
ATIVA = re.compile(r"\b(prom[ei]th?(eus|eu|ius|eo|eos|ios|iu|euz))\b[\s,.!?:;-]*", re.IGNORECASE)


def _sem_acento(t):
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


# 28/10: o Whisper em português ouve "Prometheus" como "O meteoro", "Prometeu"... — além do prompt, aceita o que
# SOA parecido nas 3 primeiras palavras (distância de edição sobre as letras juntas)
ALVO = "prometheus"


def _distancia(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        ant, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            ant, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, ant + (ca != cb))
    return d[-1]


# o que o Whisper já escreveu no lugar de "Prometheus" (log de 28/10), só no COMEÇO da frase
APELIDOS = re.compile(r"^\W*((o|ô|oi|ei|bom|bem)[\s,]+)?(o\s+)?(meteoro|prometeo|promete\s+os|prometi\s+us|pro\s+meteus|"
                      r"metheus|meteus|matheus|mateus)\b[\s,.!?:;-]*", re.IGNORECASE)
INTERJ = {"o", "oi", "ei", "hey", "ola", "e"}


def acha_ativacao(texto):
    """(início, fim) do "Prometheus" no texto, ou None. 1) o nome (regex); 2) apelidos que o Whisper já escreveu, no
    começo; 3) o que SOA parecido (distância <= 3) na 1ª palavra (ou na 2ª, depois de "oi"/"ô") — "prometo" no meio
    da frase não ativa."""
    t = _sem_acento(texto)
    m = ATIVA.search(t)
    if m:
        return m.start(), m.end()
    m = APELIDOS.search(t)
    if m:
        return m.start(), m.end()
    pals = list(re.finditer(r"[a-zA-Z]+", t))[:3]
    ini = 1 if pals and pals[0].group().lower() in INTERJ else 0
    for j in range(ini, min(ini + 2, len(pals))):   # 1 ou 2 palavras juntas a partir do começo
        junto = "".join(p.group().lower() for p in pals[ini:j + 1]).replace("h", "")
        if 7 <= len(junto) <= 12 and min(_distancia(junto, "prometeus"), _distancia(junto, "prometeu")) <= 2:
            fim = pals[j].end()
            while fim < len(t) and t[fim] in " ,.!?:;-":
                fim += 1
            return pals[0].start(), fim
    return None


# o que o Whisper inventa em cima de ruído (silêncio, ventilador)
INVENTADAS = {"obrigado", "muito obrigado", "obrigada", "e ai", "tchau", "legendas pela comunidade amara.org",
              "inscreva-se no canal", "valeu"}


def inventada(texto):
    t = _sem_acento(texto).lower().strip(" .,!?")
    if t in INVENTADAS or all(p.strip(" .,!?") in INVENTADAS for p in re.split(r"[.!?]", t) if p.strip(" .,!?")):
        return True
    frases = [p.strip(" ,") for p in re.split(r"[.!?,]", t) if p.strip(" ,")]
    if len(frases) >= 3 and len(set(frases)) == 1:   # 02/12: "Amém. Amém. Amém." (3 palavras) passava como fala
        return True
    pal = t.split()
    if len(pal) >= 6 and len(set(pal)) <= len(pal) / 3:   # "e ai e ai e ai ..." / "que é que é que é"
        return True
    # 10/11: o Whisper "alucina" com o zumbido dos motores: "Aaaaaaa...", "Rrrrrr...", "BRASILEILEILEILEI..."
    if re.search(r"(.)\1{7,}", t) or re.search(r"(\w{2,4})\1{5,}", t):
        return True
    pal = re.findall(r"\w+", t)
    return len(pal) >= 4 and max(pal.count(w) for w in set(pal)) >= max(4, len(pal) * 0.6)   # "prometheus, prometheus, ..."


class FiltroTons:
    """10/11: tira os TONS CONSTANTES do áudio (ventilador/motores do G1 em pé: ~342 Hz o tempo todo e assobios de
    ~580-740 Hz quando as pernas corrigem o equilíbrio). Esse zumbido cai na faixa da voz: o detector de fala achava que
    era alguém falando e o Whisper inventava texto. A cada ~2 s mede o espectro médio dos últimos ~3 s; um pico que
    aparece em DUAS medições seguidas (a voz muda, o motor não) entre 150 e 2000 Hz ganha um filtro rejeita-faixa
    estreito (Q 10). Até 8 tons."""

    def __init__(self, sr=SR, max_tons=8, q=10.0):
        import collections
        self.sr, self.max_tons, self.q = sr, max_tons, q
        self.hist = collections.deque(maxlen=int(3 * sr / 512))
        self.sos = self.zi = None
        self.n, self.cand_ant, self.tons = 0, [], []

    def aplica(self, x):
        xf = x.astype(np.float64)
        self.hist.append(xf)
        self.n += len(x)
        if self.n >= 2 * self.sr:
            self.n = 0
            try:
                self._recalcula()
            except Exception:  # noqa: BLE001
                pass
        if self.sos is None:
            return x
        from scipy.signal import sosfilt
        y, self.zi = sosfilt(self.sos, xf, zi=self.zi)
        return np.clip(y, -32768, 32767).astype(np.int16)

    def _recalcula(self):
        from scipy.signal import iirnotch, sosfilt_zi, tf2sos, welch
        a = np.concatenate(self.hist)
        f, P = welch(a, fs=self.sr, nperseg=2048)
        banda = (f >= 150) & (f <= 2000)
        med = float(np.median(P[banda])) + 1e-9
        idx = [i for i in np.nonzero(banda)[0][1:-1] if P[i] > 12 * med and P[i] >= P[i - 1] and P[i] >= P[i + 1]]
        cand = []
        for i in sorted(idx, key=lambda i: -P[i]):
            if all(abs(f[i] - c) > 25 for c in cand):
                cand.append(float(f[i]))
        persist = [c for c in cand if any(abs(c - d) < 10 for d in self.cand_ant)][:self.max_tons]
        self.cand_ant = cand
        if sorted(round(t) for t in persist) == sorted(round(t) for t in self.tons):
            return
        self.tons = persist
        if not persist:
            self.sos = self.zi = None
            return
        self.sos = np.concatenate([tf2sos(*iirnotch(t, self.q, fs=self.sr)) for t in persist])
        self.zi = sosfilt_zi(self.sos) * 0.0


class Ouvido:
    def __init__(self, ao_ouvir, estado=None, ip_local="192.168.123.165", modelo="openai/whisper-large-v3-turbo",
                 janela_s=8.0, max_s=8.0, silencio_s=0.7, gpu_lock=None, log=print):
        self.ao_ouvir, self.estado, self.log = ao_ouvir, estado or (lambda e: None), log
        self.ip_local, self.modelo_nome = ip_local, modelo
        self.janela_s, self.max_s, self.silencio_s = janela_s, max_s, silencio_s
        self.gpu_lock = gpu_lock or threading.Lock()
        self._surdo = 0.0
        self._acordado_ate = 0.0
        self.ligado = True
        self._transcrevendo = False
        # 11/11: CONVERSA — depois de uma pergunta com "Prometheus", fica acordado por conversa_s (contados do fim da
        # resposta dele): dá para continuar a conversa sem repetir o nome, como com uma pessoa. "Tchau"/"obrigado" fecha.
        self.conversa_s = 20.0
        # 25/11: a conversa sem o nome se REALIMENTAVA (cada resposta reabria a janela, e o ruído transcrito virava
        # pergunta -> respondia a qualquer som). Agora: no máximo max_seguidas falas sem o nome depois de um
        # 'Prometheus', e cada uma precisa ter >= 3 palavras; depois disso, só com o nome de novo.
        self.max_seguidas, self._seguidas = 2, 0
        self.exige_nome = True   # 10/11: False = responde a QUALQUER fala (sem precisar dizer "Prometheus")
        self.ultimo = {"t": 0.0, "texto": "", "ativou": False}
        self.pacotes = 0
        self.nivel_ruido = 300.0
        self._asr = None
        self._prompt = None
        threading.Thread(target=self._carrega, daemon=True, name="whisper").start()
        threading.Thread(target=self._laco, daemon=True, name="ouvido").start()

    # ── controle ──
    def surdo_ate(self, t):
        self._surdo = max(self._surdo, t)
        if self._acordado_ate > 0:   # em conversa: a janela conta do FIM da fala dele
            self._acordado_ate = max(self._acordado_ate, t + self.conversa_s)

    def pronto(self):
        return self._asr is not None

    def _carrega(self):
        import torch
        from transformers import pipeline
        t0 = time.time()
        self._asr = pipeline("automatic-speech-recognition", model=self.modelo_nome, dtype=torch.float16,
                             device="cuda:0")
        # contexto antes da fala: o Whisper passa a preferir a palavra "Prometheus" (em vez de "O meteoro")
        # 28/10: SÓ o nome — com frases de exemplo no prompt, o Whisper repetia as frases em cima do ruído
        self._prompt = torch.tensor(self._asr.tokenizer.get_prompt_ids("Prometheus."), device="cuda:0")
        self.log(f"🎤 Whisper pronto ({self.modelo_nome}, {time.time() - t0:.0f} s)")

    # ── áudio ──
    def _socket(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("", PORTA))
        s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                     struct.pack("4s4s", socket.inet_aton(GRUPO), socket.inet_aton(self.ip_local)))
        s.settimeout(1.0)
        return s

    def _laco(self):
        while True:
            try:
                self._escuta(self._socket())
            except Exception as e:  # noqa: BLE001
                self.log(f"🎤 ouvido caiu ({e}); tentando de novo em 3 s")
                time.sleep(3)

    def _escuta(self, s):
        """28/10: SILERO VAD (rede de detecção de voz) em blocos de 512 amostras = 1 pacote do microfone do G1. O
        detector por energia não fechava o trecho (o ruído do ventilador varia) e gravava até o limite."""
        import collections

        import torch
        from silero_vad import VADIterator, load_silero_vad
        torch.set_num_threads(1)
        vad = VADIterator(load_silero_vad(), sampling_rate=SR, threshold=0.5, min_silence_duration_ms=int(
            self.silencio_s * 1000), speech_pad_ms=150)
        antes = collections.deque(maxlen=20)   # ~0,6 s antes do início (o começo do "Prometheus")
        self.filtro = FiltroTons()             # 10/11: tira o zumbido dos motores antes do detector e do Whisper
        fala, falando = [], False
        while True:
            try:
                d, _ = s.recvfrom(65536)
            except socket.timeout:
                continue
            self.pacotes += 1
            if not self.ligado:                    # 16/11: DESLIGADO = nada de processamento (nem o filtro)
                if falando:
                    self.estado("parado")
                fala, falando = [], False
                antes.clear()
                continue
            x = self.filtro.aplica(np.frombuffer(d, dtype=np.int16))
            if time.time() < self._surdo:
                if falando:
                    self.estado("parado")
                fala, falando = [], False
                antes.clear()
                vad.reset_states()
                continue
            ev = None
            for i in range(0, len(x) - 511, 512):
                # o microfone chega BAIXO: 4x só para o detector (o ventilador fica em ~0,2 de confiança, voz > 0,5)
                e = vad(torch.from_numpy(np.clip(x[i:i + 512].astype(np.float32) * (4.0 / 32768.0), -1.0, 1.0)))
                ev = e or ev
            if not falando:
                antes.append(x)
                if ev and "start" in ev:
                    falando, fala = True, list(antes)
                    self.estado("ouvindo")
                continue
            fala.append(x)
            total = sum(len(f) for f in fala) / SR
            if (ev and "end" in ev) or total >= self.max_s:
                falando = False
                antes.clear()
                vad.reset_states()
                audio = np.concatenate(fala).astype(np.float32) / 32768.0
                fala = []
                # 16/11: UMA transcrição por vez — o ruído dos motores dispara o detector sem parar e as transcrições
                # enfileiravam (continuavam saindo depois de desligar o ouvido); trecho novo com uma em andamento: descarta
                if total >= 0.5 and not self._transcrevendo:
                    self._transcrevendo = True
                    threading.Thread(target=self._entende, args=(audio,), daemon=True).start()
                else:
                    self.estado("parado")

    def _guarda(self, audio):
        """Os últimos 10 trechos em ~/ouvido_trechos/*.wav (para ouvir o que o microfone pegou)."""
        try:
            import wave
            from pathlib import Path
            pasta = Path.home() / "ouvido_trechos"
            pasta.mkdir(exist_ok=True)
            w = wave.open(str(pasta / time.strftime("%H%M%S.wav")), "wb")
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
            w.close()
            for velho in sorted(pasta.glob("*.wav"))[:-10]:
                velho.unlink()
        except Exception:  # noqa: BLE001
            pass

    # ── fala -> texto -> ativação ──
    def _entende(self, audio):
        try:
            self._entende_(audio)
        finally:
            self._transcrevendo = False

    def _confirma_nome(self, audio):
        """02/12: transcreve de novo SEM o prompt; True se o "Prometheus" (ou o que soa parecido) aparece também."""
        kw = {"language": "portuguese", "task": "transcribe"}
        with self.gpu_lock:
            r = self._asr({"raw": audio, "sampling_rate": SR}, generate_kwargs=kw)
        cru = (r.get("text") or "").strip()
        ok = acha_ativacao(cru) is not None or bool(re.search(r"prome|meteu|metheu|meteo", _sem_acento(cru), re.I))
        if not ok:
            self.log(f"🎤 sem o prompt ouvi: {cru[:60]}")
        return ok

    def _entende_(self, audio):
        if self._asr is None or not self.ligado:
            self.estado("parado")
            return
        self.estado("entendendo")
        t0 = time.time()
        self._guarda(audio)
        pico = float(np.abs(audio).max()) or 1.0
        audio = audio * min(0.9 / pico, 20.0)   # normaliza o volume (o microfone chega baixo)
        kw = {"language": "portuguese", "task": "transcribe"}
        if self._prompt is not None:
            kw["prompt_ids"] = self._prompt
        with self.gpu_lock:
            r = self._asr({"raw": audio, "sampling_rate": SR}, generate_kwargs=kw)
        texto = (r.get("text") or "").strip()
        if not self.ligado:                         # 16/11: desligaram enquanto transcrevia: não responde
            self.estado("parado")
            return
        # 28/10: siglas que o Whisper escreve do jeito que ouve
        texto = re.sub(r"\b(L[- ]?Card|L[- ]?Cad|Elcad|Éle ?cad[ei]?)\b", "LCAD", texto, flags=re.IGNORECASE)
        texto = re.sub(r"\b(U ?fes|Ufez)\b", "UFES", texto, flags=re.IGNORECASE)
        # o Whisper às vezes devolve o próprio prompt ("Prometheus.") quando só tem ruído: isso NÃO é ativação
        if _sem_acento(texto).lower().strip(" .,!?") in ("prometheus", ""):
            self.log("🎤 (só o nome do prompt, ignorado)")
            self.estado("parado")
            return
        ms = (time.time() - t0) * 1000
        if not texto or len(_sem_acento(texto).strip(" .,!?")) < 2 or inventada(texto):
            if texto:
                self.log(f"🎤 (ruído, ignorado) {texto[:60]}")
            self.estado("parado")
            return
        m = acha_ativacao(texto)
        if m and self.exige_nome and self._prompt is not None and not self._confirma_nome(audio):
            # 02/12: com o prompt "Prometheus." o Whisper PÕE o nome na frente de qualquer conversa de fundo
            # ("Prometheus, até o Breno apareceu ontem") -> respondia a tudo. O nome só vale se a transcrição
            # SEM o prompt também o ouvir (o que soa parecido conta).
            self.ultimo = {"t": time.time(), "texto": texto, "ativou": False}
            self.log(f"🎤 (nome só com o prompt, ignorado) {texto}")
            self._seguidas = self.max_seguidas      # e não abre/estica a janela de conversa
            self.estado("parado")
            return
        agora = time.time()
        if m:
            self._seguidas = 0
            pergunta = (texto[:m[0]] + " " + texto[m[1]:]).strip(" ,.!?;:-")
            pergunta = ATIVA.sub(" ", _sem_acento(pergunta)) if ATIVA.search(_sem_acento(pergunta)) else pergunta
            pergunta = re.sub(r"\s+", " ", pergunta).strip(" ,.!?;:-")
        elif not self.exige_nome or (agora < self._acordado_ate and self._seguidas < self.max_seguidas
                                     and len(_sem_acento(texto).split()) >= 3):
            pergunta = texto
            self._seguidas += 1
        else:
            self.ultimo = {"t": agora, "texto": texto, "ativou": False}
            self.log(f"🎤 (sem 'Prometheus', ignorado, {ms:.0f} ms) {texto}")
            self.estado("parado")
            return
        self.ultimo = {"t": agora, "texto": texto, "ativou": True}
        if not pergunta:
            self._acordado_ate = agora + self.janela_s
            self.log(f"🎤 'Prometheus' — esperando a pergunta ({self.janela_s:.0f} s)")
            self.estado("acordou")
            return
        fim = re.match(r"^\W*(tchau|at[eé] (logo|mais)|obrigad[oa]|valeu|[eé] s[oó] isso|pode (ir|descansar))\b",
                       _sem_acento(pergunta).lower())
        acabou = fim or (not m and self._seguidas >= self.max_seguidas)   # 25/11: a conversa sem nome tem limite
        self._acordado_ate = 0.0 if acabou else agora + self.conversa_s + 15.0   # +15: o tempo de ele pensar e falar
        self.log(f"🎤 ({ms:.0f} ms) {texto}")
        self.ao_ouvir(pergunta)
