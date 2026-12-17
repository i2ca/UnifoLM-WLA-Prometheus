#!/usr/bin/env python
"""AGENTE DO ER-1 (15/11/2026): o Prometheus decide olhando a CENA e o MAPA, uma ação de cada vez — sem plano fixo,
sem roteiro, sem contexto comprido.

    pessoa fala -> [estado = cena + mapa + mão] -> ER-1 v3 escolhe UMA ferramenta -> executa -> o resultado entra
    no estado -> decide de novo ... até responder, terminar ou pedir ajuda.

O que muda em relação à cabine antiga (cabine_er1.py, 27/10–13/11):
  * pergunta x comando x conversa: quem decide é o ER-1 (formato de ferramentas do v3), não uma lista de regex.
    "Você consegue ver a caneca?" -> localizar + responde; "marca a caneca no mapa" -> localizar (marca);
    "vai para a mesa do café" -> ir_ate; "faz um café" -> vai fazendo, passo a passo.
  * o estado vem da CENA (caixas do ER-1: caneca, X, coador -> "caneca embaixo do coador") e do MAPA (lugares
    anotados no Studio com distância e direção a partir do robô), não de uma contagem de passos.
  * a fala é curta e nasce do que aconteceu ("Achei a caneca, está na mesa, à direita do coador"), escrita pelo
    ER-1 original; nada de "plano: A → B — confirme".
  * as travas continuam: mexer os braços ou andar só com o robô LIBERADO no app; PARAR e o botão de pânico sempre.

O mundo é trocável (Corpo): CorpoReal (cabine do robô, Studio e objetos_sala na PGX) ou o simulado de
testa_agente_er1.py (fotos reais da mesa, para testar na Athena com o robô desligado).
"""
import difflib
import json
import math
import random
import re
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "er1" / "v3"))
from comum_v3 import CABECALHO, PASSOS, VERIFICA, le_acao  # noqa: E402

MAX_ACOES = 16          # por pedido (um café inteiro cabe; um loop não)


def sem_acento(t):
    return "".join(c for c in unicodedata.normalize("NFD", (t or "").lower()) if unicodedata.category(c) != "Mn")


def com_artigo(lugar):
    """'mesa do café' -> 'a mesa do café'; 'centro da sala' -> 'o centro da sala'."""
    p = sem_acento(lugar).split()[0] if lugar.strip() else ""
    return ("a " if p.endswith("a") or p in ("cozinha", "porta", "sala", "mesa", "bancada") else "o ") + lugar


def br(x, casas=1):
    return f"{x:.{casas}f}".replace(".", ",")


# ── ER-1 (er1_pergunta.py) ───────────────────────────────────────────────────────────────────────────────────────
class ER1:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def pergunta(self, q, ref=None, livre=True, lora=False, max_tok=120, timeout=90):
        """ref = {"img": caminho no servidor} | {"cam": nome da câmera} | None (só texto)."""
        p = {"q": q, "livre": int(livre), "lora": int(lora), "max": max_tok, "cam": ""}
        if ref:
            p.update({k: v for k, v in ref.items() if k in ("img", "cam")})
        r = json.loads(urllib.request.urlopen(f"{self.url}/pergunta?" + urllib.parse.urlencode(p), timeout=timeout).read())
        if r.get("erro"):
            raise RuntimeError(r["erro"])
        return (r.get("cru") or r.get("resposta") or "").strip(), r.get("ms") or 0


# ── CENA: caixas do ER-1 -> relações da mesa ─────────────────────────────────────────────────────────────────────
CAIXA = 'Locate the {} in the image. Output its bounding box as JSON: {{"bbox_2d": [x1, y1, x2, y2]}}.'
NOMES_EN = {"caneca": "white mug", "caneca branca": "white mug", "x": "black X mark on the table",
            "coador": "coffee dripper on its stand", "chaleira": "electric kettle", "pote": "brown coffee jar",
            "pote de café": "brown coffee jar", "maçã": "apple", "copo": "cup", "garrafa": "bottle"}


def caixa(er1, ref, nome_en):
    """-> (x1, y1, x2, y2) em 0..1000, ou None. Um ponto [x, y] vira uma caixa pequena."""
    try:
        txt, _ = er1.pergunta(CAIXA.format(nome_en), ref, livre=True, lora=False, max_tok=60, timeout=60)
    except Exception:  # noqa: BLE001
        return None
    nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", txt.split("bbox_2d", 1)[-1])]
    if len(nums) >= 4:
        x1, y1, x2, y2 = nums[:4]
    elif len(nums) >= 2:
        x1, y1, x2, y2 = nums[0] - 20, nums[1] - 20, nums[0] + 20, nums[1] + 20
    else:
        return None
    if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
        return None
    return x1, y1, x2, y2


def centro(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def lado_txt(cx):
    return "à esquerda" if cx < 380 else "à direita" if cx > 620 else "no meio"


class Cena:
    """O que a câmera da MESA mostra, em palavras: onde está a caneca em relação ao coador e ao X.
    Lições dos testes de 15/11 (fotos fora do treino): o sim/não do ER-1 erra muito ("a caneca está embaixo do
    coador?" -> sim em quase tudo); as CAIXAS acertam a caneca e o coador. O X some quando a caneca está em cima
    dele -> guardamos onde o X foi visto (memória da cena). O cone bege do coador às vezes é chamado de caneca ->
    caixa da caneca igual à do coador = não vi a caneca."""

    def __init__(self):
        self.x_mem = None      # centro do X visto antes (some quando a caneca o cobre)
        self.ultima = None

    def esquece(self):
        self.x_mem = None

    def analisa(self, er1, ref):
        cn, xx, co = (caixa(er1, ref, NOMES_EN[k]) for k in ("caneca", "x", "coador"))
        if cn and co and iou(cn, co) > 0.45:
            cn = None
        if xx and centro(xx)[1] > 550 and not (cn and iou(cn, xx) > 0.3):
            c = centro(xx)
            if self.x_mem is None or math.dist(c, self.x_mem) < 140:
                self.x_mem = c
        X = self.x_mem
        if xx and not (self.x_mem and math.dist(centro(xx), self.x_mem) < 140):
            xx = None                      # caixa do X implausível (fora da mesa perto do robô): não desenha
        if cn is None:
            caneca, rel = "não vejo a caneca na mesa", None
        else:
            cx, cy = centro(cn)
            if co and abs(cx - centro(co)[0]) < 95 and cn[1] > centro(co)[1] - 10:
                rel = "coador"
                caneca = "caneca embaixo do coador"
            elif X and cn[0] - 35 <= X[0] <= cn[2] + 35 and cn[1] - 35 <= X[1] <= cn[3] + 35:
                rel = "X"
                caneca = "caneca em cima do X"
            else:
                rel = "mesa"
                caneca = f"caneca na mesa, {lado_txt(cx)}" + (", perto do coador" if co and math.dist((cx, cy), centro(co)) < 260 else "")
        self.ultima = {"caneca": caneca, "rel": rel, "caixas": {"caneca": cn, "x": xx, "coador": co}, "x_mem": X}
        return self.ultima


# ── MAPA: lugares anotados (Studio) com distância e direção ──────────────────────────────────────────────────────
class Mapa:
    """dados = o /objetos.json do objetos_sala.py: {"robo": {x, y, yaw}, "objetos": [{nome, fixo, dist_m, ang_graus}]}"""

    def __init__(self, dados):
        self.d = dados or {}
        self.lugares = [o for o in self.d.get("objetos") or [] if o.get("fixo")]
        self.objetos = [o for o in self.d.get("objetos") or [] if not o.get("fixo") and "dist_m" in o]

    @staticmethod
    def direcao(ang):
        if ang is None:
            return ""
        return "à frente" if abs(ang) < 15 else (f"{abs(ang):.0f}° à esquerda" if ang > 0 else f"{abs(ang):.0f}° à direita")

    def onde_estou(self):
        perto = [g for g in self.lugares if g.get("dist_m") is not None and g["dist_m"] < 0.8]
        if perto:
            return min(perto, key=lambda g: g["dist_m"])["nome"].lower()
        if not self.lugares:
            return "sala"
        g = min(self.lugares, key=lambda g: g.get("dist_m", 99))
        return f"sala, a {br(g.get('dist_m', 0))} m de {g['nome'].lower()}"

    def texto(self):
        partes = []
        for g in self.lugares:
            if g.get("dist_m") is None:
                continue
            if g["dist_m"] < 0.8:
                partes.append(f"{g['nome'].lower()} (estou aqui)")
            else:
                partes.append(f"{g['nome'].lower()} a {br(g['dist_m'])} m, {self.direcao(g.get('ang_graus'))}")
        t = ("lugares do mapa: " + ", ".join(partes)) if partes else ""
        if self.objetos:
            t += ("; " if t else "") + "marcados no mapa: " + ", ".join(
                f"{o.get('pt') or o['nome']} a {br(o['dist_m'])} m" for o in self.objetos[:5])
        return t

    def acha(self, nome):
        """'mesa do café' -> o lugar anotado (aproximado: 'mesa de café', 'cozinha do café'...)."""
        n = sem_acento(nome)
        nomes = {sem_acento(g["nome"]): g for g in self.lugares}
        if n in nomes:
            return nomes[n]
        for k, g in nomes.items():
            if k in n or n in k:
                return g
        perto = difflib.get_close_matches(n, list(nomes), n=1, cutoff=0.6)
        return nomes[perto[0]] if perto else None


# ── INTENÇÃO: pergunta x comando x conversa x parar (ER-1 original, só texto) ───────────────────────────────────
class Intencao:
    """15/11: o v3 sozinho transformou "Você consegue ver a caneca?" em "vou pegar a caneca". Antes de qualquer ação,
    o ER-1 original lê a fala e diz o TIPO e, se for comando, as AÇÕES que a pessoa pediu (na ordem dela). Pergunta
    nunca mexe o robô."""

    EXEMPLOS = [
        ("Você está vendo a chaleira?", "pergunta", []),
        ("Onde fica o centro da sala?", "pergunta", []),
        ("Você consegue pegar a caneca?", "pergunta", ["passo(1)"]),     # capacidade: responde e OFERECE
        ("A caneca está no X?", "pergunta", []),
        ("Quem te criou?", "conversa", []),
        ("Boa tarde!", "conversa", []),
        ("Para agora!", "parar", []),
        ("Vai até o centro da sala e procura a chaleira.", "comando", ["ir_ate(centro da sala)", "localizar(chaleira)"]),
        ("Acha o pote de café.", "comando", ["localizar(pote de café)"]),
        ("Marca a maçã no mapa.", "comando", ["localizar(maçã)"]),
        ("Pega a caneca e coloca no X.", "comando", ["passo(1)", "passo(3)"]),
        ("Pode ligar a chaleira pra mim?", "comando", ["passo(6)"]),           # pedido educado = comando
        ("Você pode ir até o centro da sala?", "comando", ["ir_ate(centro da sala)"]),
        ("Me faz um café?", "comando", ["cafe"]),
    ]

    def __init__(self, er1):
        self.er1 = er1

    def prompt(self, fala, lugares):
        passos = "; ".join(f"{n} {p[0]}" for n, p in PASSOS.items())
        ex = "\n".join(f'Fala: "{f}"\n' + json.dumps({"tipo": t, "acoes": a}, ensure_ascii=False)
                       for f, t, a in self.EXEMPLOS)
        return ("Classifique a fala dita a um robô. tipo: pergunta (quer saber algo; o robô só responde), comando "
                "(quer que o robô FAÇA algo, inclusive pedido educado como 'pode ...pra mim?'), conversa ou parar. "
                "Liste as ações na ordem pedida: ir_ate(lugar), localizar(objeto), passo(n), cafe (fazer café "
                "inteiro). Numa pergunta 'você consegue/sabe fazer X?', liste X (o robô só oferece).\n"
                f"Lugares: {', '.join(lugares) or 'nenhum'}. Passos: {passos}.\n"
                "Responda só com o JSON.\n\n" + ex + f'\nFala: "{fala}"\n')

    @staticmethod
    def le(cru):
        m = re.search(r"\{.*\}", cru, re.S)
        d = {}
        if m:
            try:
                d = json.loads(m.group(0))
            except json.JSONDecodeError:
                d = {}
        tipo = d.get("tipo") if d.get("tipo") in ("pergunta", "comando", "conversa", "parar") else "conversa"
        acoes = [str(a).strip() for a in (d.get("acoes") or []) if str(a).strip()] if tipo in ("comando", "pergunta") else []
        if tipo == "comando" and any(a.lower().startswith("parar") for a in acoes):
            tipo, acoes = "parar", []
        return {"tipo": tipo, "acoes": acoes}

    @staticmethod
    def acao(a):
        """'ir_ate(mesa do Café)' -> ("ir_ate", "mesa do Café"); 'passo(2)' -> ("passo", 2); 'cafe' -> ("cafe", None)."""
        m = re.match(r"\s*([a-z_]+)\s*(?:\((.*)\))?\s*$", a, re.I)
        if not m:
            return None, None
        f, arg = m.group(1).lower(), (m.group(2) or "").strip().strip("'\"")
        if f == "passo":
            n = re.findall(r"\d+", arg)
            return ("passo", int(n[0])) if n else (None, None)
        if f in ("cafe", "café"):
            return "cafe", None
        if f in ("ir_ate", "localizar"):
            return f, arg
        return None, None

    def classifica(self, fala, lugares):
        if PARA.match(fala):
            return {"tipo": "parar", "acoes": [], "ms": 0}
        cru, ms = self.er1.pergunta(self.prompt(fala, lugares), None, livre=True, lora=False, max_tok=70, timeout=40)
        d = self.le(cru)
        d["ms"], d["cru"] = ms, cru
        return d


# ── CORPO: o que o agente usa do mundo (o real e o simulado têm a mesma cara) ────────────────────────────────────
class Corpo:
    def mapa(self):                    # -> Mapa
        raise NotImplementedError

    def ref_mesa(self):                # câmera que vê a mesa de perto (análise da cena)
        raise NotImplementedError

    def ref_sala(self):                # câmera de reconhecimento (panorâmica)
        raise NotImplementedError

    def pode_mexer(self):              # robô LIBERADO no app? (motivo se não)
        return None

    def mao(self):                     # "livre" | "caneca" | ... (tato/crença)
        return "livre"

    def sabe(self, n):                 # o WLA carregado aprendeu este passo? (os outros: pede ajuda)
        return True

    def ir_ate(self, lugar, cancela):  # -> (ok, texto)
        raise NotImplementedError

    def passo(self, n, cancela):       # -> (ok, texto)
        raise NotImplementedError

    def olhar(self, lado, cancela):
        return False, "ainda não sei girar a cintura sozinho"

    def marca(self, objeto_pt, objeto_en):   # localizar no mundo (marca no mapa) -> (ok, texto) | None
        return None

    def parar(self):
        pass


# ── AGENTE ───────────────────────────────────────────────────────────────────────────────────────────────────────
PARA = re.compile(r"^\W*(para|pare|parar|stop|chega|espera|cancela)\b", re.I)
VOZ_ACAO = {   # o que ele diz ao COMEÇAR uma ação longa (curto, variado; nada de "etapa 1/3")
    "ir_ate": ["Beleza, vou até {lugar}.", "Indo para {lugar}.", "Certo, já vou para {lugar}."],
    "passo": ["Vou {passo}.", "Agora vou {passo}.", "Deixa comigo: vou {passo}."],
}
# 02/12: o resultado de um passo vira frase FIXA (o ER-1 reescrevia "peguei a caneca" como "a caneca já está no coador")
FEITO = {1: "peguei a caneca branca", 2: "coloquei a caneca embaixo do coador", 3: "coloquei a caneca no X",
         4: "peguei a caneca de baixo do coador", 5: "abri o pote de café", 6: "liguei a chaleira",
         7: "peguei a chaleira pela alça", 8: "derramei a água no coador", 9: "coloquei a chaleira de volta na base",
         10: "fechei o pote de café"}
# 02/12: "pegar e colocar no coador" saía passo(1), passo(2), passo(8): um passo só entra no plano se a fala cita o objeto
CITA = {5: r"\bp[oó]\b|pote|caf[eé]", 10: r"\bp[oó]\b|pote|caf[eé]", 6: r"chaleira|[aá]gua|caf[eé]",
        7: r"chaleira|[aá]gua|caf[eé]", 8: r"[aá]gua|chaleira|derram|despej|caf[eé]", 9: r"chaleira|caf[eé]"}


class Agente:
    """avisa(tipo, texto, **extra): tipo = "fala" (o robô fala), "pensa" (o que ele entendeu/decidiu, discreto),
    "acao" (o que está fazendo), "cena" (o que viu), "sistema".
    saber(fala) -> texto curto do que ele sabe sobre o assunto (memória da cabine), opcional.
    status() -> estado do corpo em palavras (bateria, temperatura...), opcional."""

    IDENTIDADE = ("Sou o Prometheus, um robô humanoide Unitree G1 do LCAD, o Laboratório de Computação de Alto "
                  "Desempenho da UFES. Tenho duas mãos de três dedos com tato e estou aprendendo a fazer café.")
    SIM = re.compile(r"^\W*(sim|pode|quero|claro|faz|faça|isso|beleza|bora|vai|por favor|ok|uhum|aham)\b", re.I)
    # 02/12: "tenta novamnete pfvr" (erro de digitação) caía em conversa; aceita nov*/nvam* e "tenta aí", "tenta pfvr"
    RETENTA = re.compile(r"\b(tent\w*|fa[zcç]\w*)\s+(de\s+)?(nov\w*|nvam\w*|outra vez|mais uma vez)"
                         r"|\btent\w*\W*(a[ií]|l[aá])?\W*(pfvr|pf|por favor|vai)?\W*$"
                         r"|\b(de novo|outra vez|mais uma vez|repet\w*)\b", re.I)
    PRONTO = re.compile(r"\b(pronto|coloquei|feito|terminei|já pus|ja pus|pode continuar|continua|continue)\b", re.I)
    OBJETOS = {"caneca": "caneca", "xícara": "caneca", "copo": "caneca", "chaleira": "chaleira", "pote": "pote de café",
               "coador": "coador", "maçã": "maçã", "maca": "maçã", "x": "x"}

    def __init__(self, er1, corpo, avisa, lora=True, saber=None, status=None):
        self.er1, self.corpo, self.avisa, self.lora = er1, corpo, avisa, lora
        self.saber, self.status = saber, status
        self.intencao = Intencao(er1)
        self.cena = Cena()
        self.cena_suja = True                     # a cena precisa ser olhada de novo (andou, mexeu)
        # o que ele SABE do café (das ações que deram certo e da cena); a cena manda na caneca
        self.crenca = {"chaleira": "desligada", "po": False, "agua": False, "pingou": False, "pote": "fechado"}
        self.oferta, self.pausado = None, None    # "quer que eu faça?" / café parado esperando a pessoa
        self.pedido_cafe = None
        self.ultimo_pedido = None                 # 16/11: as ações do último pedido ("tenta novamente" repete)
        self.cancela = threading.Event()
        self.th = None
        self.historico = []                       # (pessoa, resposta) — continuidade
        self.log = []                             # cada decisão (testes, artigo)
        self._tl = threading.local()

    # ── entrada ──
    def ouve(self, fala):
        fala = (fala or "").strip()
        if not fala:
            return
        if self.ocupado():
            self.cancela.set()                    # fala nova interrompe a anterior
            self.corpo.parar()
            if PARA.match(fala):
                self.avisa("fala", random.choice(["Parei.", "Ok, parei.", "Certo, parei aqui."]))
                self.historico = (self.historico + [(fala, "Parei.")])[-6:]
                return
            self.th.join(timeout=5)
        self.cancela = threading.Event()
        self.th = threading.Thread(target=self._ciclo, args=(fala, self.cancela), daemon=True)
        self.th.start()

    def ocupado(self):
        return self.th is not None and self.th.is_alive()

    def _av(self, tipo, texto, **extra):
        """15/11: depois do PARAR, a thread antiga ainda termina a chamada ao ER-1 em andamento — nada do que ela
        disser (fala, ação) pode sair: no teste ela anunciou o próximo passo depois do "Ok, parei"."""
        c = getattr(self._tl, "c", None)
        if c is not None and c.is_set() and tipo != "sistema":
            return
        self.avisa(tipo, texto, **extra)

    def _ciclo(self, fala, cancela):
        self._tl.c = cancela
        try:
            self._trata(fala, cancela)
        except Exception as e:  # noqa: BLE001
            self._av("sistema", f"erro no agente: {e}")

    # ── fala ──
    def responde(self, fala, fato, rascunho=None, geral=False):
        """A resposta nasce do FATO (o que ele viu/fez/sabe), escrita pelo ER-1 original — curta e natural.
        24/11 geral=True: pergunta sem nada da câmera/mapa/corpo ("quanto é 70 vezes 7?") -> ele responde com o
        próprio conhecimento; a nota da memória (busca por palavras, às vezes sem nada a ver) só entra se ajudar."""
        hist = "".join(f"Pessoa: {p}\nPrometheus: {r}\n" for p, r in self.historico[-3:])
        if geral:
            # 25/11: sem a saída "Isso eu não sei." (com a identidade + uma nota sem nada a ver, ele desistia de
            # Nyquist); o resultado vem PRIMEIRO (a resposta é curta e podia ser cortada antes da conta)
            q = ("Você é o Prometheus, um robô humanoide que também sabe muito de engenharia, matemática, ciências e "
                 "cultura geral. Responda em português do Brasil, em primeira pessoa, de forma curta (até três frases), "
                 "como numa conversa falada. Responda com o seu próprio conhecimento: numa conta ou num problema "
                 "técnico, diga o RESULTADO na primeira frase e depois, em uma frase, o porquê. Só diga que não sabe se "
                 "for algo que ninguém poderia saber.\n"
                 f"Sobre você (só se perguntarem de você): {self.IDENTIDADE}\n"
                 f"Nota da memória (busca por palavras; ignore se não for do mesmo assunto): {fato or 'nenhuma'}\n"
                 f"{hist}Pessoa: {fala}\nPrometheus:")
            try:
                r, _ = self.er1.pergunta(q, None, livre=True, lora=False, max_tok=180, timeout=60)
            except Exception:  # noqa: BLE001
                return "Isso eu não sei."
            r = re.split(r"\n\s*(Pessoa|Nota da memória|Prometheus)\s*:", r)[0].strip().strip('"')
            return self.frase_inteira(r) or "Isso eu não sei."
        q = ("Você é o Prometheus, um robô humanoide. Responda em português do Brasil, em primeira pessoa, com uma "
             "ou duas frases curtas e naturais, como numa conversa falada. O fato é o que você JÁ viu ou fez: conte isso "
             "no passado ou no presente; não prometa nem invente outras ações. Se o fato não responde à fala, diga "
             "isso com simplicidade (ex.: 'Isso eu não sei.').\n"
             f"{hist}Pessoa: {fala}\nFato: {fato}\n" + (f"Ideia de resposta: {rascunho}\n" if rascunho else "") +
             "Prometheus:")
        try:
            r, _ = self.er1.pergunta(q, None, livre=True, lora=False, max_tok=70, timeout=40)
        except Exception:  # noqa: BLE001
            return rascunho or fato
        r = re.split(r"\n\s*(Pessoa|Fato|Prometheus|Ideia de resposta)\s*:", r)[0].strip().strip('"')
        return r or rascunho or fato

    HORA = re.compile(r"\b(que horas?|hora (e|tem|sao)|horas sao|que dia|dia (e|de) hoje|que data|data de hoje)\b", re.I)
    DIAS = ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"]
    MESES = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro",
             "novembro", "dezembro"]

    def hora_data(self, fala):
        a = time.localtime()
        h = f"{a.tm_hour}h{a.tm_min:02d}" if a.tm_min else f"{a.tm_hour} horas"
        d = f"{self.DIAS[a.tm_wday]}, {a.tm_mday} de {self.MESES[a.tm_mon - 1]} de {a.tm_year}"
        if re.search(r"dia|data", sem_acento(fala), re.I) and not re.search(r"hora", sem_acento(fala), re.I):
            return f"Hoje é {d}."
        return f"Agora são {h}" + (f", de {d}." if re.search(r"dia|data", sem_acento(fala), re.I) else ".")

    @staticmethod
    def frase_inteira(r):
        """02/12: a resposta cortada no limite de tokens ("Para a cob") termina na última frase completa."""
        r = r.strip()
        if r and r[-1] not in ".!?" and re.search(r"[.!?]\s", r):
            r = r[:max(r.rfind(". "), r.rfind("! "), r.rfind("? ")) + 1]
        return r

    def diz(self, fala_pessoa, texto):
        self._av("fala", texto)
        self.historico = (self.historico + [(fala_pessoa, texto)])[-6:]

    # ── percepção ──
    def na_mesa(self):
        m = self.corpo.mapa()
        if m.d.get("robo") is None and m.lugares:   # 16/11: sem localização, quem manda manipular está na mesa
            return True
        return "mesa do caf" in sem_acento(m.onde_estou())

    def olha_mesa(self, forca=False):
        if not self.na_mesa():
            return None
        if self.cena_suja or forca or self.cena.ultima is None:
            c = self.cena.analisa(self.er1, self.corpo.ref_mesa())
            self.cena_suja = False
            self._av("cena", "👁 " + c["caneca"], caixas=c["caixas"])
        return self.cena.ultima

    def localiza(self, obj):
        """-> (ok, texto). No robô, o serviço de objetos marca no mapa; senão, procura na câmera."""
        obj = (obj or "").strip().lower()
        chave = next((v for k, v in self.OBJETOS.items() if re.search(rf"\b{k}\b", sem_acento(obj))), obj)
        en = NOMES_EN.get(chave, chave)
        self._av("acao", f"🔎 procurando {obj}")
        r = self.corpo.marca(obj, en)
        if r is None:
            if chave == "caneca" and self.na_mesa():
                c = self.olha_mesa(forca=True)
                r = (c["rel"] is not None, f"olhei a mesa e achei a caneca: {c['caneca'].replace('caneca ', '', 1)}"
                     if c and c["rel"] else "olhei a mesa e não vi a caneca") if c else (False, "não estou vendo a caneca")
                if not r[0] and self.corpo.mao() == "caneca":
                    r = (True, "a caneca está na minha mão direita")
            else:
                ref = self.corpo.ref_mesa() if self.na_mesa() else self.corpo.ref_sala()
                b = caixa(self.er1, ref, en)
                r = (True, f"estou vendo {obj}, {lado_txt(centro(b)[0])} na câmera") if b else \
                    (False, f"não estou vendo {obj} daqui")
        self._av("cena", ("📍 " if r[0] else "❓ ") + r[1])
        return r

    def lugar_citado(self, fala):
        m = self.corpo.mapa()
        for g in m.lugares:
            if sem_acento(g["nome"]) in sem_acento(fala):
                return g
        return None

    def objeto_citado(self, fala):
        for k, v in self.OBJETOS.items():
            if re.search(rf"\b{k}\b", sem_acento(fala)):
                return v
        return None

    # ── o que fazer com a fala ──
    def _trata(self, fala, cancela):
        if self.oferta and self.SIM.match(fala):              # "Quer que eu pegue?" -> "Sim"
            d = {"tipo": "comando", "acoes": self.oferta}
        elif self.ultimo_pedido and self.RETENTA.search(fala) and len(fala) < 50:   # 16/11: "tenta novamente"
            d = {"tipo": "comando", "acoes": self.ultimo_pedido}
        elif (self.pausado or self.pedido_cafe) and self.PRONTO.search(fala) and len(fala) < 60:      # "Pronto, coloquei o pó" -> continua o café
            if self.pausado == "po" or re.search(r"\bp[oó]\b", fala, re.I):
                self.crenca["po"] = True
            ditos = [n for pad, n in ((r"\blig", 6), (r"\babr\w* o pote|\bpote\w* aberto|\babri\b", 5),
                                      (r"\bderram|\bdespej", 8), (r"\bfech", 10)) if re.search(pad, sem_acento(fala))]
            if ditos:                                        # "pronto, liguei" -> a chaleira está ligada
                for n in ditos:
                    self._feito_por_alguem(n)
            elif isinstance(self.pausado, tuple):            # a pessoa fez o passo que eu não sei
                self._feito_por_alguem(self.pausado[1])
            d = {"tipo": "comando", "acoes": ["cafe"]}
            fala = self.pedido_cafe or fala                  # o v3 decide com o PEDIDO ("faz um café"), não com "pronto"
        elif self.HORA.search(sem_acento(fala)) and len(fala) < 60:   # 02/12: "que hora tem?" -> "não tenho acesso"
            return self.diz(fala, self.hora_data(fala))
        else:
            nomes = [g["nome"] for g in self.corpo.mapa().lugares]
            d = self.intencao.classifica(fala, nomes)
        self.oferta = None
        self.log.append({"pessoa": fala, "intencao": d})
        rot = {"pergunta": "pergunta", "comando": "pedido", "conversa": "conversa", "parar": "parar"}[d["tipo"]]
        mostra = d["acoes"] if d["tipo"] == "comando" else []
        self._av("pensa", f"entendi: {rot}" + (f" → {', '.join(mostra)}" if mostra else ""), ms=d.get("ms"))
        if d["tipo"] == "parar":
            self.corpo.parar()
            self.diz(fala, random.choice(["Parei.", "Ok, parei.", "Certo, parei aqui."]))
        elif d["tipo"] == "conversa":
            # 25/11: conversa também responde com o conhecimento do ER-1 (antes só com o "fato" da identidade +
            # memória -> "Isso eu não sei." para uma pergunta técnica classificada como conversa)
            nota = self.saber(fala) if self.saber else ""
            self.diz(fala, self.responde(fala, nota, geral=True))
        elif d["tipo"] == "pergunta":
            self._pergunta(fala, d["acoes"])
        else:
            self._comando(fala, d["acoes"], cancela)

    def _pergunta(self, fala, oferta):
        """Responde OLHANDO (câmera, mapa, corpo) — nunca mexe o robô. Pergunta de capacidade: oferece."""
        fatos = []
        g = self.lugar_citado(fala)
        if g is not None:
            if g.get("dist_m") is not None and g["dist_m"] < 0.8:
                fatos.append(f"eu estou na {g['nome'].lower()} agora")
            elif g.get("dist_m") is not None:
                fatos.append(f"a {g['nome'].lower()} fica a {br(g['dist_m'])} metros de mim, {Mapa.direcao(g.get('ang_graus'))}")
            else:   # 16/11: lugar anotado, mas sem a pose do robô (sem localização) — antes ele inventava
                fatos.append(f"a {g['nome'].lower()} está marcada no mapa da sala, mas agora eu não sei onde eu "
                             "estou (estou sem localização), então não sei a distância nem a direção")
        obj = self.objeto_citado(fala)
        if re.search(r"\b(ver|ve|vendo|enxerg\w*|olh\w*|ach\w*|onde|cade|tem)\b", sem_acento(fala)):
            oferta = []                     # "consegue VER a caneca?" é percepção: olha e responde, não oferece
        if obj and not oferta:
            fatos.append(self.localiza(obj)[1])
        if re.search(r"\b(o que|oq|quais?)\b.*\b(mesa|vendo|ve|vê|frente|mao|mão)\b", sem_acento(fala)) and not obj:
            ref = self.corpo.ref_mesa() if self.na_mesa() else self.corpo.ref_sala()
            try:
                lista, _ = self.er1.pergunta("List the main objects you see, comma separated. Do not guess.", ref,
                                             livre=True, lora=False, max_tok=60)
                fatos.append(f"na câmera eu vejo (em inglês): {lista}")
            except Exception:  # noqa: BLE001
                pass
            if re.search(r"\bm[aã]o\b", sem_acento(fala)):
                fatos.append(f"na minha mão direita: {self.corpo.mao()}")
        if self.status and re.search(r"bateria|temperatura|quente|carga|estado|como (voce|vc) esta", sem_acento(fala)):
            fatos.append(self.status())
        rascunho = None
        if any("sem localização" in f for f in fatos):
            rascunho = (f"Ela está marcada no meu mapa, mas agora estou sem localização, então não sei te dizer a "
                        "distância. Quando o mapa me localizar, eu te digo.")
        if oferta:
            pode = []
            for a in oferta:
                f, arg = Intencao.acao(a)
                if f == "passo" and arg in PASSOS:
                    pode.append(PASSOS[arg][0])
                elif f == "cafe":
                    pode.append("fazer café: vou passo a passo, e peço ajuda para pôr o pó")
                elif f == "ir_ate":
                    pode.append(f"ir até a {arg}")
                elif f == "localizar":
                    pode.append(f"procurar {arg}")
            if pode:
                fatos.append("eu sei " + " e ".join(pode))
                self.oferta = oferta
                rascunho = "Consigo sim. Quer que eu faça agora?"
        if not fatos:   # 24/11: nada da câmera/mapa/corpo -> conhecimento geral (a memória só como nota)
            nota = self.saber(fala) if self.saber else ""
            return self.diz(fala, self.responde(fala, nota, geral=True))
        self.diz(fala, self.responde(fala, "; ".join(fatos), rascunho))

    VERBOS = [(r"\b(coloc|colc|cloc|p[oõ]e|ponh|bot|lev[ae]|deix|pous|devolv|guard)\w*", {2, 3, 9}),
              (r"\b(peg|levant|tir|segur|apanh)\w*", {1, 4, 7}),
              (r"\b(lig|apert)\w*", {6}), (r"\b(abr)\w*", {5}), (r"\b(fech|tamp)\w*", {10}),
              (r"\b(derram|despej|jog|serv)\w*", {8})]

    def _passo_coerente(self, fala, n):
        """15/11: 'Agora coloca a caneca embaixo do coador' saiu passo(4) (pegar DE BAIXO do coador). Se o verbo da
        fala é de outro grupo, troca pelo passo desse grupo que mais divide palavras com a fala."""
        t = sem_acento(fala)
        grupos = [g for pad, g in self.VERBOS if re.search(pad, t)]
        if len(grupos) != 1 or n in grupos[0]:
            return n
        pal = set(re.findall(r"\w+", t))
        m = max(grupos[0], key=lambda k: len(pal & set(re.findall(r"\w+", sem_acento(PASSOS[k][0])))))
        self._av("pensa", f"pelo verbo da fala, é o passo {m} ({PASSOS[m][0]}), não o {n}")
        return m

    def _comando(self, fala, acoes, cancela):
        """Faz o que foi pedido, na ordem, conferindo a cena entre uma coisa e outra."""
        feito, feitos_passos = [], set()
        acoes = acoes or ["cafe"]
        if len(acoes) > 1:             # 02/12: tira passos de objetos que a fala nem citou (ex.: o 8 no "colocar no coador")
            t = sem_acento(fala)
            fica = [a for a in acoes if not (Intencao.acao(a)[0] == "passo" and Intencao.acao(a)[1] in CITA
                                            and not re.search(sem_acento(CITA[Intencao.acao(a)[1]]), t))]
            if fica and len(fica) < len(acoes):
                self._av("pensa", f"tirei do plano o que você não pediu: {', '.join(a for a in acoes if a not in fica)}")
                acoes = fica
        self.ultimo_pedido = list(acoes)
        so_passos = True
        for idx, a in enumerate(acoes):
            if cancela.is_set():
                return
            f, arg = Intencao.acao(a)
            if f in ("ir_ate", "passo", "cafe"):
                motivo = self.corpo.pode_mexer()
                if motivo:                         # 16/11: guarda o pedido; "pode ir" / "vai" depois de liberar retoma
                    self.oferta = acoes[idx:]
                    return self.diz(fala, f"Agora não dá: {motivo}. Quando liberar, é só dizer \"pode ir\".")
            so_passos = so_passos and f == "passo"
            if f == "ir_ate":
                ok, r = self._ir(arg, cancela)
            elif f == "localizar":
                ok, r = self.localiza(arg)
            elif f == "passo":
                if sum(Intencao.acao(x)[0] == "passo" for x in acoes) == 1:   # 02/12: com 2+ passos o plano já separa
                    arg = self._passo_coerente(fala, arg)                    # os verbos (pegar 1 -> coador 2 virava 4)
                if arg in feitos_passos:            # 16/11: "colocar no coador" saía [4, 2] -> pelo verbo, [2, 2]
                    continue
                feitos_passos.add(arg)
                ok, r = self._passo_pedido(arg, cancela)
            elif f == "cafe":
                return self._cafe(fala, cancela)
            else:
                continue
            if not ok and r.startswith("AJUDA:"):
                return self.diz(fala, r[6:])
            feito.append(r)
            if not ok:
                break
        if cancela.is_set():
            return
        if feito and so_passos:        # 02/12: resultado de passo em frase fixa, sem o ER-1 reescrever
            t = " e ".join(feito) if ok else ", mas ".join(feito)
            self.diz(fala, f"Pronto, {t}." if ok else t[0].upper() + t[1:] + ".")
        elif feito:
            self.diz(fala, self.responde(fala, "; ".join(feito)))

    def _ir(self, nome, cancela):
        g = self.corpo.mapa().acha(nome or "")
        if g is None:
            nomes = ", ".join(x["nome"] for x in self.corpo.mapa().lugares) or "nenhum"
            return False, f"não conheço '{nome}' no mapa; conheço: {nomes}"
        if g.get("dist_m") is not None and g["dist_m"] < 0.8:
            return True, f"já estou na {g['nome'].lower()}"
        motivo = self.corpo.pode_mexer()
        if motivo:
            return False, f"eu iria até a {g['nome'].lower()}, mas {motivo}"
        if cancela.is_set():
            return False, "parei"
        self._av("fala", random.choice(VOZ_ACAO["ir_ate"]).format(lugar=com_artigo(g["nome"].lower())))
        self._av("acao", f"🚶 indo até {g['nome']} (" + (f"{br(g['dist_m'])} m, {Mapa.direcao(g.get('ang_graus'))}"
                          if g.get("dist_m") is not None else "sem localização: o Studio planeja pela pose dele") + ")")
        self.cena.esquece()
        self.cena_suja = True
        ok, r = self.corpo.ir_ate(g["nome"], cancela)
        return (True, f"cheguei na {g['nome'].lower()}") if ok else (False, f"não consegui chegar na {g['nome'].lower()}: {r}")

    def _passo_pedido(self, n, cancela):
        """Um passo pedido pela pessoa. A CENA decide se precisa de algo antes (ex.: 'coloca no X' com a caneca na
        mesa -> pega primeiro) ou se já está feito."""
        if n not in PASSOS:
            return False, "esse passo eu ainda não sei fazer"
        m = self.corpo.mapa()
        if not self.na_mesa() and m.d.get("robo") is not None:   # 16/11: só anda se SABE que está longe
            ok, r = self._ir("mesa do café", cancela)
            if not ok:
                return ok, r
        c = self.olha_mesa()
        rel, mao = (c or {}).get("rel"), self.corpo.mao()
        if n == 2 and rel == "coador":
            return True, "a caneca já está embaixo do coador"
        if n == 3 and rel == "X" and mao != "caneca":
            return True, "a caneca já está em cima do X"
        if n == 1 and mao == "caneca":
            return True, "a caneca já está na minha mão"
        if n in (2, 3) and mao != "caneca":
            if rel in ("X", "mesa"):
                self._av("pensa", "a caneca está na mesa: primeiro preciso pegá-la")
                ok, r = self._passo(1, cancela)
                if not ok:
                    return ok, r
            elif rel == "coador":
                ok, r = self._passo(4, cancela)
                if not ok:
                    return ok, r
            else:
                return False, "não estou vendo a caneca na mesa nem na minha mão"
        return self._passo(n, cancela)

    def _passo(self, n, cancela, tentativa=1):
        if cancela.is_set():
            return False, "parei"
        if not self.corpo.sabe(n):
            self.pausado = ("passo", n)
            return False, f"AJUDA:Ainda não aprendi a {PASSOS[n][0]}. Pode fazer isso para mim e me avisar quando terminar?"
        motivo = self.corpo.pode_mexer()
        if motivo:
            return False, f"eu ia {PASSOS[n][0]}, mas {motivo}"
        fora = self.corpo.executor_fora() if hasattr(self.corpo, "executor_fora") else None
        if fora:                       # 02/12: sem o executor, dizia "não consegui pegar" sem nem ter tentado
            self._av("cena", f"✗ {PASSOS[n][0]}: {fora}")
            return False, f"AJUDA:Não comecei a {PASSOS[n][0]}: {fora}."
        self._av("fala", random.choice(VOZ_ACAO["passo"]).format(passo=PASSOS[n][0]))
        self._av("acao", f"🤖 passo {n}: {PASSOS[n][0]} (WLA)" + (" — 2ª tentativa" if tentativa > 1 else ""))
        ok, r = self.corpo.passo(n, cancela)
        self.cena_suja = True
        if cancela.is_set():
            return False, "parei"
        certo = self._confere(n) if ok else False
        if certo is False:
            self._av("cena", f"✗ {PASSOS[n][0]}: não deu certo" + (f" ({r})" if not ok and r else ""))
            if tentativa == 1 and ok:
                return self._passo(n, cancela, 2)
            return False, f"não consegui {PASSOS[n][0]}" + (f" ({r})" if not ok and r else "")
        self._av("cena", f"✅ {PASSOS[n][0]}" + (": deu certo" if certo else ""))
        self.crenca.update({6: {"chaleira": "ligada"}, 5: {"pote": "aberto"}, 8: {"agua": True},
                            10: {"pote": "fechado"}}.get(n, {}))
        if n == 7:
            self.crenca["chaleira"] = "na mão"
        if n == 9:
            self.crenca["chaleira"] = "água quente"
        return True, FEITO.get(n, f"{PASSOS[n][0]}: feito")

    def _feito_por_alguem(self, n):
        self.cena_suja = True
        self.crenca.update({6: {"chaleira": "ligada"}, 5: {"pote": "aberto"}, 8: {"agua": True},
                            10: {"pote": "fechado"}, 7: {"chaleira": "na mão"}, 9: {"chaleira": "água quente"}}.get(n, {}))

    def _confere(self, n):
        """Depois do passo n: a cena confirma? (True/False/None = não sei medir este passo pela cena)."""
        if n not in (1, 2, 3, 4):
            return None
        c = self.olha_mesa(forca=True) or {}
        rel = c.get("rel")
        if n in (1, 4):
            return rel is None or self.corpo.mao() == "caneca"
        return rel == {2: "coador", 3: "X"}[n]

    # ── o café: o v3 decide o próximo passo a partir do estado (cena + o que já fez) ──
    def _estado_cafe(self, resultado):
        c = self.olha_mesa() or {}
        rel, mao, w = c.get("rel"), self.corpo.mao(), self.crenca
        feitos = []
        if w["chaleira"] != "desligada":
            feitos.append(6)
        if w["pote"] == "aberto" or (w["agua"] and w["pote"] == "fechado"):
            feitos.append(5)
        if mao == "caneca" or rel == "coador" or w["agua"]:
            feitos.append(1)
        if rel == "coador":
            feitos.append(2)
        if w["chaleira"] == "na mão" or w["agua"]:
            feitos.append(7)
        if w["agua"]:
            feitos += [8, 9] if w["chaleira"] != "na mão" else [8]
        if w["agua"] and w["pote"] == "fechado":
            feitos.append(10)
        if w["agua"] and w["pingou"] and rel != "coador":
            feitos.append(4)
        if w["agua"] and rel == "X":
            feitos.append(3)
        ch = {"desligada": "desligada", "ligada": "ligada, esquentando", "água quente": "água quente",
              "na mão": "na minha mão"}[w["chaleira"]]
        mesa = f"chaleira: {ch}; pó no coador: {'sim' if w['po'] else 'não'}"
        if w["agua"]:
            mesa += f"; café: {'pronto' if w['pingou'] else 'pingando'}"
        lin = [f"lugar: {self.corpo.mapa().onde_estou()}", f"mão direita: {mao}",
               f"passos feitos: {', '.join(map(str, feitos)) or 'nenhum'}", mesa]
        if c.get("caneca") and rel is None and mao != "caneca":
            lin.append("não vejo: caneca branca")
        if resultado:
            lin.append("último resultado: " + resultado)
        return "Estado: " + "; ".join(lin)

    def _cafe(self, fala, cancela):
        self.pedido_cafe = fala
        self.pausado, resultado, ultima, iguais = None, None, None, 0
        for _ in range(MAX_ACOES):
            if cancela.is_set():
                return
            if not self.na_mesa():
                ok, r = self._ir("mesa do café", cancela)
                if not ok:
                    return self.diz(fala, self.responde(fala, r))
                continue
            est = self._estado_cafe(resultado)
            t0 = time.time()
            # 15/11: como no TREINO do v3: o pedido só no começo ("Faz um café"); depois, "Continue." — com o pedido
            # repetido e a foto, ele ficava conferindo o passo 1 sem parar. Decide SEM a foto: no treino as fotos eram
            # aleatórias (EPIC); a cena já está no texto do estado (as caixas da mesa).
            pessoa = fala if "passos feitos: nenhum" in est else "Continue."
            txt, ms = self.er1.pergunta(f"{CABECALHO}\n{est}\nPessoa: {pessoa}", None, livre=True,
                                        lora=self.lora, max_tok=110)
            acao = le_acao(txt)
            pens = re.search(r"Pensamento:\s*(.+)", txt)
            self.log.append({"pessoa": fala, "estado": est, "cru": txt, "acao": acao, "ms": ms})
            if pens:
                self._av("pensa", pens.group(1).strip(), ms=round((time.time() - t0) * 1000))
            if not acao:
                return self.diz(fala, "Me perdi no meio do café. Pode me dizer o que falta?")
            f, args = acao.get("ferramenta"), acao.get("args") or {}
            chave = json.dumps(acao, sort_keys=True, ensure_ascii=False)
            iguais = iguais + 1 if chave == ultima else 0
            ultima = chave
            if iguais >= 2:
                self.pausado = "ajuda"
                return self.diz(fala, "Acho que estou andando em círculos. Pode me ajudar a continuar?")
            resultado = None
            c = self.cena.ultima or {}
            if f == "falar" and "pronto" in (args.get("texto") or "") and c.get("rel") == "coador" and self.crenca["pingou"]:
                self._av("pensa", "a cena mostra a caneca ainda embaixo do coador: pego e levo ao X")
                f, args = "passo", {"n": 4 if self.corpo.mao() != "caneca" else 3}
            if f in ("falar", "pedir_ajuda"):
                texto = args.get("texto") or ""
                if f == "falar" and "pronto" in texto:
                    self.pedido_cafe = None
                if f == "pedir_ajuda" and re.search(r"\bp[oó]\b", sem_acento(texto)):
                    self.pausado = "po"
                elif f == "pedir_ajuda":
                    self.pausado = "ajuda"
                return self.diz(fala, texto)
            if f == "parar":
                self.corpo.parar()
                return self.diz(fala, "Parei.")
            if f == "esperar" and not (self.crenca["chaleira"] == "ligada" or (self.crenca["agua"] and not self.crenca["pingou"])):
                # 15/11: fora da ordem do treino (ex.: pote aberto com a chaleira desligada) o v3 manda "esperar" à toa
                self.pausado = "ajuda"
                self._av("pensa", "esperar não muda nada agora: fiquei sem saber o próximo passo")
                return self.diz(fala, "Fiquei em dúvida sobre o próximo passo. O que eu faço agora?")
            if f == "esperar":
                s = min(float(args.get("segundos") or 5), 30)
                self._av("acao", f"⏳ esperando {br(s, 0)} s")
                if cancela.wait(s):
                    return
                if self.crenca["chaleira"] == "ligada":
                    self.crenca["chaleira"] = "água quente"
                elif self.crenca["agua"]:
                    self.crenca["pingou"] = True
                continue
            if f == "verificar":
                pq = args.get("pergunta") or ""
                self._av("acao", "👁 " + (pq or "conferindo"))
                n = next((k for k, v in VERIFICA.items() if v == pq), None)
                if n in (1, 2, 3, 4):
                    if self._confere(n) is False:
                        resultado = f"verificação do passo {n}: NÃO (1ª tentativa)"
                elif self.crenca["chaleira"] == "ligada":   # luz da chaleira: sem medida ainda, considera que ferveu
                    self.crenca["chaleira"] = "água quente"
                continue
            if f == "localizar":
                ok, r = self.localiza(args.get("objeto"))
                resultado = r
                continue
            if f == "olhar":
                ok, r = self.corpo.olhar(args.get("lado") or "direita", cancela)
                if not ok:
                    return self.diz(fala, self.responde(fala, r))
                continue
            if f == "ir_ate":
                ok, r = self._ir(args.get("lugar"), cancela)
                if not ok:
                    return self.diz(fala, self.responde(fala, r))
                continue
            if f == "passo":
                n = int(args.get("n") or 0)
                if n not in PASSOS:
                    return self.diz(fala, "Esse passo eu ainda não sei fazer.")
                ok, r = self._passo(n, cancela)
                if cancela.is_set():
                    return
                if not ok and r.startswith("AJUDA:"):
                    return self.diz(fala, r[6:])
                if not ok:
                    return self.diz(fala, self.responde(fala, r, f"Não consegui {PASSOS[n][0]}. Pode me ajudar?"))
                continue
            return self.diz(fala, "Ainda não sei fazer isso.")
        self.diz(fala, "Fiz bastante coisa seguida e parei para conferir. Quer que eu continue?")


# ── corpo REAL (PGX): cabine do robô :8090, Studio (navegação) pela cabine do ER-1, objetos_sala :8606 ───────────
class CorpoReal(Corpo):
    """O agente roda dentro da cabine_er1.py (o `cab` é o Orquestrador): usa as mesmas travas e serviços."""

    def __init__(self, cab, passos_wla=(1, 2, 3)):
        self.cab = cab
        self.passos_wla = set(passos_wla)   # 16/11: o v13 só tem os passos 01–03 gravados (cafe2)
        self._mao = "livre"
        self.pedido_ir, self.chegada = None, {}

    def mapa(self):
        try:
            d = json.loads(urllib.request.urlopen(f"{self.cab.a.objetos}/objetos.json", timeout=2).read())
        except Exception:  # noqa: BLE001
            d = {}
        return Mapa(d)

    def ref_mesa(self):
        return {"cam": "head_stereo_left"}

    def ref_sala(self):
        return {"cam": self.cab.a.camera_er1}

    def pode_mexer(self):
        if not self.cab.robo_ligado():
            return "o meu corpo está desligado agora"
        if not self.cab.esta_liberado():
            return "estou travado: me libera no app que eu vou"
        if getattr(self.cab, "origem", "") == "robo" and not self.cab.voz_liberada():
            return "pela voz eu ainda não posso me mexer: liga a chave da voz no app"
        return None

    def mao(self):
        return self._mao

    def executor_fora(self):
        """02/12: a cabine do robô (:8090) é o executor do WLA (sobe_cabine_wla.sh); sem ela não dá nem para começar."""
        try:
            urllib.request.urlopen(f"{self.cab.a.cabine}/estado.json", timeout=3).read()
            return None
        except Exception:  # noqa: BLE001
            return "o executor do robô não está rodando (falta o sobe_cabine_wla.sh)"

    def sabe(self, n):
        return n in self.passos_wla

    def ir_ate(self, lugar, cancela):
        """Pede ao Studio (ele planeja no mapa 2D e manda a Unitree andar) e espera a resposta em /chegou."""
        pid = int(time.time() * 1000)
        self.pedido_ir = {"id": pid, "lugar": lugar, "t": time.time()}
        t0 = time.time()
        while time.time() - t0 < 180:
            if cancela.wait(0.5):
                self.pedido_ir = None
                return False, "cancelado"
            r = self.chegada.pop(pid, None)
            if r is not None:
                self.pedido_ir = None
                return bool(r.get("ok")), r.get("msg") or ""
            if time.time() - t0 > 8 and self.pedido_ir and not self.pedido_ir.get("visto"):
                self.pedido_ir = None
                return False, "o app Studio não respondeu (ele precisa estar aberto para eu andar)"
        self.pedido_ir = None
        return False, "demorei demais para chegar"

    def passo(self, n, cancela):
        frase = PASSOS[n][1]
        motivo = self.cab.cabine_pronta()
        if motivo and "outra tarefa" not in motivo:
            return False, motivo
        self.cab.cabine("/tarefa", {"texto": frase})
        t0 = time.time()
        while time.time() - t0 < self.cab.a.tempo_max:
            if cancela.wait(2.0):
                self.cab.cabine("/tarefa", {"texto": ""})
                return False, "cancelado"
            try:
                e = json.loads(urllib.request.urlopen(f"{self.cab.a.cabine}/estado.json", timeout=5).read())
            except Exception as ex:  # noqa: BLE001
                return False, f"a cabine do robô não respondeu ({ex})"
            if e.get("parada_pedida"):
                return False, "pediram para parar"
            c = e.get("concluida") or {}
            if c.get("frase") == frase and c.get("t", 0) > t0:
                break
        else:
            self.cab.cabine("/tarefa", {"texto": ""})
            return False, "acabou o tempo"
        self.cab.cabine("/tarefa", {"texto": ""})
        self._mao = {1: "caneca", 4: "caneca", 2: "livre", 3: "livre", 7: "chaleira", 9: "livre"}.get(n, self._mao)
        return True, "terminei"

    def marca(self, objeto_pt, objeto_en):
        try:
            u = f"{self.cab.a.objetos}/localiza?" + urllib.parse.urlencode({"nome": objeto_en, "pt": objeto_pt})
            d = json.loads(urllib.request.urlopen(u, timeout=60).read())
        except urllib.error.HTTPError as e:
            try:
                return False, json.loads(e.read().decode()).get("erro", str(e))
            except Exception:  # noqa: BLE001
                return False, str(e)
        except Exception:  # noqa: BLE001
            return None
        o = d.get("objeto")
        if not o:
            return False, f"não estou vendo {objeto_pt}"
        t = f"achei {objeto_pt} e marquei no mapa"
        if o.get("dist_m") is not None:
            t += f", a {br(o['dist_m'])} m, {Mapa.direcao(o.get('ang_graus'))}"
        return True, t

    def parar(self):
        self.pedido_ir = None
        try:
            self.cab.cabine("/tarefa", {"texto": ""})
            self.cab.cabine("/parar")
        except Exception:  # noqa: BLE001
            pass
