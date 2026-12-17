"""ER-1 v3 (13/11/2026) — o que o treino, a avaliação e a cabine precisam concordar: o formato das FERRAMENTAS
(o ER-1 como orquestrador), os 10 passos do café da mesa nova e a política "certa" que gera os exemplos.

Formato de um turno de orquestração (a cabine manda exatamente isto, com a imagem da cabeça antes):
    <cabeçalho fixo com ferramentas e passos>
    Estado: ...
    Pessoa: ...
e o ER-1 responde em duas linhas:
    Pensamento: <uma frase curta>
    Ação: {"ferramenta": "...", "args": {...}}
"""
import json
import re

ER1 = "/data/mrwlker/UnifoLM-ER-1"

# os yamls config/record/record_vr_cafe2_NN_*.yaml (a frase é a instrução que o WLA recebeu na gravação)
PASSOS = {
    1: ("pegar a caneca branca", "Pick up the white mug."),
    2: ("colocar a caneca embaixo do coador", "Place the white mug under the coffee dripper."),
    3: ("colocar a caneca no X", "Place the white mug on the X mark."),
    4: ("pegar a caneca de baixo do coador", "Pick up the white mug from under the coffee dripper."),
    5: ("abrir o pote de café", "Open the brown coffee jar: lift its lid and put it on the table next to the jar."),
    6: ("ligar a chaleira elétrica", "Turn on the electric kettle by pressing its power switch."),
    7: ("pegar a chaleira pela alça", "Pick up the electric kettle by its handle."),
    8: ("derramar a água da chaleira no coador", "Pour water from the electric kettle into the coffee dripper."),
    9: ("colocar a chaleira de volta na base", "Put the electric kettle back on its base."),
    10: ("fechar o pote de café", "Close the brown coffee jar: put its lid back on."),
}
FERRAMENTAS = ("ir_ate(lugar) · olhar(lado) · localizar(objeto) · passo(n) · verificar(pergunta) · esperar(segundos) · "
               "falar(texto) · pedir_ajuda(texto) · parar()")
CABECALHO = ("Você é o Prometheus, robô humanoide G1 do LCAD/UFES. Ferramentas: " + FERRAMENTAS + ".\n"
             "Passos que suas mãos sabem (WLA): " + "; ".join(f"{n} {p[0]}" for n, p in PASSOS.items()) + ".\n"
             "Responda com uma linha 'Pensamento:' e uma linha 'Ação:' com JSON.")

VERIFICA = {   # pergunta visual depois de cada passo (o ER-1 responde sim/não olhando a câmera)
    1: "A caneca branca está na minha mão direita, fora da mesa?",
    2: "A caneca branca está embaixo do coador?",
    3: "A caneca branca está em cima do X?",
    4: "A caneca branca está na minha mão direita, fora do coador?",
    5: "A tampa do pote de café está fora do pote, na mesa?",
    6: "A luz da chaleira está acesa?",
    7: "A chaleira está na minha mão direita, fora da base?",
    8: "Tem água no coador?",
    9: "A chaleira está de volta na base?",
    10: "O pote de café está fechado com a tampa?",
}


def estado_txt(s):
    feitos = ", ".join(str(n) for n in s["feitos"]) or "nenhum"
    lin = [f"lugar: {s['lugar']}", f"mão direita: {s['mao']}", f"passos feitos: {feitos}"]
    if s.get("mesa"):
        lin.append(s["mesa"])
    if s.get("nao_vejo"):
        lin.append("não vejo: " + s["nao_vejo"])
    if s.get("resultado"):
        lin.append("último resultado: " + s["resultado"])
    return "Estado: " + "; ".join(lin)


def prompt(s, fala):
    return f"{CABECALHO}\n{estado_txt(s)}\nPessoa: {fala or '(ninguém falou)'}"


def resposta(pensamento, ferramenta, **args):
    return f"Pensamento: {pensamento}\nAção: " + json.dumps({"ferramenta": ferramenta, "args": args}, ensure_ascii=False)


def le_acao(txt):
    """-> (dict | None). Aceita texto antes/depois; pega o primeiro JSON depois de 'Ação:'."""
    m = re.search(r"A[çc][ãa]o:\s*(\{.*\})", txt, re.S)
    if not m:
        return None
    bruto = m.group(1)
    for fim in range(len(bruto), 0, -1):          # corta lixo depois do JSON
        if bruto[fim - 1] != "}":
            continue
        try:
            d = json.loads(bruto[:fim])
            return d if isinstance(d, dict) and "ferramenta" in d else None
        except json.JSONDecodeError:
            continue
    return None
