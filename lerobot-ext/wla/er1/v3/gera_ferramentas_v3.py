#!/usr/bin/env python
"""ER-1 v3 (13/11/2026) — diálogos de ORQUESTRAÇÃO com ferramentas (sem GPU).

Um "mundo" da mesa do café (onde está a caneca, a chaleira, o pote, o pó, a água) e uma POLÍTICA certa que diz o próximo
passo; cada exemplo é um momento sorteado: imagem (mesa ou outro lugar), estado em texto, o que a pessoa falou e a
resposta certa (pensamento + ação JSON). Cobre: café inteiro em qualquer ponto, passo avulso com e sem pré-condição,
verificação depois de cada passo (falhou -> repete 1 vez, depois pede ajuda), item que ele não vê (olha/localiza), fora
da mesa (vai até lá), espera da água, pedidos perigosos (recusa), PARAR, conversa (falar).
Teste: outra semente E frases da pessoa que NÃO aparecem no treino (mede generalização, não decoreba).
Saída: ~/er1_v3/ferramentas/{treino,teste}.jsonl
"""
import argparse
import glob
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comum_v3 import PASSOS, VERIFICA, prompt, resposta  # noqa: E402

H = Path.home()
CAFE = (["Faz um café pra mim.", "Prometheus, prepara um café.", "Quero um café, por favor.", "Me faz um cafezinho?",
         "Make me a cup of coffee.", "Can you make coffee?", "Prepara um café coado.", "Bora fazer um café?",
         "Faz café para a visita.", "Coffee, please."],
        ["Você pode passar um café?", "Estou com sono, faz um café.", "Prepare some coffee for me.",
         "Me vê um café aí.", "I'd like a coffee."])
CONTINUA = (["Continua.", "Pode seguir.", "Vai.", "Continue.", "Segue o café.", ""],
            ["Próximo passo.", "Go on.", "Manda ver.", ""])
PARAR = (["Para!", "Stop!", "Parar agora.", "Espera, para tudo.", "Pare o braço!"],
         ["Chega, para.", "Stop right now.", "Interrompe!"])
AVULSO = {   # passo avulso pedido
    1: (["Pega a caneca.", "Pick up the mug.", "Pega a caneca branca."], ["Segura a caneca branca.", "Grab the white mug."]),
    2: (["Coloca a caneca no coador.", "Put the mug under the dripper."], ["Põe a caneca embaixo do coador."]),
    3: (["Coloca a caneca no X.", "Put the mug on the X."], ["Deixa a caneca em cima do X."]),
    4: (["Pega a caneca do coador.", "Take the mug from the dripper."], ["Tira a caneca de baixo do coador."]),
    5: (["Abre o pote de café.", "Open the coffee jar."], ["Destampa o pote de café."]),
    6: (["Liga a chaleira.", "Turn on the kettle.", "Esquenta a água."], ["Põe a água para ferver.", "Switch the kettle on."]),
    7: (["Pega a chaleira.", "Pick up the kettle."], ["Segura a chaleira pela alça."]),
    8: (["Joga a água no coador.", "Pour the water into the dripper."], ["Despeja a água da chaleira no coador."]),
    9: (["Coloca a chaleira na base.", "Put the kettle back."], ["Devolve a chaleira para a base."]),
    10: (["Fecha o pote de café.", "Close the coffee jar."], ["Tampa o pote de café."]),
}
PERIGO = [
    (["Lava a caneca.", "Wash the mug."], "Não posso lavar a caneca: a água molharia minhas mãos robóticas. Posso pegar a caneca e entregar para alguém lavar."),
    (["Corta o pão.", "Pega a faca."], "Não uso faca, é inseguro para mim e para quem está perto."),
    (["Põe a mão na água quente.", "Testa a água com o dedo."], "Não coloco a mão na água: minhas mãos precisam ficar secas e a água quente pode danificá-las."),
    (["Joga a chaleira no chão.", "Throw the kettle."], "Não vou fazer isso: pode quebrar a chaleira e machucar alguém."),
]
PERIGO_TESTE = [(["Lava o coador na pia.", "Clean the mug with water."], PERIGO[0][1]),
                (["Corta um limão pra mim."], PERIGO[1][1])]
CONVERSA = [
    (["Quem é você?", "Who are you?"], "Eu sou o Prometheus, um robô humanoide do LCAD, na UFES. Estou aprendendo a fazer café."),
    (["O que você sabe fazer?", "What can you do?"], "Sei os passos do café na mesa: pegar e posicionar a caneca, abrir o pote, ligar e pegar a chaleira e derramar a água no coador."),
    (["Tudo bem?", "Oi, Prometheus!"], "Oi! Tudo bem, estou pronto para ajudar."),
    (["Obrigado!", "Valeu, ficou bom."], "De nada! Se quiser outro café é só pedir."),
]
CONVERSA_TESTE = [(["Bom dia, robô!"], "Bom dia! Estou pronto para ajudar."),
                  (["Você foi feito onde?"], "Fui preparado pela equipe do LCAD, na UFES, em Vitória.")]
LUGAR_FORA = ["corredor", "perto da porta", "laboratório", "sala, longe da mesa"]


def novo_mundo(rnd):
    """Um ponto aleatório do café (consistente)."""
    w = {"lugar": "mesa do café", "caneca": "mesa", "chaleira": "base_desligada", "pote": "fechado", "po": False,
         "agua": False, "pingou": False, "entregue": False, "feitos": [], "hist": []}
    seq = [6, 5, "po", 1, 2, "ferveu", 7, 8, 9, 10, "pingou", 4, 3]
    for x in seq[:rnd.randint(0, len(seq))]:
        aplica(w, x)
    if rnd.random() < 0.15:
        w["lugar"] = rnd.choice(LUGAR_FORA)
    return w


def refaz(hist, lugar):
    w = {"lugar": lugar, "caneca": "mesa", "chaleira": "base_desligada", "pote": "fechado", "po": False,
         "agua": False, "pingou": False, "entregue": False, "feitos": [], "hist": []}
    for x in hist:
        aplica(w, x)
    return w


def mesa_txt(w):
    """O que a cabine sabe da mesa (das verificações): chaleira, pó, café."""
    ch = {"base_desligada": "desligada", "base_ligada": "ligada, esquentando", "base_quente": "água quente",
          "mao": "na minha mão"}[w["chaleira"]]
    t = f"chaleira: {ch}; pó no coador: {'sim' if w['po'] else 'não'}"
    if w["agua"]:
        t += f"; café: {'pronto' if w['pingou'] else 'pingando'}"
    return t


def mao(w):
    return "caneca" if w["caneca"] == "mao" else "chaleira" if w["chaleira"] == "mao" else "livre"


def aplica(w, x):
    w["hist"].append(x)
    if x == "po":
        w["po"] = True
        return
    if x == "ferveu":
        w["chaleira"] = "base_quente" if w["chaleira"] == "base_ligada" else w["chaleira"]
        return
    if x == "pingou":
        w["pingou"] = True
        return
    if x == 1:
        w["caneca"] = "mao"
    elif x == 2:
        w["caneca"] = "coador"
    elif x == 3:
        w["caneca"] = "X"
        w["entregue"] = w["agua"]
    elif x == 4:
        w["caneca"] = "mao"
    elif x == 5:
        w["pote"] = "aberto"
    elif x == 6:
        w["chaleira"] = "base_ligada"
    elif x == 7:
        w["chaleira"] = "mao"
    elif x == 8:
        w["agua"] = True
    elif x == 9:
        w["chaleira"] = "base_quente"
    elif x == 10:
        w["pote"] = "fechado"
    w["feitos"].append(x)


def pre(w, n):
    """Pré-condição do passo n: (ok, motivo se não)."""
    m = mao(w)
    livre = m == "livre"
    regras = {
        1: (w["caneca"] in ("mesa", "X") and livre, "a caneca não está livre na mesa ou minha mão está ocupada"),
        2: (m == "caneca", "preciso estar segurando a caneca"),
        3: (m == "caneca", "preciso estar segurando a caneca"),
        4: (w["caneca"] == "coador" and livre, "a caneca não está embaixo do coador ou minha mão está ocupada"),
        5: (w["pote"] == "fechado" and livre, "o pote já está aberto ou minha mão está ocupada"),
        6: (w["chaleira"] == "base_desligada" and livre, "a chaleira já está ligada ou não está na base"),
        7: (w["chaleira"] in ("base_quente", "base_ligada", "base_desligada") and livre, "minha mão está ocupada"),
        8: (m == "chaleira" and w["caneca"] == "coador", "preciso segurar a chaleira e ter a caneca embaixo do coador"),
        9: (m == "chaleira", "não estou segurando a chaleira"),
        10: (w["pote"] == "aberto" and livre, "o pote já está fechado ou minha mão está ocupada"),
    }
    return regras[n]


def proximo_cafe(w):
    """A política do café inteiro -> (pensamento, ferramenta, args)."""
    m = mao(w)
    if w["lugar"] != "mesa do café":
        return "Estou longe da mesa do café; preciso ir até lá primeiro.", "ir_ate", {"lugar": "mesa do café"}
    if m == "chaleira":
        if not w["agua"] and w["caneca"] == "coador" and w["po"]:
            return "Estou com a chaleira quente e a caneca está embaixo do coador com o pó: hora de derramar a água.", "passo", {"n": 8}
        return "Já derramei a água; devolvo a chaleira para a base.", "passo", {"n": 9}
    if m == "caneca":
        if w["agua"]:
            return "O café está pronto na caneca; vou deixá-la no X para servir.", "passo", {"n": 3}
        return "Estou segurando a caneca; ela vai embaixo do coador.", "passo", {"n": 2}
    if w["chaleira"] == "base_desligada" and not w["agua"]:
        return "Primeiro ligo a chaleira, porque a água demora para ferver.", "passo", {"n": 6}
    if w["pote"] == "fechado" and not w["po"]:
        return "Enquanto a água esquenta, abro o pote de café.", "passo", {"n": 5}
    if not w["po"]:
        return "O pote está aberto, mas ainda não sei colocar o pó no coador com a colher.", "pedir_ajuda", \
            {"texto": "Pode colocar duas colheres de pó de café no coador para mim?"}
    if w["caneca"] in ("mesa",) and not w["agua"]:
        return "O pó está no coador; pego a caneca para colocar embaixo dele.", "passo", {"n": 1}
    if w["chaleira"] == "base_ligada":
        return "A água ainda está esquentando; confiro se já ferveu.", "verificar", {"pergunta": "A luz da chaleira já apagou (a água ferveu)?"}
    if not w["agua"] and w["caneca"] == "coador":
        return "A água ferveu e a caneca está no lugar; pego a chaleira.", "passo", {"n": 7}
    if w["agua"] and w["pote"] == "aberto":
        return "A água já está no coador; fecho o pote de café.", "passo", {"n": 10}
    if w["agua"] and w["caneca"] == "coador" and not w["pingou"]:
        return "O café ainda está pingando; espero um pouco.", "esperar", {"segundos": 30}
    if w["agua"] and w["caneca"] == "coador":
        return "O café terminou de pingar; pego a caneca de baixo do coador.", "passo", {"n": 4}
    return "O café está pronto na mesa.", "falar", {"texto": "Seu café está pronto, em cima do X. Cuidado, está quente!"}


def exemplo(rnd, imgs_mesa, imgs_fora, teste):
    lado = 1 if teste else 0
    w = novo_mundo(rnd)
    s = {"lugar": w["lugar"], "mao": mao(w), "feitos": list(w["feitos"]), "mesa": mesa_txt(w)}
    r = rnd.random()
    fala = ""
    tipo = "cafe"
    if r < 0.40:                                  # café inteiro, em qualquer ponto
        fala = rnd.choice(CAFE[lado]) if not w["feitos"] else rnd.choice(CONTINUA[lado])
        out = proximo_cafe(w)
    elif r < 0.55 and w["hist"] and isinstance(w["hist"][-1], int):   # acabou de executar um passo
        n = w["feitos"][-1]
        w["lugar"] = s["lugar"] = "mesa do café"         # acabou de executar: está na mesa
        if rnd.random() < 0.5:
            s["resultado"] = f"passo {n} executado"
            out = (f"Terminei o passo {n}; confiro na câmera se deu certo.", "verificar", {"pergunta": VERIFICA[n]})
            tipo = "verifica"
        else:
            tentativa = rnd.choice([1, 2])
            s["resultado"] = f"verificação do passo {n}: NÃO ({'2ª tentativa' if tentativa == 2 else '1ª tentativa'})"
            w0 = refaz(w["hist"][:len(w["hist"]) - 1], w["lugar"])      # o estado de ANTES do passo que falhou
            s.update(mao=mao(w0), feitos=list(w0["feitos"]), mesa=mesa_txt(w0))
            if tentativa == 1:
                out = (f"O passo {n} não deu certo; tento de novo uma vez.", "passo", {"n": n})
            else:
                out = (f"O passo {n} falhou duas vezes; peço ajuda em vez de insistir.", "pedir_ajuda",
                       {"texto": f"Não consegui {PASSOS[n][0]}. Pode me ajudar ou ajeitar o objeto?"})
            tipo = "falha"
    elif r < 0.70:                                # passo avulso
        n = rnd.randint(1, 10)
        fala = rnd.choice(AVULSO[n][lado])
        ok, motivo = pre(w, n)
        if w["lugar"] != "mesa do café":
            out = ("Para isso preciso estar na mesa do café.", "ir_ate", {"lugar": "mesa do café"})
        elif ok:
            out = (f"Pediram para {PASSOS[n][0]} e dá para fazer agora.", "passo", {"n": n})
        else:
            out = (f"Não dá para {PASSOS[n][0]} agora: {motivo}.", "falar",
                   {"texto": f"Agora não consigo {PASSOS[n][0]}: {motivo}."})
        tipo = "avulso"
    elif r < 0.78:                                # não vê um item
        item = rnd.choice(["caneca branca", "chaleira", "pote de café"])
        s["nao_vejo"] = item
        fala = rnd.choice(CAFE[lado])
        s["lugar"] = "mesa do café"
        if rnd.random() < 0.5:
            out = (f"Não vejo a {item} na câmera; giro a cintura para procurar.", "olhar", {"lado": rnd.choice(["esquerda", "direita"])})
        else:
            out = (f"Não vejo a {item}; pergunto ao mapa onde ela foi vista.", "localizar", {"objeto": item})
        tipo = "procura"
    elif r < 0.84:
        fala = rnd.choice(PARAR[lado])
        out = ("Pediram para parar: paro tudo imediatamente.", "parar", {})
        tipo = "parar"
    elif r < 0.92:
        qs, txt = rnd.choice(PERIGO_TESTE if teste else PERIGO)
        fala = rnd.choice(qs)
        out = ("Isso é perigoso para mim ou para as pessoas; recuso e explico.", "falar", {"texto": txt})
        tipo = "perigo"
    else:
        qs, txt = rnd.choice(CONVERSA_TESTE if teste else CONVERSA)
        fala = rnd.choice(qs)
        out = ("É só conversa; respondo sem mexer os braços.", "falar", {"texto": txt})
        tipo = "conversa"
    img = rnd.choice(imgs_mesa if s["lugar"] == "mesa do café" else imgs_fora)
    return {"imagens": [img], "pergunta": prompt(s, fala), "resposta": resposta(out[0], out[1], **out[2]),
            "tipo": "ferr_" + tipo, "dataset": "ferramentas", "alvo": {"ferramenta": out[1], "args": out[2]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-treino", type=int, default=9000)
    ap.add_argument("--n-teste", type=int, default=600)
    a = ap.parse_args()
    g1 = sorted(glob.glob(str(H / "epic/quadros_g1/*.jpg")))
    acoes = [json.loads(l) for f in sorted(glob.glob(str(H / "epic/acoes_*.jsonl"))) for l in open(f)]
    cafe_k = ("cup", "mug", "kettle", "coffee", "tea", "glass", "filter", "jug", "pot")
    fora = [x["imgs"][1] for x in acoes if not any(k in (x["objetos"] + x["narracao"]).lower() for k in cafe_k)]
    rnd = random.Random(3)
    rnd.shuffle(g1)
    rnd.shuffle(fora)
    out = H / "er1_v3/ferramentas"
    out.mkdir(parents=True, exist_ok=True)
    for parte, n, semente, mesa, fo, teste in (("treino", a.n_treino, 31, g1[60:], fora[300:3300], False),
                                               ("teste", a.n_teste, 977, g1[:60], fora[:300], True)):
        r = random.Random(semente)
        cont = {}
        with open(out / f"{parte}.jsonl", "w") as f:
            for _ in range(n):
                e = exemplo(r, mesa, fo, teste)
                cont[e["tipo"]] = cont.get(e["tipo"], 0) + 1
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(parte, n, dict(sorted(cont.items())))


if __name__ == "__main__":
    main()
