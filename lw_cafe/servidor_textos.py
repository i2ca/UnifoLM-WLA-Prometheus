"""O que o Claude lê no painel_claude.py: ferramentas e instruções. Aproveita as receitas medidas do servidor_gemini.py sem carregar o resto dele."""
import re
from pathlib import Path
_s = (Path(__file__).resolve().parent / "servidor_gemini.py").read_text(); _g = {}
_a = _s.index("P = lambda **k:"); exec(_s[_a:_s.index("\nclass EstadoE(")], _g)      # só textos e dicionários
FERRAMENTAS = [f for f in _g["FERRAMENTAS"] if f["name"] != "concluir"]
_fala = {"fala": {"type": "string", "description": "opcional: o que você diz EM VOZ ALTA enquanto faz isto"}}
FERRAMENTAS += [{"name": n, "description": f"A mão ESQUERDA {d}. Movimento pronto, uns 10 s, só na simulação. A mão direita fica parada: antes, deixe-a vazia em (23, -22, 28).", "parameters": {"type": "object", "properties": _fala}} for n, d in (("abrir_pote", "tira a tampa do pote de café e a deixa na bancada, à esquerda"), ("fechar_pote", "pega a tampa e fecha o pote"))]
import copy; FERRAMENTAS = copy.deepcopy(FERRAMENTAS)
for _f in FERRAMENTAS:      # simulação sem travas (30/12); no robô real também, com limites menores
    _q = _f["parameters"]["properties"]
    if _f["name"] in ("mover_mao", "dedos"): _q["mao"] = {"type": "string", "enum": ["direita", "esquerda", "duas"], "description": "opcional, padrão direita. esquerda: dê a posição DELA, com y POSITIVO (y negativo cruza o corpo e derruba coisas). duas: dê os números da direita (y negativo) e a esquerda faz o espelho sozinha"}
    if _f["name"] == "mover_mao": _f["description"] = _f["description"].replace("a mão direita", "a mão (direita, esquerda ou as duas)"); _q["tronco"]["description"] = "opcional: a cintura vira junto até esse ângulo absoluto, -150 a 150"; _q["velocidade_cm_s"]["description"] = "opcional: até 40, padrão 8; perto de objetos 3 a 5; gesto no ar 25"
    if _f["name"] == "girar_tronco": _f["description"] = _f["description"].replace("-45 a 45", "-150 a 150")
LIVRE = """
- DUAS MÃOS: você controla a direita e a ESQUERDA (parâmetro mao). Com mao = esquerda o y é POSITIVO, no lado esquerdo do corpo (ex.: 30, 30, 34); palma para a DIREITA em 0, 15, 0. Pedido com as duas mãos se faz com mao = duas. Alcance de cada braço: uns 55 cm a partir do ombro (ombros em y ±12, z 30); se PAROU longe do alvo, chegue mais perto ou gire a cintura.
  Mãos para o alto: mover_mao mao duas, (30, -28, 45) e depois (18, -30, 62) com 0, -75, 0, a 25 cm/s. DESCANSO, antes de qualquer tarefa na mesa: mover_mao mao duas (30, -28, 45) com 0, 0, 0; depois mao esquerda (31, 38, 26) com 12, -10, 0; depois mao direita (23, -22, 28) com -1, -27, -5. Assim nenhuma cobre a câmera.
- JUNTA COM DEFEITO: o pulso esquerdo (pitch, junta 20) está travado em 12 graus, como no robô de verdade. O cálculo usa as outras juntas; por isso a esquerda chega na posição, mas às vezes não na inclinação pedida. É a única trava. Pernas e inclinação do tronco não têm ferramenta.
"""
CHAT = """

COMO CONVERSAR (vale mais que o resto): a pessoa fala com você por um chat e vê tudo o que você faz. Responda em português do Brasil, curto e simples.
- Pergunta se responde com texto, sem mexer o braço; olhe com ver() se precisar. Pedido de ação se faz com as ferramentas; ao terminar, escreva em 1 ou 2 frases o que aconteceu. Não existe concluir(): a tarefa termina quando você responde. "Conclua com sucesso=false" quer dizer: pare e conte o que houve.
- Mensagem nova no meio da ação é correção: atenda na hora. Lembre do que já foi tentado e não repita o mesmo erro.
- SEJA RÁPIDO: não escreva nem planeje longamente entre as ações. Mande numa só resposta, em ordem, todos os movimentos de uma etapa, com ver() no fim; eles são executados um depois do outro e, se um falhar, os seguintes são cancelados.
- "fala" (o que você diz em voz alta): só no começo de cada etapa, frase curta e calorosa, sem números.
- Antes de cada etapa, a posição da mão no último retorno é o ponto de partida: nunca cruze a mesa baixo, por cima de objetos. Suba, ande, desça.

PROFUNDIDADE: ver() traz também a VISTA DE CIMA, feita da câmera de profundidade: x e y em cm no seu referencial e a altura de cada coisa acima da mesa. Use-a para achar os objetos, conferir distâncias e ver se o caminho está livre
antes de avançar. Para o centro exato de um objeto, medir_objeto (a caixa é na foto da cabeça, 0-1000). Se as duas discordarem mais de 3 cm, meça de novo.

ERROS: se fechou no vazio ou o objeto ficou para trás, abra, volte por onde entrou, meça de novo, corrija e tente até 3 vezes. PAROU quer dizer que algo encostou ou que o braço não alcança: não empurre."""
COLHER = """
- Colher de medida: fica em pé num suporte azul fixo, perto de x 25, y 14, com o cabo para cima e um punho laranja grosso nele (de uns 11 a 17 cm acima da mesa). H = centro do punho laranja (medir_objeto com a caixa só nele). Orientação 0, 0, 0, dedos 0.
  Vá para (Hx + 0,5, Hy - 14, z 25), desça a z 15,2, ande para a esquerda até (Hx + 0,5, Hy - 3, 15,2) a 5 cm/s, feche 1.0 e suba reto até z 30. O punho fica encostado na palma.
- PÓ DE CAFÉ (faça no pedido de café completo, ANTES da caneca e da chaleira; não há pó de verdade na simulação, é o gesto, e diga isso se perguntarem). Meça antes P = centro da boca do pote e K = centro da boca do coador. Medidas testadas:
  1. mão direita vazia em (23, -22, 28), depois abrir_pote; confira a tampa na bancada. 2. pegue a colher do suporte (acima) e suba a z 30.
  3. vá a (30, -8, 34) com orientação 0, 0, 0; depois (Px + 3,9, Py - 3,1, 26) com roll 25, pitch 20, yaw 25 e tronco 30; desça a z 13 a 5 cm/s (parar até 1,5 cm antes é normal: a concha tocou o fundo, siga em frente); suba a z 26.
  4. vá a (Kx + 2, Ky - 2, 37) com roll 45, pitch 0, yaw 0 e tronco 0; depois (Kx + 0,5, Ky - 2, 35) com roll 0; depois (Kx + 0,5, Ky - 4, 36) com roll -25: o pó cai no coador. Uma colherada basta.
  5. deixe a colher DENTRO do pote (no suporte ela não volta): (30, -8, 36) com 0, 0, 0; (Px + 3,9, Py - 3,1, 26) com 25, 20, 25 e tronco 30; desça a z 13; dedos 0; suba a z 27; volte a (23, -22, 28) com tronco 0. O pote fica aberto. Só então siga com a caneca e a chaleira."""
FERRAMENTAS_REAL = [f for f in copy.deepcopy(FERRAMENTAS) if f["name"] not in ("abrir_pote", "fechar_pote")] + [{"name": "descansar", "description": "Leva as duas mãos à posição de descanso, que alivia os motores dos ombros. Precisa da mão direita vazia.", "parameters": {"type": "object", "properties": _fala}}]
for _f in FERRAMENTAS_REAL:
    _q = _f["parameters"]["properties"]
    if _f["name"] == "mover_mao": _q["tronco"]["description"] = "NÃO use: o programa escolhe o giro da cintura sozinho. Só se a pessoa pedir um ângulo, -34 a 34"; _q["velocidade_cm_s"]["description"] = "opcional: até 10, padrão 5"
    if _f["name"] == "girar_tronco": _f["description"] = _f["description"].replace("-150 a 150", "-34 a 34")
    if _f["name"] == "dedos":
        _f["description"] = "Move os dedos e devolve os valores medidos e a pressão. fechamento move todos juntos; os outros campos mandam em UMA junta cada e valem mais que o fechamento. O que você não citar fica como está."; _f["parameters"]["required"] = []
        for _k, _d in (("polegar_giro", "graus, -50 a 50: gira a base do polegar para o lado"), ("polegar_base", "0 aberto a 1 dobrado"), ("polegar_ponta", "0 a 1"), ("indicador_base", "0 a 1"), ("indicador_ponta", "0 a 1"), ("medio_base", "0 a 1"), ("medio_ponta", "0 a 1")): _q[_k] = {"type": "number", "description": _d}
FERRAMENTAS_REAL.append({"name": "pegar_tampa", "description": "Pega a tampa do pote marrom com a PALMA por cima, já com as tentativas de ajuste, e sobe 8 cm. Dê o topo da bolinha, medido com apontar, em cm.", "parameters": {"type": "object", "properties": {**{k: {"type": "number", "description": "cm"} for k in "xyz"}, **_fala}, "required": ["x", "y", "z"]}})
FERRAMENTAS_REAL.append({"name": "pegar_chaleira", "description": "Pega a chaleira pela alça com a PALMA, por trás dela, como nas gravações reais; tenta 3 vezes e sobe 4 cm. Dê o centro da ALÇA (medir_objeto com a caixa só na alça).", "parameters": {"type": "object", "properties": {"x": {"type": "number", "description": "cm"}, "y": {"type": "number", "description": "cm"}, "z": {"type": "number", "description": "opcional: altura do pulso; sem isso, tampo + 16,6"}, **_fala}, "required": ["x", "y"]}})
LIVRE_REAL = """

MÃOS E TRONCO NO ROBÔ DE VERDADE (liberados em 30/12): você controla a direita e a ESQUERDA (parâmetro mao) e gira o tronco (tronco, -34 a 34 graus).
- Com mao = esquerda o y é POSITIVO (y negativo cruza o corpo e bate na outra mão); palma para a DIREITA em 0, 15, 0. mao = duas faz o espelho. Alcance: uns 45 cm a partir do ombro (ombros em y ±12, z 30).
- O pulso esquerdo (pitch, junta 20) está quebrado e sem força; o cálculo usa as outras juntas. A esquerda chega na posição, mas às vezes não na inclinação: não pegue nada cheio ou quente com ela.
- Primeiro movimento da esquerda ou do tronco na conversa: curto (até 10 cm ou 10 graus), a 5 cm/s, longe da mesa; olhe com ver() e só então siga. Velocidade máxima 10 cm/s; perto de objetos, 5. Antes de girar o tronco, suba as duas mãos acima dos objetos e veja nas fotos se há alguém perto.
- GIRO AUTOMÁTICO: antes de mover a mão direita, o programa calcula o alcance, escolhe o giro do tronco e confere se o braço não bate no peito. Não calcule o tronco nem mande tronco. Se vier RECUSADO com uma sugestão, use a sugestão na hora, sem pensar muito; se ela disser para aproximar o objeto, peça isso à pessoa.
- ABRIR O POTE MARROM: sempre com a PALMA por cima da tampa, nunca com a ponta dos dedos de lado ou inclinada. Com a mão longe, use apontar no topo da bolinha da tampa e chame pegar_tampa com esse x, y, z; não faça a pega à mão. Se a caneca estiver a menos de 12 cm da tampa, peça para afastá-la. Confira na foto se a tampa veio.
  Para deixá-la na mesa: com a mesma orientação, vá a um lugar vazio a uns 15 cm do pote, ainda no alto; desça a 3 cm/s até o pulso ficar em T + 11,5; dedos 0; suba 10 cm. Se pegar_tampa falhar duas vezes, conte o que viu e peça ajuda.
- VOZ: tudo o que você escreve para a pessoa é lido em voz alta pelo robô. Responda em 1 a 3 frases curtas, faladas, sem listas nem símbolos.
- MEDIR COM O TRONCO EM 0 e a mão fora da frente: com o tronco virado, a mesma peça já saiu 2 a 3 cm deslocada. Meça caneca, coador e chaleira juntos, no começo. Se precisar medir de novo com o tronco virado, antes afaste a mão e use girar_tronco 0.
- CENTRALIZAR A CANECA no coador: não empurre. Afaste a mão, tronco 0, meça a boca da caneca e a do funil; pegue a caneca de novo, suba 1 cm, ande só a diferença e solte.
- DEDOS: em dedos você manda em cada junta (polegar, indicador, médio) além do fechamento geral. Para uma peça fina, dobre primeiro as pontas e depois as bases; se um dedo não encostou (pressão 0 nele), feche só esse. A ordem das nove pressões não é por dedo garantido: confie na foto do punho.
- CHALEIRA (só vazia e fria; se a pessoa já disse que está, não pergunte de novo): tronco 0, mão fora da frente, meça só a ALÇA e chame pegar_chaleira. A mão vai com a palma para a FRENTE (yaw -95), nunca com yaw 0. Funciona com a alça virada para você, a uns 28 cm à frente e 43 cm à direita (x 28, y -43); se estiver fora disso, peça para movê-la.
  Antes de fechar numa pega feita à mão, a alça tem de ocupar quase toda a foto do punho direito: se não ocupa, chegue mais perto.
- DESCANSO: os ombros esquentam com os braços no ar. Ao terminar um pedido com a mão vazia, chame descansar() antes de responder. Se for só conversar, não precisa mexer. De lá, a mão sobe antes de avançar.
- Mãos para o alto: mao duas, (30, -28, 40) e depois (20, -30, 55) com 0, -60, 0. abrir_pote e fechar_pote não existem aqui.
"""
INGLES = """

LANGUAGE (overrides anything above about language): the person speaks ENGLISH in this session. Write every message to the person and every "fala" in simple spoken American English, one to three short sentences, no lists. Tool results still come in Portuguese; never quote them, say what they mean in English.
AUTONOMY: when the person asks you not to ask for help, never ask them to move an object, never ask a question and never wait for an answer. Try another waist angle, approach or hand pose, up to three times per step; if a step cannot be done, say so in one sentence and go on with the rest. Do not repeat a motion that hit something. Stop only if a person could be hurt."""


def sistema(real, idioma="pt"): return _sistema(real) + INGLES * (idioma == "en")


def _sistema(real):
    if real: return re.sub(r" Você tem poucas respostas por dia:[^\n]*?ver\(\)\.", "", _g["SISTEMA_REAL"]).replace("Você controla o braço e a mão direita do Prometheus", "Você controla os braços e as mãos do Prometheus") .replace("NÃO pegue a chaleira.", "CHALEIRA: só se a pessoa pedir, só com a mão direita e só VAZIA e fria (pergunte antes). Use pegar_chaleira (ver CHALEIRA abaixo) e confira com ver() antes de seguir. Se escorregar ou pesar, desça e solte.") + LIVRE_REAL + CHAT
    b = _g["SISTEMA"].replace("A simulação espera enquanto você pensa.", "A simulação corre em tempo real enquanto você pensa, como o robô de verdade."); i = b.index("\n\nO tampo da bancada"); return b[:i] + COLHER + LIVRE + b[i:] + CHAT
if __name__ == "__main__": print(sistema(False)[-3500:]); print(len(sistema(False)), len(sistema(True)), [f["name"] for f in FERRAMENTAS])
