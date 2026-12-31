"""O Gemini Robotics-ER 2 no lugar do WLA, SÓ na simulação (29/12/2026). Fala o protocolo do WLA: o gera_dataset.py --wla ws://127.0.0.1:8631 não sabe a diferença.
Reusa o corpo do servidor_opus.py (alvos da mão -> trechos de 1 s, câmera -> pontos 3D, desenho da mão) e troca o cérebro: a API do Google com ferramentas.
O relógio é o da SIMULAÇÃO, que espera parada enquanto o Gemini pensa: a demora da rede não gasta o tempo da tarefa.
    bash gemini.sh "pegar a caneca" 1        (precisa de ~/.config/gemini_key; --ensaio testa tudo sem chave e sem internet)"""
import re
import argparse, base64, hashlib, json, os, queue, subprocess, sys, tempfile, threading, time, types, uuid, wave
from pathlib import Path
import cv2
import numpy as np
AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent; sys.path[:0] = [str(AQUI / "wla"), str(RAIZ / "lerobot-ext/wla"), str(AQUI / "treino"), str(AQUI), str(RAIZ / "third_party/unifolm-wla/model_server/tools")]
import msgpack_numpy
_t = types.ModuleType("tools"); _t.msgpack_numpy = msgpack_numpy; sys.modules["tools"] = _t      # o servidor_opus espera a pasta do unifolm-wla
try:
    import websockets.asyncio.server  # noqa: F401
except ImportError:      # o ambiente do Isaac tem o websockets 12: o mesmo serve() mora em outro lugar
    import websockets.server as _w; sys.modules["websockets.asyncio"] = types.ModuleType("websockets.asyncio"); sys.modules["websockets.asyncio.server"] = sys.modules["websockets.asyncio"].server = _w
import servidor_opus as O
from cameras_prometheus import CAMERAS
from scipy.spatial.transform import Rotation

MODELO, URL = "gemini-robotics-er-2-preview", "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"


class Relogio:
    """time.time/sleep contados em quadros da simulação."""
    strftime = staticmethod(time.strftime)

    def __init__(self): self.t = 1000.0
    def time(self): return self.t

    def sleep(self, s):
        fim, antes, real = self.t + s, self.t, time.time()
        while self.t < fim:
            time.sleep(.004)
            if self.t != antes: antes, real = self.t, time.time()
            if time.time() - real > 30: raise RuntimeError("a simulação parou de consultar")


REAL = "--real" in sys.argv      # robô de verdade (gemini_real.sh): relógio de parede, câmera D435i e travas
AQUECE = "--painel_chat" in sys.argv and not REAL      # a 1ª cena de cada Isaac aberto tem o contato ruim (tampa: falhou 4 de 8; da 2ª em diante, 0 de 16): é descartada sozinha
if REAL: REL = time
else: REL = Relogio(); O.time, O.HZ = REL, 30.0
TRAVADO = "--com_travas" in sys.argv      # robô real como até 30/12: só a mão direita, 5 cm/s, tronco parado
DEDOS7 = ("polegar_giro", "polegar_base", "polegar_ponta", "indicador_base", "indicador_ponta", "medio_base", "medio_ponta")      # cada junta da Dex3
GIRO_MAX = 34 if REAL else 150      # graus da cintura: no robô, o máximo do executor (--cintura-yaw-max 0.6); na simulação, o fim da junta
P = lambda **k: {"type": "object", "properties": k, "required": [n for n, v in k.items() if "opcional" not in v.get("description", "")]}
N = lambda d: {"type": "number", "description": d}
FERRAMENTAS = [
    {"name": "ver", "description": "Imagem atual da câmera da cabeça (mão direita medida em vermelho, alvo em verde) e o estado da mão.", "parameters": {"type": "object", "properties": {}}},
    {"name": "apontar", "description": "Converte um ponto da imagem da cabeça na posição 3D x, y, z (cm) da superfície vista ali, pela profundidade.",
     "parameters": P(y=N("linha do ponto, normalizada 0-1000 (0 = topo)"), x=N("coluna do ponto, normalizada 0-1000 (0 = esquerda)"))},
    {"name": "medir_objeto", "description": "Mede um objeto inteiro: dê a caixa dele na imagem (0-1000) e receba o centro x, y do topo e as alturas (cm). Melhor que apontar para caneca, coador e chaleira.",
     "parameters": P(y_min=N("topo da caixa"), x_min=N("esquerda da caixa"), y_max=N("base da caixa"), x_max=N("direita da caixa"))},
    {"name": "esperar", "description": "Fica parado esses segundos (a água caindo).", "parameters": P(segundos=N("0,5 a 5"))},
    {"name": "mover_mao", "description": "Leva a mão direita em linha reta até x, y, z (cm) e espera chegar. Com roll/pitch/yaw a mão vai girando junto até essa orientação.",
     "parameters": P(x=N("frente, cm"), y=N("esquerda +, direita -, cm"), z=N("cima, cm"), roll=N("graus, opcional"), pitch=N("graus, opcional"), yaw=N("graus, opcional"), tronco=N("opcional: a cintura vira junto até esse ângulo absoluto, -45 a 45"), velocidade_cm_s=N("opcional: 1 a 8, padrão 8; perto de objetos 3"))},
    {"name": "girar_tronco", "description": "Gira a cintura até esse ângulo absoluto (+ esquerda, - direita, -45 a 45 graus).", "parameters": P(graus=N("graus"))},
    {"name": "dedos", "description": "Fecha a mão direita até esse valor (0 aberta, 1 fechada) e devolve os dedos medidos e a pressão.", "parameters": P(fechamento=N("0 a 1"))},
    {"name": "concluir", "description": "Termina a tarefa; a mão fica onde está.", "parameters": P(sucesso={"type": "boolean"}, resumo={"type": "string"})}]
for _f in FERRAMENTAS: _f["parameters"]["properties"]["fala"] = {"type": "string", "description": "opcional: o que você diz EM VOZ ALTA enquanto faz isto"}
CONVERSA = """

Você é também uma presença simpática na cozinha: converse com a pessoa em português do Brasil, em voz alta, usando o parâmetro "fala" das ferramentas.
- Fale como gente: frases curtas (até 14 palavras), informais e calorosas, sem números, coordenadas nem termos técnicos. Nada de emoji.
- Na primeira ação, responda ao pedido. Depois fale no começo de cada etapa (pegar a caneca, pôr no coador, pegar a chaleira, derramar, devolver a chaleira, tirar a caneca) e no concluir, entregando o café. Nas outras ações, fique calado.
- Só diga o que está mesmo acontecendo; se algo der errado, diga com bom humor e corrija.
- IMPORTANTE: você tem poucas respostas (umas 12 para tudo). Mande TODAS as chamadas de uma etapa na MESMA resposta, em ordem, uma depois da outra; elas são executadas em sequência. Etapas: 1) medir caneca e coador; 2) pegar a caneca,
  levantar e pôr no coador até a mão sair, tudo na mesma resposta, com ver() no fim; 3) conferir na foto se ela está em pé embaixo do funil; 4) pegar a chaleira até levantar, com ver(); 5) derramar inteiro; 6) devolver a chaleira, com ver(); 7) medir a caneca de novo; 8) tirar a caneca e pôr na
  bancada, com ver(); 9) concluir."""
CONVERSA_REAL = CONVERSA[:CONVERSA.index("- Na primeira ação")] + "- Na primeira ação, responda ao pedido. Depois fale no começo de cada etapa e no concluir. Nas outras ações, fique calado.\n- Só diga o que está mesmo acontecendo; se algo der errado, diga com bom humor."
SISTEMA = """Você controla o braço e a mão direita do Prometheus, um humanoide Unitree G1 com mão Dex3 de três dedos, em SIMULAÇÃO, em pé diante de uma bancada de café.
Você dá alvos para a mão; um controlador leva o braço até lá. A simulação espera enquanto você pensa.

Referencial da pelvis, em cm: x para a FRENTE, y para a ESQUERDA (a direita é negativa), z para CIMA. A posição da mão é a do PULSO; esse ponto já é o meio da palma, e a ponta dos dedos abertos fica uns 10 cm à frente dele.
Orientação (roll, pitch, yaw) em graus: 0, 15, 0 = mão em pé, dedos para a frente, palma virada para a ESQUERDA. yaw -90 = dedos para a direita.

Pegas que funcionam (medidas nesta bancada; use a posição que VOCÊ medir do objeto):
- Caneca branca: orientação 0, 15, 0, mão aberta. Seja C o centro da caneca. Vá para (Cx - 13, Cy - 9, z 21); desça ali até z 7,5; avance em linha reta até (Cx - 3, Cy - 9, 7,5), com a caneca à esquerda da palma;
  encoste andando para a esquerda até (Cx - 3, Cy - 7, 7,5); feche 1.0, confira a pressão e suba 12 cm. Descer direto ao lado da caneca bate na chaleira, que fica à direita.
  Com a caneca presa, o pulso fica em (Cx - 3, Cy - 7) e z = 7,5 + altura da caneca: para levar a caneca até um lugar, some esse deslocamento.
- Pôr a caneca no coador (K = centro do funil, medido pela boca dele; a haste fica à esquerda e atrás): orientação -4, 7, 8. Vá para (Kx - 13, Ky - 11,5, z 15), desça a 11,6, deslize a 5 cm/s até (Kx - 1, Ky - 7, 11,6), desça a 4 cm/s até z 8,2,
  abra os dedos (0), afaste para (Kx - 1, Ky - 9, 8,5), recue para (Kx - 13, Ky - 11, 9,5) e suba a z 20. A caneca entra por baixo do funil, nunca por cima.
- Pegar a chaleira (na base elétrica, à direita, com a alça virada para você; a posição varia uns 2 cm: MEÇA a alça, não decore): se a mão esquerda estiver liberada, antes suba-a para (31, 38, 42), senão ela varre a mesa quando o tronco vira.
  Recue a direita para (23, -22, 28) com orientação -1, -27, -5, tronco 0, dedos 0. Depois, com orientação 0, 0, -95 e tronco -43 no mesmo mover_mao, vá para (20, -28, 34); depois (10,5, -35, 33); depois (10,5, -37, 18): a mão fica ATRÁS da alça, sem encostar.
  Chame ver e use medir_objeto com a caixa só na ALÇA preta inteira (a parte fora do corpo prateado, em geral perto de x 720-790, y 120-330). A = resultado; deve dar perto de (28,5, -38). Avance devagar (5 cm/s) para G = (Ax - 8, Ay - 0,8, 18).
  Feche 1.0 e suba devagar para (Gx, Gy + 2, 30). Confira na foto se a chaleira saiu da base: "chegou" não prova que ela veio junto.
- Derramar (a mão vira para a frente, o bico aponta para a esquerda e fica 10 cm à esquerda do corpo da chaleira): (Kx, Ky - 42, 27) com orientação 0, 1, -3 e tronco 0; depois (Kx, Ky - 27, 37) com roll -32;
  depois (Kx + 1, Ky - 20,5, 44) com roll -52; depois (Kx + 1, Ky - 19, 45) com roll -56; esperar 2,5 s; volte por (Kx, Ky - 27, 37) com roll -30 e (Kx, Ky - 42, 27) com roll 0.
- Devolver a chaleira à base: (Gx + 0,3, Gy, 30) com orientação 0, 0, -95 e tronco -43; desça a z 18,2 devagar; abra os dedos (0); recue para (10,5, -37, 18), suba para (10,5, -35, 33), vá para (20, -28, 34) e só então volte para (23, -22, 28) com orientação -1, -27, -5 e tronco 0.
- Tirar a caneca do coador: meça a caneca de novo (caixa só na caneca, sem o funil); M = centro dela. Orientação 0, 15, 8. (Mx - 13, My - 9, 21), desça a z 8, (Mx - 3, My - 9, 8), (Mx - 3, My - 7, 8), feche 1.0, suba só até z 11,5,
  saia em diagonal para (Mx - 11, My - 15, 11,5) e então suba para (Mx - 11, My - 21, 21).
- Pôr a caneca na bancada (lugar livre perto de x 34, y -16): pulso em (31, -23, 12) com orientação -2, 6, 0, desça a z 7,5, abra (0), afaste para y -25, recue para x 19 e suba a z 20.

O tampo da bancada está em z = 1. A caneca tem 9 cm de altura e a boca do funil fica em z = 22.
Para fazer o café: caneca no coador, chaleira, derramar, chaleira de volta na base, tirar a caneca e deixar na bancada. Meça a caneca e o coador (boca do funil) antes de começar, com o tronco em 0 e a mão fora da frente.

Como trabalhar:
- Meça com medir_objeto antes de cada pega: ele já devolve o CENTRO. Use os números medidos nas contas das receitas.
- CONFERIR DE VERDADE: depois de soltar ou levantar algo, olhe a foto e procure o objeto. Caneca em pé mostra a boca redonda aberta para cima; se aparece o lado ou o fundo dela, está TOMBADA. Se tombou, caiu ou não está onde devia, NÃO siga
  para a etapa seguinte: diga o que houve e conclua com sucesso=false. Nunca diga que deu certo sem ver na última foto. Não narre como feito o que a foto não mostra.
- A caneca escorrega na mão aos poucos: depois de levantá-la, leve-a ao destino sem parar. O deslize até o coador é a 5 cm/s, nunca mais devagar, senão ela desce, arrasta na mesa e tomba na base do coador.
- Mova em etapas e confira com ver() antes de fechar a mão e depois de levantar; nas etapas de caminho não precisa. Se algo saiu do lugar, meça de novo. O círculo vermelho mostra onde o pulso está na imagem.
- Só feche a mão quando o objeto estiver entre o polegar e os dedos. Se fechou no vazio (pressão perto de zero), abra, recue e corrija.
- Não derrube nem empurre os outros objetos. Uma ação por vez, sem explicar demais.
- Termine com concluir(). Se pegou um objeto, conclua com ele levantado na mão."""


SISTEMA_REAL = """Você controla o braço e a mão direita do Prometheus, um humanoide Unitree G1 DE VERDADE com mão Dex3 de três dedos, em pé diante de uma mesa com objetos de café. Há pessoas por perto: seja cuidadoso.
Você dá alvos para a mão; um controlador leva o braço até lá, devagar.

Referencial da pelvis, em cm: x para a FRENTE, y para a ESQUERDA (a direita é negativa), z para CIMA. A posição da mão é a do PULSO; esse ponto já é o meio da palma, e a ponta dos dedos abertos fica uns 10 cm à frente dele.
Orientação (roll, pitch, yaw) em graus: 0, 15, 0 = mão em pé, dedos para a frente, palma virada para a ESQUERDA.

A altura da mesa muda com a postura do robô: medir_objeto devolve o centro do objeto e T, a altura do tampo ali. SEMPRE meça antes de se aproximar e use T nas contas.
- Pegar a caneca branca: C = centro medido. Orientação 0, 15, 0, dedos 0. Vá por cima para (Cx - 8, Cy - 13, T + 30); desça ali até T + 8; avance em linha reta até (Cx - 3, Cy - 9, T + 8), com a caneca à esquerda da palma;
  encoste andando para a esquerda até (Cx - 3, Cy - 5,5, T + 8); feche 1.0, confira a pressão e suba até T + 19. Se a chaleira estiver no caminho da mão (à direita da caneca), não avance: conclua com sucesso=false e diga isso.
  Com a caneca presa, o pulso fica em (Cx - 3, Cy - 5,5) dela, na altura T + 8.
- Pôr a caneca no coador (K = centro da boca do funil): orientação -4, 7, 8. Vá para (Kx - 13, Ky - 11,5, T + 14), desça a T + 11,8, deslize a 5 cm/s até (Kx - 1, Ky - 5,5, T + 11,8), desça a 4 cm/s até T + 8,8, abra os dedos (0),
  afaste para (Kx - 1, Ky - 9, T + 9), recue para (Kx - 13, Ky - 11, T + 9,5) e suba a T + 19. A caneca entra por baixo do funil.

Como trabalhar:
- Meça UMA vez cada objeto que vai usar, antes de a mão entrar na frente. Se a medida parecer estranha, olhe com ver() e meça de novo.
- CONFERIR DE VERDADE: depois de soltar ou levantar algo, olhe a foto e procure o objeto. Caneca em pé mostra a boca redonda aberta para cima; se aparece o lado ou o fundo dela, está TOMBADA. Se tombou, caiu ou não está onde devia, NÃO siga
  para a etapa seguinte: diga o que houve e conclua com sucesso=false. Nunca diga que deu certo sem ver na última foto. Não narre como feito o que a foto não mostra.
- A caneca escorrega na mão aos poucos: depois de levantá-la, leve-a ao destino sem parar. O deslize até o coador é a 5 cm/s, nunca mais devagar, senão ela desce, arrasta na mesa e tomba na base do coador.
- Mova em etapas; confira com ver() antes de fechar a mão e depois de levantar. O círculo vermelho mostra onde o pulso está na imagem.
- Só feche a mão com a caneca entre o polegar e os dedos. Se fechou no vazio (pressão perto de zero), abra, recue e corrija. Se um movimento responder PAROU, algo encostou: não empurre, olhe.
- NÃO pegue a chaleira. Não encoste nos outros objetos. Você tem poucas respostas por dia: mande numa só resposta, em ordem, os movimentos até encostar na caneca, com ver() no fim; na seguinte, feche, suba e ver(). Se uma ação falhar, as seguintes daquela resposta são canceladas.
- Termine com concluir(). Se pegou um objeto, conclua com ele levantado na mão."""


class EstadoE(O.Estado):
    """A mão esquerda: mesmas contas, lendo as chaves dela."""
    def medido(self):
        with self.trava: o = self.obs
        if o is None: return None
        p, R = O.ee9_para_pR(O.ultimo(o["observation.state.left_ee_6d"])); f = lambda k, v: np.asarray(O.ultimo(o.get(k, v)), float).ravel()
        return {"p": p, "R": R, "dedos": f("observation.state.left_fig6d", np.zeros(6)), "pressao": f("observation.state.left_pressure", None) if "observation.state.left_pressure" in o else None, "lower": f("observation.state.lower_body", None)}


class LadoE:
    """O servidor visto pela mão esquerda: tudo igual, menos o estado e o alvo."""
    def __init__(self, srv): self.srv, self.est = srv, srv.est_e
    def __getattr__(self, n): return getattr(self.srv, n)
    def texto_estado(self): return O.ServidorOpus.texto_estado(self).replace("mão direita", "mão ESQUERDA")


class Controle(O.Controle):
    esq, pronto = None, False

    def _alvo(self, p_m, vel):
        if REAL: return super()._alvo(p_m, vel)
        e = self.srv.est; p0 = e.medido()["p"].copy()      # simulação sem travas (30/12): até 40 cm/s
        with e.trava: e.alvo_p, e.p0, e.t0 = np.asarray(p_m, float), p0, REL.time(); e.vel = float(np.clip(vel or self.srv.a.vel_cm, .5, 40)) / 100
        return f"{self._espera_chegar(15 + np.linalg.norm(e.alvo_p - p0) / e.vel)}. {self.srv.texto_estado()}"

    def _com_esquerda(self, nome, e, mao):
        """mao = esquerda, ou duas (a esquerda espelha a direita: y, roll e yaw trocam de sinal)."""
        s = self.srv
        if self.esq is None: self.esq = Controle(LadoE(s)); self.esq.parar = self.parar
        if mao == "esquerda":
            if "tronco" in e: g = float(e.pop("tronco")); self.gira(g)
            return self.esq.executa(nome, e)
        ee = {k: -float(v) if k in ("y", "roll", "yaw") else v for k, v in e.items() if k != "tronco"}; r = {}
        t = threading.Thread(target=lambda: r.update(e=self.esq.executa(nome, ee)), daemon=True); t.start(); d = Controle.executa(self, nome, e); t.join(40)      # não o do MaoClaude: a fila já está presa por esta chamada
        a, b = str(d), str(r.get("e", "erro: a esquerda não respondeu")); ruim = next((x for x in (a, b) if x.startswith(("PAROU", "erro", "tempo"))), None)
        return (f"{ruim.split(' ')[0]} em uma das mãos. " if ruim else "") + f"DIREITA: {a}\nESQUERDA: {b}"

    def _planeja(self, e):
        """Robô real, mão direita: escolhe o giro do tronco antes de mexer. Devolve a recusa, ou None depois de pôr o giro em e["tronco"]."""
        s = self.srv; m = s.est.medido()
        if s.q_dir is None: return None
        with s.est.trava: R = (s.est.alvo_R if s.est.alvo_R is not None else m["R"]).copy()
        if any(k in e for k in ("roll", "pitch", "yaw")): r = Rotation.from_matrix(m["R"]).as_euler("xyz", degrees=True); R = Rotation.from_euler("xyz", [float(e.get(k, v)) for k, v in zip(("roll", "pitch", "yaw"), r)], degrees=True).as_matrix()
        q = s.q_dir.copy(); p = np.array([float(e[k]) for k in "xyz"]) / 100; t = time.time(); ped = e.get("tronco"); ped = None if ped is None else float(np.clip(ped, -GIRO_MAX, GIRO_MAX))
        g, motivo, perto = s.alc.escolhe(q, R, p, ped, GIRO_MAX)
        if g is None:      # 30/12: recusou por 1 cm e cancelou a sequência inteira; até 2,5 cm antes do ponto serve, avisando
            p0 = s.alc.fk.pose(q, "right")[1]; n = float(np.linalg.norm(p - p0))
            for c in (.01, .017, .025):
                if n < 2 * c: break
                g2, _, pt = s.alc.escolhe(q, R, p + (p0 - p) * c / n, ped, GIRO_MAX)
                if g2 is not None and pt is None: g, perto = g2, p + (p0 - p) * c / n; break
        if g is None: x = f"RECUSADO, não mexi: {motivo}, com nenhum giro do tronco. " + s.alc.sugere(q, R, p); s.diz(f"🧭 {x} ({time.time() - t:.1f} s)"); return x
        if abs(g - np.degrees(q[12])) > 1 or ped is not None: e["tronco"] = g
        if perto is not None: e.update(zip("xyz", (float(v) for v in perto * 100))); self.aviso = f"(ponto ajustado para o braço caber: fica a {np.linalg.norm(perto - p) * 100:.1f} cm do ponto pedido) "
        if motivo: s.diz(f"🧭 tronco em {g:.0f} graus, senão {motivo} ({time.time() - t:.1f} s)")
        return None

    def _mexe(self, e):
        """mover_mao já planejado: não planeja de novo."""
        self.pronto = True
        try: return Controle.executa(self, "mover_mao", e)
        finally: self.pronto = False

    def descansa(self):
        """Alivia os ombros: cotovelos ao lado do corpo, mãos sobre a beirada da mesa. A carga nos ombros cai a 1/6 da pose inicial."""
        s = self.srv; m = s.est.medido()
        if float(np.mean(m["dedos"])) > .25 and (m["pressao"] is None or float(np.max(m["pressao"])) > 1): return "RECUSADO: a mão direita está segurando algo. Solte primeiro"
        if abs(np.degrees(m["lower"][12])) > 6: Controle.executa(self, "girar_tronco", {"graus": 0}); m = s.est.medido()      # antes e sozinho: junto com a mão, ela saía 6 cm da linha
        x, y, z = m["p"] * 100; L = [dict(x=x, y=y, z=30.)] if z < 28 else []; L += [dict(x=30, y=-28, z=32, roll=0, pitch=-20, yaw=0, tronco=0), dict(x=20, y=-28, z=20.5)]; r = ""
        for k, a in enumerate(L):
            duas = REAL and s.esq_ok and a["x"] in (30, 20); r = Controle.executa(self, "mover_mao", {**a, "velocidade_cm_s": 8, **({"mao": "duas"} if duas else {})})
            if self.parar.is_set() or r.startswith(("PAROU", "RECUSADO", "erro", "tempo", "tarefa")): return r
        return "descansando. " + s.texto_estado()

    def pega_tampa(self, x, y, z):
        """Tampa do pote marrom com a PALMA por cima (30/12: de lado, com a ponta dos dedos, escorregava). x, y, z = topo da bolinha, cm. A bolinha tem 20 x 8 mm: a margem é de poucos mm, por isso tenta de novo 1 cm ao lado."""
        s = self.srv; m = s.est.medido(); mv = lambda v, **k: Controle.executa(self, "mover_mao", {**k, "velocidade_cm_s": v}); ruim = lambda r: self.parar.is_set() or str(r).startswith(("PAROU", "RECUSADO", "erro", "tempo", "tarefa"))
        if float(np.mean(m["dedos"])) > .25 and (m["pressao"] is None or float(np.max(m["pressao"])) > 1): return "RECUSADO: a mão direita está segurando algo. Solte primeiro"
        O_ = dict(roll=-75, pitch=20, yaw=0); a = m["p"] * 100
        for k in ([dict(x=a[0], y=a[1], z=z + 20)] if a[2] < z + 18 else []) + [dict(x=x, y=y - 2, z=z + 20, **O_)]:
            r = mv(8, **k)
            if ruim(r): return r
        for i, (dx, dy, dz) in enumerate(((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))):
            Controle.executa(self, "dedos", {"fechamento": .4}); r = mv(5, x=x + dx, y=y - 2 + dy, z=z + 12)
            if ruim(r): return r
            r = mv(3, x=x + dx, y=y - 2 + dy, z=z + 8 + dz)
            if ruim(r): return r
            r = Controle.executa(self, "dedos", {"fechamento": 1.0}); s.diz(f"🫳 tampa, tentativa {i + 1} em {dx, dy}: {r[:60]}")
            if self.parar.is_set(): return "tarefa interrompida"
            if not str(r).startswith("PAROU"):
                r = mv(3, x=x + dx, y=y - 2 + dy, z=z + 16); return (r if ruim(r) else f"os dedos prenderam algo na tentativa {i + 1} e a mão subiu 8 cm. CONFIRA na foto se a tampa veio. " + s.texto_estado())
        Controle.executa(self, "dedos", {"fechamento": 0}); mv(5, x=x, y=y - 2, z=z + 18); return "PAROU: 5 tentativas e a mão fechou no vazio. Meça a bolinha de novo com apontar. " + s.texto_estado()

    def pega_chaleira(self, x, y, z=None):
        """Pela alça, com a PALMA virada para a frente, por trás dela: como nas 30 gravações reais (cafe3_03: punho a -98 graus, z 15,6 com a mesa em -1; dedos polegar .6/.6, indicador .4/.8, médio .5/.8). x, y = centro da alça por medir_objeto."""
        s = self.srv; m = s.est.medido(); mv = lambda v, **k: Controle.executa(self, "mover_mao", {**k, "velocidade_cm_s": v}); ruim = lambda r: self.parar.is_set() or str(r).startswith(("PAROU", "RECUSADO", "erro", "tempo", "tarefa"))
        if float(np.mean(m["dedos"])) > .25 and (m["pressao"] is None or float(np.max(m["pressao"])) > 1): return "RECUSADO: a mão direita está segurando algo. Solte primeiro"
        z = s.tampo(x, y) + 16.6 if z is None else z; O_ = dict(roll=0, pitch=0, yaw=-95); gx, gy = x - 8, y - .8; a = m["p"] * 100; Controle.executa(self, "dedos", {"fechamento": 0})
        for v, k in ([(8, dict(x=a[0], y=a[1], z=34))] if a[2] < 30 else []) + [(8, dict(x=20, y=-28, z=34, **O_)), (8, dict(x=max(gx - 9, 6), y=gy, z=33)), (6, dict(x=max(gx - 9, 6), y=gy, z=z)), (4, dict(x=gx, y=gy, z=z))]:
            r = mv(v, **k)
            if ruim(r): return r
        for i, dx in enumerate((0, 1.5, 3)):
            if dx:
                Controle.executa(self, "dedos", {"fechamento": 0}); r = mv(3, x=gx + dx, y=gy, z=z)
                if ruim(r): return r
            r = Controle.executa(self, "dedos", {"fechamento": 1.0}); s.diz(f"🫖 alça, tentativa {i + 1}, {dx} cm à frente: {r[:60]}")
            if self.parar.is_set(): return "tarefa interrompida"
            if not str(r).startswith("PAROU"): r = mv(3, x=gx + dx, y=gy, z=z + 4); return r if ruim(r) else f"os dedos prenderam na tentativa {i + 1} e a mão subiu 4 cm. CONFIRA na foto se a chaleira veio junto. " + s.texto_estado()
        Controle.executa(self, "dedos", {"fechamento": 0}); mv(3, x=max(gx - 9, 6), y=gy, z=z); mv(6, x=max(gx - 9, 6), y=gy, z=33); return "PAROU: a mão fechou no vazio 3 vezes. Olhe e meça a alça de novo. " + s.texto_estado()

    def gira(self, g):
        est = self.srv.est; m = est.medido()
        with est.trava: est.yaw0, est.ty0, est.alvo_yaw = float(m["lower"][12]), REL.time(), np.radians(np.clip(g, -GIRO_MAX, GIRO_MAX))

    def _espera_chegar(self, limite_s=15.0):
        """No robô: vigia a linha reta até o alvo. 29/12: a mola do executor levou a mão 14 cm para o lado, em cima da chaleira."""
        if not REAL:
            r = super()._espera_chegar(limite_s); m = self.srv.est.medido(); a = self.srv.est.alvo_p      # 29/12: o peso da chaleira deixa o braço a ~0,9 cm; no alto isso não é batida
            if r.startswith("PAROU a") and a is not None and m["p"][2] > .15 and np.linalg.norm(a - m["p"]) < .016: return f"chegou (erro {np.linalg.norm(a - m['p']) * 100:.1f} cm, pelo peso na mão)"
            return r
        est, fim = self.srv.est, threading.Event(); m = est.medido(); p0 = m["p"].copy(); alvo = est.alvo_p.copy(); d = alvo - p0; n = np.linalg.norm(d); desvio = [0.]
        def vigia():
            while not fim.wait(.05):
                p = est.medido()["p"]; k = np.clip((p - p0) @ d / max(n * n, 1e-9), 0, 1); e = np.linalg.norm(p - p0 - k * d)
                if e > .05:
                    desvio[0] = e
                    with est.trava: est.alvo_p = p.copy()
                    return
        v = threading.Thread(target=vigia, daemon=True); v.start(); r = super()._espera_chegar(limite_s); fim.set(); v.join()
        return f"PAROU: a mão saiu {desvio[0] * 100:.0f} cm da linha reta e eu a segurei onde está" if desvio[0] else r

    def executa(self, nome, e):
        est = self.srv.est; mao = str(e.pop("mao", "") or "direita").lower()
        if mao[:3] != "dir" and nome in ("mover_mao", "dedos"): return "RECUSADO: a mão esquerda está travada (--com_travas)" if REAL and TRAVADO else "RECUSADO: a mão esquerda precisa do roda_wla_real.py novo na PGX, com --braco-esquerdo ativo" if REAL and not self.srv.esq_ok else "RECUSADO: o pulso esquerdo (junta 20) está solto e a mão vagaria; o braço esquerdo ficou congelado até a pessoa reabrir o executor. Siga só com a direita e avise" if REAL and self.srv.esq_mole else self._com_esquerda(nome, e, "esquerda" if mao[:3] == "esq" else "duas")
        if REAL and nome == "mover_mao":
            e["velocidade_cm_s"] = min(5. if TRAVADO else 10., float(e.get("velocidade_cm_s", 5))); x, y, z = (float(e[k]) for k in "xyz"); piso = self.srv.tampo(x, y); lado = 1 if isinstance(self.srv, LadoE) else -1
            if piso is None and z < 20: return "RECUSADO: meça um objeto antes (medir_objeto), para eu saber a altura da mesa"
            if TRAVADO and not (10 <= x <= 48 and -45 <= y <= 15 and z <= 40): return "RECUSADO: fora da área de trabalho (x 10 a 48, y -45 a 15, z até 40 cm)"
            if not (5 <= x <= 52 and -20 <= y * lado <= 50 and z <= 65): return f"RECUSADO: fora do alcance desta mão (x 5 a 52, y {'-20 a 50' if lado > 0 else '-50 a 20'}, z até 65 cm)"
            if piso is not None and z < piso + 7.5: return f"RECUSADO: baixo demais, a mão rasparia na mesa; aqui o tampo está em z = {piso:.1f} e o pulso não passa de {piso + 7.5:.1f}"
        if nome == "descansar": return self.descansa()
        if nome == "pegar_tampa" and REAL: return self.pega_tampa(*(float(e[k]) for k in "xyz"))
        if REAL and not TRAVADO and nome == "mover_mao" and not self.pronto and not isinstance(self.srv, LadoE):
            self.aviso = ""; r = self._planeja(e)
            if r: return r
            if self.aviso: a, self.aviso = self.aviso, ""; e.setdefault("tronco", float(np.degrees(est.medido()["lower"][12]))); return self._mexe(e) + " " + a
        if nome in ("abrir_pote", "fechar_pote"):
            if REAL: return "RECUSADO: este movimento pronto só existe na simulação (lá eu sei a posição exata da tampa)"
            m = est.medido()
            with est.trava: est.alvo_p, est.p0, est.t0 = m["p"].copy(), m["p"].copy(), REL.time(); est.alvo_R, est.alvo_yaw, est.yaw0, est.ty0 = m["R"].copy(), 0., float(m["lower"][12]), REL.time(); est.R0, est.tR0 = m["R"].copy(), REL.time()
            ee = self.srv.est_e
            with ee.trava: ee.alvo_p = ee.alvo_R = ee.alvo_dedos = ee.p0 = ee.R0 = ee.f0 = None
            self.srv.roteiro = 1 if nome == "abrir_pote" else 2; t = REL.time()
            while self.srv.roteiro and REL.time() - t < 45 and not self.parar.is_set(): REL.sleep(.2)
            return ("a mão esquerda terminou; confira na foto se a tampa saiu e está na bancada. " if not self.srv.roteiro else "tempo esgotado. ") + self.srv.texto_estado()
        if REAL and TRAVADO and nome in ("girar_tronco",): return "RECUSADO: o tronco fica parado neste teste"
        if nome == "apontar":
            p, info = self.srv.ponto_3d(float(e["x"]) * .64, float(e["y"]) * .48); return f"não deu: {info}" if p is None else f"x, y, z = {np.round(p * 100, 1).tolist()} cm"
        if nome == "medir_objeto": return self.srv.mede([float(e[k]) for k in ("x_min", "y_min", "x_max", "y_max")])
        if nome == "esperar": REL.sleep(float(np.clip(e["segundos"], .2, 5))); return "esperou. " + self.srv.texto_estado()
        if REAL and TRAVADO: e.pop("tronco", None)
        if nome == "pegar_chaleira" and REAL: return self.pega_chaleira(float(e["x"]), float(e["y"]), None if e.get("z") is None else float(e["z"]))
        if REAL and nome == "dedos":
            v = {k: float(e.pop(k)) for k in DEDOS7 if e.get(k) is not None}; m = est.medido()
            if "polegar_giro" in v: est.polegar = float(np.radians(np.clip(v.pop("polegar_giro"), -50, 50)))
            alvo = np.full(6, float(np.clip(e["fechamento"], 0, 1))) if e.get("fechamento") is not None else np.asarray(est.alvo_dedos if est.alvo_dedos is not None else m["dedos"], float).copy()
            for i, k in enumerate(DEDOS7[1:]):
                if k in v: alvo[i] = np.clip(v[k], 0, 1)
            e["fechamento"] = float(alvo.mean()); e["_alvo"] = alvo
        if REAL and nome == "dedos":      # 29/12: a Dex3 real leva ~3 s para fechar; o braço subia com os dedos em 33% e a caneca ficava
            alvo = e.pop("_alvo"); super().executa(nome, e)
            with est.trava: est.alvo_dedos = alvo
            t0 = time.time(); ant = est.medido()["dedos"]; quieto = 0
            while time.time() - t0 < 5 and quieto < 4 and not self.parar.is_set(): time.sleep(.2); d = est.medido()["dedos"]; quieto = quieto + 1 if abs(d - ant).max() < .01 else 0; ant = d
            m = est.medido(); p = 9. if m["pressao"] is None else float(np.max(m["pressao"]))
            if float(e["fechamento"]) > .7 and p < 1 and ant.mean() > .75: return "PAROU: a mão fechou no VAZIO (dedos quase todos fechados e nenhuma pressão), a caneca não está nela. " + self.srv.texto_estado()
            return self.srv.texto_estado()
        if nome == "mover_mao" and "tronco" in e:
            g = float(np.clip(e.pop("tronco"), -GIRO_MAX, GIRO_MAX)); m = est.medido()
            with est.trava: est.yaw0, est.ty0, est.alvo_yaw = float(m["lower"][12]), REL.time(), np.radians(g)
        if nome == "mover_mao" and any(k in e for k in ("roll", "pitch", "yaw")):
            m = est.medido(); r = Rotation.from_matrix(m["R"]).as_euler("xyz", degrees=True)
            with est.trava: est.R0, est.tR0 = m["R"].copy(), REL.time(); est.alvo_R = Rotation.from_euler("xyz", [float(e.get(k, v)) for k, v in zip(("roll", "pitch", "yaw"), r)], degrees=True).as_matrix()
            falta = np.linalg.norm(Rotation.from_matrix(est.alvo_R @ m["R"].T).as_rotvec(degrees=True)) / self.srv.a.vel_graus; t = REL.time()
            s = super().executa(nome, e); REL.sleep(max(0, falta + .5 - (REL.time() - t))); return s.split(". ")[0] + ". " + self.srv.texto_estado()
        if nome == "girar_tronco":
            m = est.medido(); g = float(np.clip(e["graus"], -GIRO_MAX, GIRO_MAX))
            with est.trava:
                est.yaw0, est.ty0, est.alvo_yaw = float(m["lower"][12]), REL.time(), np.radians(g)
                if est.alvo_p is None: est.alvo_p = m["p"].copy()
            REL.sleep(abs(np.radians(g) - m["lower"][12]) / np.radians(self.srv.a.vel_graus) + 1); return f"tronco em {np.degrees(est.medido()['lower'][12]):.0f} graus. " + self.srv.texto_estado()
        return super().executa(nome, e)


class Gemini(threading.Thread):
    def __init__(self, srv, frase, ctrl):
        super().__init__(daemon=True); self.srv, self.frase, self.ctrl, self.fim = srv, frase, ctrl, False; self.livre = threading.Event(); self.n = self.ent = self.sai = 0; self.partes_fr = True

    def cancela(self): self.fim = True; self.ctrl.parar.set(); self.livre.set()

    def api(self, hist):
        """Uma volta de generateContent. Cota estourada ou servidor cheio: espera e tenta de novo."""
        a = self.srv.a
        if a.ensaio: return a.ensaio(self.n, self.srv)
        import requests
        corpo = {"systemInstruction": {"parts": [{"text": (SISTEMA_REAL if REAL else SISTEMA) + ((CONVERSA_REAL if REAL else CONVERSA) if a.pedido or (REAL and a.voz) else "")}]}, "contents": hist, "tools": [{"functionDeclarations": [f for f in FERRAMENTAS if not (REAL and f["name"] == "girar_tronco")]}], "generationConfig": {"thinkingConfig": {"thinkingLevel": a.pensa}}}
        for i in range(12):
            try: r = requests.post(URL.format(a.modelo), headers={"x-goog-api-key": a.chave}, json=corpo, timeout=75)
            except (requests.Timeout, requests.ConnectionError) as e:      # o Google às vezes pendura a chamada (29/12)
                erro = type(e).__name__; self.srv.diz(f"⏳ sem resposta do Google ({erro}): tento de novo"); time.sleep(3); mudos = locals().get("mudos", 0) + 1
                if mudos >= 4: raise RuntimeError("o Google não respondeu 4 vezes seguidas")
                continue
            if r.status_code == 200: return r.json()
            erro = r.text[:400].replace("\n", " ")
            if r.status_code not in (429, 500, 503): raise RuntimeError(f"API {r.status_code}: {erro}")
            try: s = next(float(d["retryDelay"][:-1]) for d in r.json()["error"]["details"] if "retryDelay" in d)
            except Exception: s = 5 * 2 ** i
            cota = ", ".join(sorted({f"{v.get('quotaId')}={v.get('quotaValue')}" for d in r.json().get("error", {}).get("details", []) for v in d.get("violations", [])})) if r.status_code == 429 else ""
            if s > 600: raise RuntimeError(f"cota esgotada ({cota}): volta em {s / 3600:.1f} h")
            self.srv.diz(f"⏳ API {r.status_code}: espero {s:.0f} s {cota}"); time.sleep(min(s + 1, 70))
        raise RuntimeError(f"API ocupada demais: desisti depois de 12 tentativas. {erro}")

    def fotos(self, blocos):
        if self.srv.a.fotos:
            for i, b in enumerate(b for b in blocos if b["type"] == "image"): (Path(self.srv.a.fotos) / f"foto_{int(time.time() * 10) % 10**8}_{i}.jpg").write_bytes(base64.b64decode(b["source"]["data"]))
        return [{"inlineData": {"mimeType": "image/jpeg", "data": b["source"]["data"]}} for b in blocos if b["type"] == "image"], "\n".join(b["text"] for b in blocos if b["type"] == "text")

    def magro(self, hist, k=3):
        """Só as k últimas fotos ficam na conversa: é o que mais gasta."""
        v = 0
        for c in reversed(hist):
            for p in reversed(c["parts"]) if c["role"] == "user" else ():
                alvo = p.get("functionResponse", {})
                if "inlineData" in p or alvo.get("parts"):
                    v += 1
                    if v > k: alvo.pop("parts", None); p.pop("inlineData", None) and p.update(text="(foto antiga retirada)")

    def run(self):
        s, t0 = self.srv, time.time()
        try:
            s.diz(f"🧠 {s.a.modelo}: {self.frase!r}"); f, txt = self.fotos(self.ctrl.executa("ver", {})); hist = [{"role": "user", "parts": [{"text": (f"A pessoa pediu: “{s.a.pedido}”\nTarefa correspondente: {self.frase}\n{txt}" if s.a.pedido else f"Tarefa: {self.frase}\n{txt}")}] + f}]
            while not self.fim:
                if self.n >= s.a.max_chamadas: s.diz("⏹️ limite de chamadas"); break
                self.livre.clear(); self.magro(hist); r = self.api(hist); self.n += 1; u = r.get("usageMetadata", {}); self.ent += u.get("promptTokenCount", 0); self.sai += u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
                c = (r.get("candidates") or [{}])[0].get("content") or {}
                if not c.get("parts"): raise RuntimeError(f"resposta vazia: {json.dumps(r)[:300]}")
                hist.append({**c, "role": "model"}); chamadas = [p["functionCall"] for p in c["parts"] if "functionCall" in p]      # o conteúdo volta inteiro: leva a assinatura do raciocínio
                for p in c["parts"]:
                    if p.get("text", "").strip() and not p.get("thought"): s.diz(f"💬 {p['text'].strip()[:400]}")
                if not chamadas: s.diz("⏹️ parou sem concluir"); break
                self.livre.set(); volta = []; falhou = False
                for x in chamadas:
                    nome, e = x["name"], dict(x.get("args") or {}); fala = e.pop("fala", ""); s.falou(fala); s.diz(f"🔧 {nome}({json.dumps(e, ensure_ascii=False)})")
                    try: res = "NÃO FIZ: uma ação anterior desta resposta falhou. Olhe e decida de novo" if REAL and falhou and nome not in ("ver", "concluir") else self.ctrl.executa(nome, e)
                    except Exception as ex: res = f"erro: {type(ex).__name__}: {ex}"
                    fr = {"name": nome, **({"id": x["id"]} if "id" in x else {})}
                    if isinstance(res, list): fr["parts"], res = self.fotos(res)
                    falhou = falhou or str(res).startswith(("PAROU", "RECUSADO", "não deu", "erro", "o executor"))
                    fr["response"] = {"resultado": res}; volta.append({"functionResponse": fr}); s.diz(f"   ↳ {res[:260]}")
                    if nome == "concluir": self.fim = True
                hist.append({"role": "user", "parts": volta})
        except Exception as ex:
            s.diz(f"❌ {type(ex).__name__}: {ex}")
        s.diz(f"🧾 {self.n} chamadas, {time.time() - t0:.0f} s, {self.ent} tokens de entrada, {self.sai} de saída"); self.fim = True; self.livre.set()


class MaoClaude(Controle):
    """As mesmas ferramentas, chamadas pelo Claude Code: uma por vez, com a fala e com o cancelamento depois de uma falha."""
    fila, t_falha, fim = threading.Lock(), 0., False

    def do_painel(self, nome, e):
        """Pedidos da tela (painel_claude.py), fora da fila: estado, fotos ao vivo, parar e cena nova. Nunca vêm do Claude."""
        s = self.srv; est = s.est
        if nome == "_estado":
            n = [l for l in (Path(s.a.fotos) / "log.txt").read_text(errors="ignore").splitlines() if l.startswith("NOTA ")] if s.a.fotos and (Path(s.a.fotos) / "log.txt").exists() else []
            return json.dumps({"vivo": REL.time() - est.t_obs < 3 and est.obs is not None and (REAL or s.cena_n > AQUECE), "cena": s.cena_n, "real": REAL, "tarefa": est.tarefa, "texto": s.texto_estado(), "notas": [json.loads(x[5:]) for x in n[-3:]]}, ensure_ascii=False)
        if nome == "_foto":
            I = dict(zip(("cabeca", "cima"), (im for _, im in s.imagens()))); I["profundidade"] = O.ultimo(est.obs["observation.images.head_depth"])[..., ::-1]
            return json.dumps({k: base64.b64encode(cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 70])[1]).decode() for k, v in I.items()})
        if nome == "_parar":      # segura a mão onde está
            self.parar.set(); m = est.medido()
            with est.trava: est.alvo_p = m["p"].copy(); est.p0, est.t0 = m["p"].copy(), REL.time(); est.alvo_R = est.alvo_yaw = None
            with s.est_e.trava: s.est_e.alvo_p = s.est_e.alvo_R = s.est_e.p0 = s.est_e.R0 = None
            return "parado"
        if nome == "_segue": self.parar.clear(); self.fim = False; self.t_falha = 0.; return "ok"
        if nome == "_cena": s.acaba = not REAL; return "ok"

    def executa(self, nome, e):
        if nome[:1] == "_": return self.do_painel(nome, e)
        with self.fila:
            e = dict(e); self.srv.falou(e.pop("fala", "")); self.srv.diz(f"🔧 {nome}({json.dumps(e, ensure_ascii=False)})")
            if self.parar.is_set() or self.fim: return "a tarefa já terminou: não mexo mais"
            if nome not in ("ver", "concluir") and time.time() - self.t_falha < .8: self.t_falha = time.time(); r = "NÃO FIZ: uma ação anterior desta resposta falhou. Olhe e decida de novo"      # as da mesma resposta chegam coladas
            else:
                try: r = super().executa(nome, e)
                except Exception as ex: r = f"erro: {type(ex).__name__}: {ex}"
                if str(r).startswith(("PAROU", "RECUSADO", "não deu", "erro", "o executor")): self.t_falha = time.time()
            if isinstance(r, list) and self.srv.a.fotos:
                for i, b in enumerate(b for b in r if b["type"] == "image"):
                    (Path(self.srv.a.fotos) / f"foto_{time.strftime('%H%M%S')}_{i}.jpg").write_bytes(base64.b64decode(b["source"]["data"]))
            self.fim = nome == "concluir"; self.srv.diz(f"   ↳ {(' '.join(b.get('text', '') for b in r) if isinstance(r, list) else r)[:260]}"); return r


INSISTE = """

ver() traz quatro fotos: a da cabeça (a única com régua: só ela serve para medir_objeto e apontar), a do punho direito, a do punho esquerdo e a panorâmica (a sala; veja se há alguém perto). Antes de fechar a mão e depois de subir, confira na do PUNHO se a caneca está mesmo entre o polegar e os dedos.

Se errar, não desista: tente até 3 vezes. Fechou no vazio ou a caneca ficou na mesa: abra os dedos, volte por onde entrou (para a direita e para trás, sem levantar a mão em cima dela), olhe com ver(), meça a caneca de novo e pense no que corrigir
(no vazio quase sempre a palma ainda não tinha encostado: vá mais 1 a 2 cm para a esquerda ou para a frente). Conte em voz alta que errou e o que vai mudar. Se ela tombou, ou houver risco de bater em algo, pare e peça ajuda.
Se o pedido novo chegar com a caneca já na mão, não a pegue de novo: confira na foto e siga daí. O tronco não vira; o pulso alcança x até 48.
A conversa continua entre os pedidos: "tenta de novo", "mais para a esquerda" se referem ao que você acabou de fazer."""


class Claude(threading.Thread):
    """`claude -p` na assinatura (sem chave): o Claude vê e mexe só pelas ferramentas do robô."""
    proc = None

    def __init__(self, srv, frase, ctrl): super().__init__(daemon=True); self.srv, self.frase, self.ctrl = srv, frase, ctrl

    def cancela(self):
        self.ctrl.parar.set()
        if self.proc and self.proc.poll() is None: self.proc.terminate()

    def run(self):
        import subprocess
        s, a, t0 = self.srv, self.srv.a, time.time(); d = s.pasta_claude; novo = s.sessao is None; s.sessao = s.sessao or str(uuid.uuid4()); tira = ("girar_tronco",)
        (d / "f.json").write_text(json.dumps([f for f in FERRAMENTAS if f["name"] not in tira]))
        (d / "mcp.json").write_text(json.dumps({"mcpServers": {"robo": {"command": sys.executable, "args": [str(AQUI / "mcp_gemini.py"), str(a.porta_ferramentas), str(d / "f.json")]}}}))
        cmd = ["claude", "-p", f"A pessoa pediu: “{self.frase}”. " + ("" if novo else "É a mesma conversa: lembre do que já tentou e do que deu errado. A mesa e a mão podem ter mudado, então meça de novo. ") + "Comece com ver().", "--model", a.claude, "--effort", a.pensa, "--tools", "", "--mcp-config", str(d / "mcp.json"), "--strict-mcp-config", "--allowedTools", "mcp__robo",
               "--setting-sources", "", "--system-prompt", SISTEMA_REAL + (CONVERSA_REAL if a.voz else "") + INSISTE, "--output-format", "stream-json", "--verbose", "--max-turns", str(a.max_chamadas), *(("--session-id", s.sessao) if novo else ("--resume", s.sessao))]
        s.diz(f"🧠 {a.claude}: {self.frase!r}")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=d, env={k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"})
        for l in self.proc.stdout:
            try: ev = json.loads(l)
            except ValueError: s.diz(f"   {l.strip()[:200]}"); continue
            if ev.get("type") == "assistant":
                for b in ev["message"].get("content", []):
                    if b.get("type") == "text" and b["text"].strip(): s.diz(f"💬 {b['text'].strip()[:400]}")
            elif ev.get("type") == "result":
                if ev.get("is_error") and not ev.get("usage", {}).get("output_tokens"): s.sessao = None      # conversa que não abriu: a próxima começa limpa
                s.diz(f"🧾 fim: {ev.get('num_turns')} turnos, {time.time() - t0:.0f} s, {ev.get('subtype')} {str(ev.get('result', ''))[:200]}")
        self.proc.wait()


class Servidor(O.ServidorOpus):
    metadata = property(lambda s: {"env": "gemini", "default_unnorm_key": s.a.modelo, "action_chunk_size": O.T_TRECHO, "data_keys": O.DATA_KEYS})

    est_e = EstadoE()

    def texto_estado(self):
        s = super().texto_estado(); m = self.est_e.medido()
        return s if m is None else s + f" | mão ESQUERDA em {np.round(m['p'] * 100, 1).tolist()}, rpy {np.round(np.degrees(Rotation.from_matrix(m['R']).as_euler('xyz'))).tolist()}, dedos {m['dedos'].mean():.2f} | cintura {np.degrees(m['lower'][12]):.0f} graus"

    def _trecho(self, obs):
        r = super()._trecho(obs); e = self.est_e
        if REAL and TRAVADO: return r
        if REAL: return self._esquerda_real(r, obs)
        r["esq_parada"] = np.array([e.alvo_p is None and e.alvo_dedos is None])
        if r["esq_parada"][0]: return r
        o = {**obs, **{k.replace("left_", "right_"): v for k, v in obs.items() if "state.left_" in k}}; l = O.ServidorOpus._trecho(types.SimpleNamespace(est=e, a=self.a), o)
        r["action.left_ee_rpy"], r["action.left_fig6d"] = l["action.right_ee_rpy"], l["action.right_fig6d"]; return r

    qe, esq_ok, t_esq, esq_mole, alcE = None, False, 0., False, None

    def _esquerda_real(self, r, obs):
        """30/12: a IK do executor não lida com a junta 20 presa (travava ou jogava o braço para trás). As juntas saem daqui, resolvidas com ela em 0,205 rad,
        e o executor só as segue devagar (action.left_q). Sem ordem, segura as juntas de onde estava. Executor antigo não manda left_q: esquerda recusada."""
        import politica_wla as W
        e = self.est_e
        if "observation.state.left_q" not in obs: self.esq_ok = False; return r
        B = list(range(15, 22)); med = np.asarray(O.ultimo(obs["observation.state.left_q"]), float).ravel(); low = np.asarray(O.ultimo(obs["observation.state.lower_body"]), float).ravel()
        parou = time.time() - self.t_esq > 5; self.t_esq = time.time()      # o executor foi reaberto: recomeça de onde o braço está
        if parou:
            with e.trava: e.alvo_p = e.alvo_R = e.p0 = e.R0 = None
        if self.qe is None or not self.esq_ok or parou:
            fk = W.FK(); self.mE = types.SimpleNamespace(fk=fk, casa={"E": med.copy()}, j20=float(med[5]), sombra={}); self.qe = np.zeros(29); self.qe[B] = med; self.esq_ok, self.esq_mole, self.j20_ini = True, False, float(med[5])
        if abs(med[5] - self.j20_ini) > .12: self.diz(f"ℹ️ a junta 20 (pulso esquerdo) mudou de {self.j20_ini:+.2f} para {med[5]:+.2f} rad: sigo com o valor novo"); self.j20_ini = float(med[5])      # só a 20 fica fora; o braço continua (Miguel, 30/12)
        self.qe[B] = np.clip(self.qe[B], med - .2, med + .2)      # a ordem nunca fica mais de 0,2 rad além da junta: em 30/12 o ombro forçou o peito por 10 s e o braço cedeu
        if self.alcE is None: from alcance import Alcance; self.alcE = Alcance(np.zeros(29))
        if self.q_dir is not None: self.qe[22:29] = self.q_dir[22:29]
        self.qe[:15] = low; self.qe[20] = self.mE.j20 = float(med[5]); fk = self.mE.fk      # a 20 vale onde ela ESTÁ
        o = {**obs, **{k.replace("left_", "right_"): v for k, v in obs.items() if "state.left_" in k}}; l = O.ServidorOpus._trecho(types.SimpleNamespace(est=e, a=self.a), o); V = np.array(l["action.right_ee_rpy"], float); r["action.left_fig6d"] = l["action.right_fig6d"]
        A = V.reshape(-1, V.shape[-1]); J = np.zeros((1, len(A), 7), np.float32); q = self.qe.copy()
        with e.trava: segura = self.esq_mole or (e.p0 is None and e.R0 is None)
        for k in range(len(A)):
            if not segura and k % 3 == 0:
                z = W.Politica._livre(self.mE, q, "left", Rotation.from_euler("xyz", A[k, 3:6]).as_matrix(), A[k, :3])[0]; dist = lambda x: float(np.linalg.norm(fk.pose(x, "left")[1] - A[k, :3]))
                bt = self.alcE.bate_esq(z)
                if bt > -.001 and bt > self.alcE.bate_esq(q) - .0003:      # entraria no corpo: vai aos poucos para a postura natural que alcança o mesmo ponto
                    s = q.copy(); s[B] = self.mE.casa["E"]; s[20] = q[20]
                    for _ in range(6): s = W.Politica._livre(self.mE, s, "left", Rotation.from_euler("xyz", A[k, 3:6]).as_matrix(), A[k, :3])[0]
                    z = q.copy(); livre = self.alcE.bate_esq(s) <= -.001 and dist(s) < .03
                    if livre: z[B] = q[B] + np.clip(s[B] - q[B], -.04, .04); q = z
                elif dist(z) < max(.03, dist(q) - .001): q = z      # só anda se fica no caminho ou se aproxima dele; senão segura as juntas (na pose inicial, girar o tronco desviava a mão 33 cm)
            if k == 3: self.qe = q.copy()
            R, p = fk.pose(q, "left")[:2]; A[k, :3], A[k, 3:6], J[0, k] = p, Rotation.from_matrix(R).as_euler("xyz"), q[B]
        r["action.left_ee_rpy"] = A.reshape(V.shape).astype(np.float32); r["action.left_q"] = J; return r

    def dist(self, pix): return 1 / (1 / self.prof.longe + ((pix[:, None] - self.prof.lut[None].astype(np.int32)) ** 2).sum(-1).argmin(1) / 255. * (1 / self.prof.perto - 1 / self.prof.longe))

    def acha_mesa(self, im, para3d):
        """Plano da mesa (z = a x + b y + c, cm): a altura mais comum na frente do robô, refinada."""
        v, u = np.mgrid[64:416:8, 4:640:8]; u, v = u.ravel(), v.ravel(); pix = im[v, u].astype(np.int32); b = pix.sum(1) > 30; X = para3d(u[b], v[b], self.dist(pix[b])); X = X[(X[:, 0] > 15) & (X[:, 0] < 75) & (X[:, 2] > -25) & (X[:, 2] < 15)]
        h, e = np.histogram(X[:, 2], np.arange(-25, 16, 1.5)); m = abs(X[:, 2] - e[h.argmax()] - .75) < 3; A = np.c_[X[:, :2], np.ones(len(X))]
        for _ in range(4): s = np.linalg.lstsq(A[m], X[m, 2], rcond=None)[0]; m = abs(A @ s - X[:, 2]) < 1.2
        self.plano = s

    def mede(self, cx):
        """Caixa (0-1000) -> centro do TOPO do objeto (a boca da caneca e do funil aparecem inteiras; o meio dela é o eixo)."""
        o = self.est.obs; low = np.asarray(O.ultimo(o["observation.state.lower_body"]), float).ravel(); R_tp, p_tp = self.torso(self.fk, self._q29(low)); c = self.cam; im = O.ultimo(o["observation.images.head_depth"])[..., ::-1]
        para3d = lambda u, v, Z: (p_tp + (np.stack([(u - c.cx) / c.f * Z, (v - c.cy) / c.f * Z, Z], 1) - c.t_ct) @ c.R_ct @ R_tp.T) * 100
        u, v = np.meshgrid(np.arange(int(cx[0] * .64), int(cx[2] * .64), 2), np.arange(int(cx[1] * .48), int(cx[3] * .48), 2)); u, v = np.clip(u.ravel(), 0, 639), np.clip(v.ravel(), 0, 479)
        pix = im[v, u].astype(np.int32); bom = pix.sum(1) > 30; u, v, pix = u[bom], v[bom], pix[bom]
        if len(u) < 30: return "não deu: caixa vazia ou sem profundidade"
        Z = self.dist(pix)
        X = para3d(u, v, Z)
        self.acha_mesa(im, para3d); T = lambda q: q[:, :2] @ self.plano[:2] + self.plano[2]; alto = X[X[:, 2] > T(X) + 2]
        if len(alto) < 20: return "não deu: nada acima da bancada nessa caixa"
        topo = np.percentile(alto[:, 2], 97); b = alto[alto[:, 2] > topo - 1.8]; ce = (np.percentile(b[:, :2], 3, 0) + np.percentile(b[:, :2], 97, 0)) / 2; la = np.percentile(b[:, :2], 97, 0) - np.percentile(b[:, :2], 3, 0)
        return f"centro do topo x, y = {np.round(ce, 1).tolist()} cm, altura do topo z = {topo:.1f}, largura do topo {np.round(la, 1).tolist()} cm, tampo da mesa ali T = {self.tampo(*ce):.1f}"

    def vista_de_cima(self, esc=8, x0=8, x1=72, y0=-52, y1=40):
        """Mapa de alturas visto de cima, feito da profundidade da cabeça: 1 cm = esc pixels, x para cima, y para a esquerda; cor e números = cm acima da mesa."""
        o = self.est.obs; m = self.est.medido(); R_tp, p_tp = self.torso(self.fk, self._q29(m["lower"])); c = self.cam; im = O.ultimo(o["observation.images.head_depth"])[..., ::-1]
        para3d = lambda u, v, Z: (p_tp + (np.stack([(u - c.cx) / c.f * Z, (v - c.cy) / c.f * Z, Z], 1) - c.t_ct) @ c.R_ct @ R_tp.T) * 100
        v, u = np.mgrid[62:418:2, 0:640:2]; u, v = u.ravel(), v.ravel(); pix = im[v, u].astype(np.int32); b = pix.sum(1) > 30; X = para3d(u[b], v[b], self.dist(pix[b]))
        if self.plano is None: self.acha_mesa(im, para3d)
        X[:, 2] -= X[:, :2] @ self.plano[:2] + self.plano[2]; X = X[(X[:, 0] > x0) & (X[:, 0] < x1) & (X[:, 1] > y0) & (X[:, 1] < y1) & (X[:, 2] > -4) & (X[:, 2] < 45)]; X = X[X[:, 2].argsort()]      # o mais alto por cima
        A = np.full((x1 - x0, y1 - y0), np.nan); A[(x1 - X[:, 0]).astype(int).clip(0, x1 - x0 - 1), (y1 - X[:, 1]).astype(int).clip(0, y1 - y0 - 1)] = X[:, 2]
        cor = cv2.applyColorMap((np.nan_to_num(A).clip(0, 30) / 30 * 255).astype(np.uint8), cv2.COLORMAP_TURBO); cor[np.isnan(A)] = 40; G = cv2.resize(cor, None, fx=esc, fy=esc, interpolation=cv2.INTER_NEAREST); P = lambda x, y: (int((y1 - y) * esc), int((x1 - x) * esc))
        for x in range(10, x1, 10): cv2.line(G, P(x, y1), P(x, y0), (150, 150, 150), 1); cv2.putText(G, f"x{x}", (2, P(x, 0)[1] - 3), 0, .42, (255, 255, 255), 1)
        for y in range(-50, y1, 10): cv2.line(G, P(x0, y), P(x1, y), (150, 150, 150), 1); cv2.putText(G, f"y{y}", (P(0, y)[0] + 2, G.shape[0] - 4), 0, .42, (255, 255, 255), 1)
        for i in range(2, A.shape[0] - 3, 5):
            for j in range(2, A.shape[1] - 3, 5):
                q = A[i - 2:i + 3, j - 2:j + 3]; q = q[~np.isnan(q)]
                if len(q) > 5 and np.percentile(q, 85) > 3: cv2.putText(G, f"{np.percentile(q, 85):.0f}", (j * esc - 6, i * esc + 8), 0, .4, (0, 0, 0), 3); cv2.putText(G, f"{np.percentile(q, 85):.0f}", (j * esc - 6, i * esc + 8), 0, .4, (255, 255, 255), 1)
        p = m["p"] * 100; d = p + m["R"] @ (10, 0, 0); pa = p + m["R"] @ (1, 4, 0); cv2.line(G, P(*p[:2]), P(*d[:2]), (255, 255, 255), 2); cv2.circle(G, P(*p[:2]), 6, (0, 0, 255), -1); cv2.circle(G, P(*pa[:2]), 5, (255, 0, 255), 2)
        if self.est.alvo_p is not None: cv2.circle(G, P(*(self.est.alvo_p[:2] * 100)), 8, (0, 255, 0), 2)
        return G

    def imagens(self):
        """A cabeça com a mão medida, o alvo e a régua em 0-1000 (a escala de pontos do Gemini)."""
        m = self.est.medido(); im = O.ultimo(self.est.obs["observation.images.cam_left_high"])[..., ::-1].copy()
        for i in range(0, 1000, 100): cv2.putText(im, str(i), (int(i * .64) + 2, 12), 0, .36, (255, 255, 255), 1); cv2.putText(im, str(i), (2, int(i * .48) + 4), 0, .36, (255, 255, 255), 1)
        for p, cor, n in ((m["p"], (0, 0, 255), "pulso"), (self.est.alvo_p, (0, 255, 0), "alvo"), *(((self.est_e.medido()["p"], (255, 160, 0), "esq"),) if self.est_e.obs is not None else ())):
            u = None if p is None else self.px(p, m["lower"])
            if u is not None: cv2.circle(im, (int(u[0]), int(u[1])), 7, cor, 2); cv2.putText(im, n, (int(u[0]) - 48, int(u[1]) - 9), 0, .45, cor, 1)
        fora = [("câmera da cabeça (régua 0-1000; vermelho = pulso direito medido, verde = alvo)", im)]
        if self.a.painel_chat:
            try: h = m["p"][2] * 100 - (self.tampo(*(m["p"][:2] * 100)) or 0); fora.append((f"VISTA DE CIMA pela câmera de profundidade: x e y em cm da pelvis, cor e números = altura em cm acima da mesa; ponto vermelho = pulso ({h:.0f} cm acima da mesa), traço branco = dedos, círculo roxo = centro da palma. O que está atrás de um objeto alto fica cinza (não visto)", self.vista_de_cima()))
            except Exception as ex: self.diz(f"sem vista de cima ({type(ex).__name__}: {ex})")
        return fora + (self.outras() if REAL and self.a.robo else [])

    sub = None

    def outras(self):
        """Punhos e panorâmica, direto do servidor de câmeras do robô (só leitura). Se falhar, segue só com a cabeça."""
        try:
            import zmq
            if self.sub is None:
                self.sub = zmq.Context.instance().socket(zmq.SUB)
                for k, v in ((zmq.CONFLATE, 1), (zmq.RCVTIMEO, 1500), (zmq.LINGER, 0)): self.sub.setsockopt(k, v)
                self.sub.setsockopt(zmq.SUBSCRIBE, b""); self.sub.connect(f"tcp://{self.a.robo}:5555")
            I = json.loads(self.sub.recv())["images"]; fora = []
            for k, n in (("wrist_right", "câmera do PUNHO DIREITO, agora: vê os dedos de perto (sem régua, não serve para medir)"), ("wrist_left", "câmera do PUNHO ESQUERDO, agora: esse braço fica parado; mostra a mesa por outro lado (sem régua)"), ("head_panoramica", "câmera PANORÂMICA, agora: a sala à frente, da mesa só a beirada (sem régua)")):
                im = cv2.imdecode(np.frombuffer(base64.b64decode(I[k]), np.uint8), cv2.IMREAD_COLOR) if k in I else None
                if im is not None: fora.append((n, im[..., ::-1].copy()))      # 30/12: o robô manda o JPEG com vermelho e azul trocados
            return fora
        except Exception as e: self.diz(f"📷 sem punho/panorâmica ({type(e).__name__}): sigo com a cabeça"); return []

    plano = None

    def tampo(self, x, y):
        """Altura (cm) da mesa em x, y, pelo plano ajustado na última medida."""
        return None if self.plano is None else float(self.plano @ (x, y, 1))

    def _ordem(self, obs):
        """As duas pontas mandam a cor em ordens diferentes: vale a que faz o head_depth cair na paleta."""
        p = np.asarray(O.ultimo(obs["observation.images.head_depth"]))[70:410:9, ::9].reshape(-1, 3).astype(int); p = p[p.sum(1) > 60]; lut = self.prof.lut.astype(int)
        if len(p) < 200: return False
        d = [np.median(((q[:, None] - lut[None]) ** 2).sum(-1).min(1)) for q in (p, p[:, ::-1])]; self.diz(f"🎨 cor {'BGR' if d[0] < d[1] else 'RGB'} (distância à paleta {d[0]:.0f} x {d[1]:.0f})"); self.bgr = bool(d[0] < d[1]); return True

    acaba, cena_n, roteiro = False, 0, 0; bgr = None; falas = []; sessao = None; pasta_claude = Path(tempfile.mkdtemp())

    q_dir, alc = None, None

    def _acompanha(self):
        """Postura do braço direito, seguindo a mão medida (alcance.py)."""
        try:
            m = self.est.medido()
            if self.alc is None:
                from alcance import Alcance
                P = json.loads((RAIZ / "lerobot-ext/wla/pose_partida_dex1.json").read_text()); q = np.zeros(29); q[15:22], q[22:29] = P["left_inicial"], P["right_inicial"]; self.alc = Alcance(q); self.q_dir = q
                for _ in range(20): self.q_dir = self.alc.segue(self.q_dir, m["lower"], m["R"], m["p"])
            q = self.alc.segue(self.q_dir, m["lower"], m["R"], m["p"]); le = self.est.obs.get("observation.state.left_q")
            if le is not None: q[15:22] = np.asarray(O.ultimo(le), float).ravel()
            self.q_dir = q
        except Exception as x: self.q_dir = None; self.diz(f"🧭 sem giro automático ({type(x).__name__}: {x})")

    def get_real(self, obs):
        if "observation.images.head_depth" not in obs: raise RuntimeError("o executor não mandou a profundidade (head_depth)")
        if self.bgr is None and not self._ordem(obs): self.bgr = None; return self._trecho(obs)
        if self.bgr:
            for k in ("cam_left_high", "head_depth"): obs[f"observation.images.{k}"] = np.asarray(obs[f"observation.images.{k}"])[..., ::-1].copy()
        with self.est.trava: self.est.obs, self.est.t_obs = obs, time.time()
        with self.est_e.trava: self.est_e.obs, self.est_e.t_obs = obs, time.time()
        self._acompanha()
        frase = str(obs.get("instruction", "") or "").strip()
        if frase != self.est.tarefa:
            e = self.est; C = ("alvo_p", "alvo_R", "alvo_dedos", "p0", "t0", "R0", "tR0", "f0", "tf0", "vel"); antes = {c: getattr(e, c) for c in C}
            with self.est_e.trava: self.est_e.alvo_p = self.est_e.alvo_R = self.est_e.p0 = self.est_e.R0 = None      # a esquerda volta a segurar onde estiver
            self._tarefa(frase)      # zera os alvos; 29/12: com a caneca na mão isso afrouxava os dedos e ela caía
            if antes["alvo_dedos"] is not None and np.mean(antes["alvo_dedos"]) > .5:
                with e.trava: e.__dict__.update(antes)
                self.diz("✊ pedido novo: continuo segurando")
            if (TRAVADO or not self.a.painel_chat) and ("kettle" in frase.lower() or "chaleira" in frase.lower()): self.diz("⛔ chaleira ainda não liberada no robô real: fico parado")
            elif frase and self.a.painel_chat: self.ctrl = MaoClaude(self)
            elif frase and self.a.claude: self.ctrl = MaoClaude(self); self.agente = Claude(self, frase, self.ctrl); self.agente.start()
            elif frase: self.agente = Gemini(self, frase, self.ctrl); self.agente.ctrl = self.ctrl = Controle(self); self.agente.start()
        r = self._trecho(obs)
        for l, e in (("right", self.est), ("left", self.est_e)):
            g = getattr(e, "polegar", None)
            if g is not None: r[f"action.{l}_polegar0"] = np.full((1, 1, 1), g, np.float32)
        return r

    vez_voz, resposta = 0, False

    def enfileira(self, frases, resposta=False):
        """A fala nova substitui as que ainda não saíram; as frases de uma mesma resposta saem todas, em ordem."""
        self.vez_voz += 1; self.resposta = resposta
        for f in frases: self.fila_voz.put((self.vez_voz, f))

    def le_resposta(self, txt):
        """Resposta escrita do Claude em voz alta: tira a marcação e parte em frases curtas, para começar a falar logo."""
        t = re.sub(r"```.*?```", " ", txt, flags=re.S); t = re.sub(r"https?://\S+", "", t); t = re.sub(r"[*_`#>|]", "", t); t = re.sub(r"(?m)^\s*(-|\d+\.)\s+", "", t); F = []
        for p in (p.strip() for p in re.split(r"(?<=[.!?:;])\s+|\n+", t)):
            if not re.search(r"\w", p): continue
            if F and len(F[-1]) + len(p) < 90: F[-1] += " " + p
            else: F.append(p[:350])
        if F and REAL and self.a.voz: self.enfileira(F, True)
        return "ok"

    def locutor(self):
        """Fala no alto-falante do Prometheus com a voz do Kokoro (ou do Gemini). Numa thread à parte: voz lenta ou sem cota nunca segura o braço."""
        import urllib.parse, urllib.request; from scipy.signal import resample_poly; from voz import fala
        while True:
            n, txt = self.fila_voz.get()
            if n != self.vez_voz: continue      # chegou fala mais nova: esta ficou velha
            arq = Path.home() / ".cache/voz_gemini" / (hashlib.md5(f"{self.a.voz}|{txt}".encode()).hexdigest() + ".wav"); arq.parent.mkdir(parents=True, exist_ok=True)
            try:
                if not arq.exists() and self.a.voz.startswith("p"):      # Kokoro, na PGX (túnel do gemini_real.sh)
                    arq.write_bytes(urllib.request.urlopen("http://127.0.0.1:8099/fala?" + urllib.parse.urlencode({"texto": txt, "voz": self.a.voz}), timeout=10).read())
                if not arq.exists(): fala(txt, str(arq), self.a.voz, proxy=None, voltas=1)
                w = wave.open(str(arq)); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float); y = np.clip(resample_poly(x, 16000, w.getframerate()), -32767, 32767).astype(np.int16)      # o G1 toca 16 kHz mono
                if self.a.painel: urllib.request.urlopen(urllib.request.Request(f"{self.a.painel}/fala?texto={urllib.parse.quote(txt)}", data=y.tobytes(), method="POST"), timeout=8).read()
                fim = time.time() + len(y) / 16000      # espera acabar, senão a frase seguinte corta esta
                while time.time() < fim - .15 and (n == self.vez_voz or not self.resposta): time.sleep(.05)
                self.diz(f"🔊 {txt}")
            except BaseException as e: self.diz(f"🔇 não falei ({type(e).__name__}: {str(e)[:120]})")

    def diz(self, txt):
        if "🔧 _" not in txt and not (txt.startswith("   ↳ {\"") or txt in ("   ↳ ok", "   ↳ parado")): super().diz(txt)

    def falou(self, txt):
        """Guarda a fala com o instante da simulação, para a voz entrar no lugar certo do vídeo (monta_fala.py)."""
        if txt:
            self.diz(f"🗣️ {txt}"); self.falas.append({"t": round(REL.time() - self.quadro0, 2), "texto": txt})
            if REAL and self.a.voz: self.enfileira([txt])
            if self.a.fotos: (Path(self.a.fotos) / "falas.json").write_text(json.dumps(self.falas, ensure_ascii=False, indent=1))

    def get_action(self, obs):
        if REAL: return self.get_real(obs)
        if obs.pop("novo", False): self._tarefa(""); self.quadro0 = REL.t
        REL.t = self.quadro0 + float(obs.pop("t_sim", 0)) + .001
        for k in ("cam_left_high", "head_depth"): obs[f"observation.images.{k}"] = obs[f"observation.images.{k}"][..., ::-1].copy()      # a simulação manda BGR, este servidor espera RGB
        with self.est.trava: self.est.obs, self.est.t_obs = obs, REL.time()
        frase = str(obs["instruction"])
        if self.a.painel_chat:      # quem manda é o painel_claude.py, pelas ferramentas; a simulação corre no tempo dela, como o robô
            with self.est_e.trava: self.est_e.obs, self.est_e.t_obs = obs, REL.time()
            if frase != self.est.tarefa: self._tarefa(frase); self.ctrl = MaoClaude(self); self.est_e.alvo_p = self.est_e.alvo_R = self.est_e.alvo_dedos = None; self.cena_n += 1; self.acaba = AQUECE and self.cena_n == 1; self.plano = None
            if obs.pop("roteiro_fim", False): self.roteiro = 0
            r = self._trecho(obs); r["fim"] = np.array([self.acaba]); r["roteiro"] = np.array([self.roteiro]); return r
        if frase != self.est.tarefa: self._tarefa(frase); self.ctrl = Controle(self); self.agente = Gemini(self, frase, self.ctrl); self.agente.start()
        self.agente.livre.wait(600); r = self._trecho(obs); r["fim"] = np.array([self.agente.fim]); return r


def ensaio(n, s=None, g={}):
    """Respostas prontas no formato da API: exercita o caminho inteiro sem chave, com as receitas do SISTEMA e medidas em caixas fixas da foto (posições da semente de teste)."""
    if n == 0:
        num = lambda t: [float(x) for x in t.split("[")[1].split("]")[0].split(",")]; CX, KX = ([275, 485, 390, 725], [440, 250, 560, 395]) if REAL else ([735, 480, 925, 715], [480, 250, 600, 360]); g["C"], g["K"] = num(s.mede(CX)), num(s.mede(KX)); s.diz(f"   medidos: caneca {g['C']} coador {g['K']}")
        C, K, B = g["C"], g["K"], (37.8, -39.0); m = lambda p, dx, dy, z, *r, **k: ("mover_mao", dict(x=p[0] + dx, y=p[1] + dy, z=z, **dict(zip(("roll", "pitch", "yaw"), r)), **k)); O_ = (0, 0); d = lambda f: ("dedos", dict(fechamento=f))
        pega = [m(C, -13, -9, 21, 0, 15, 0), m(C, -13, -9, 7.5), m(C, -3, -9, 7.5, velocidade_cm_s=5), m(C, -3, -7, 7.5, velocidade_cm_s=3), d(1), m(C, -3, -7, 20)]
        if REAL: T = s.tampo(*C); g["f"] = [("medir_objeto", dict(zip(("x_min", "y_min", "x_max", "y_max"), CX))), ("mover_mao", dict(x=30, y=-20, z=T + 2)), ("mover_mao", dict(x=60, y=-20, z=20)), m(C, -13, -9, T + 20, 0, 15, 0), m(C, -13, -9, T + 6.5), m(C, -3, -9, T + 6.5), m(C, -3, -7, T + 6.5), ("ver", {}), d(1), m(C, -3, -7, T + 19), ("ver", {}), ("concluir", dict(sucesso=True, resumo="ensaio"))]; return ensaio(0.5, s)
        g["f"] = pega if "Pick up the white mug." == s.est.tarefa else pega + [m(K, -13, -11.5, 15, -4, 7, 8), m(K, -13, -11.5, 11.6), m(K, -1, -7, 11.6, velocidade_cm_s=5), m(K, -1, -7, 8.2, velocidade_cm_s=4), d(0), m(K, -1, -9, 8.5), m(K, -13, -11, 9.5), m(K, -13, -11, 20), ("ver", {}),
            m(O_, 23, -22, 28, -1, -27, -5, tronco=0), m(O_, 25.5, -30.4, 33, 0, 0, -95, tronco=-43), ("ver", {}), m(O_, 20.4, -31, 18), m(O_, 18.7, -38.9, 18, velocidade_cm_s=5), d(1), m(O_, 18.7, -37, 30), ("ver", {}),
            m(K, -2, -41, 27, 0, 1, -3, tronco=0), m(K, -2, -26, 37, -32, 1, -3), m(K, -1, -19, 44, -52, 1, -3), m(K, -1, -17, 45, -56, 1, -3), ("ver", {}), ("esperar", dict(segundos=2.5)), m(K, -2, -26, 37, -30, 1, -3), m(K, -2, -41, 27, 0, 1, -3),
            m(O_, 21.2, -38.9, 30, 0, 0, -95, tronco=-43), m(O_, 21.2, -38.9, 18.2, velocidade_cm_s=4), d(0), m(O_, 22.8, -31, 18), m(O_, 26.5, -30.4, 33), m(O_, 23, -22, 28, -1, -27, -5, tronco=0), ("ver", {}),
*[lambda q=q: m(g.setdefault("M", None) or g.update(M=num(s.mede([475, 465, 605, 660]))) or g["M"], *q) for q in ((-13, -9, 21, 0, 15, 8), (-13, -9, 8), (-3, -9, 8), (-3, -7, 8))], d(1),
            *[lambda q=q: m(g["M"], *q) for q in ((-3, -7, 11.5), (-11, -15, 11.5), (-11, -21, 21))], m(O_, 31, -23, 12, -2, 6, 0), m(O_, 31, -23, 7.5, velocidade_cm_s=4), d(0), m(O_, 31, -25, 8), m(O_, 19, -25, 8), m(O_, 19, -25, 20), ("ver", {})]
        g["f"].append(("concluir", dict(sucesso=True, resumo="ensaio")))
    n = int(n); g["f"][n] = g["f"][n]() if callable(g["f"][n]) else g["f"][n]; return {"candidates": [{"content": {"parts": [{"functionCall": {"name": g["f"][n][0], "args": dict(g["f"][n][1]), "id": str(n)}, "thoughtSignature": "x"}]}}], "usageMetadata": {}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8631); ap.add_argument("--com_travas", action="store_true", help="robô real: só a mão direita, 5 cm/s, tronco parado"); ap.add_argument("--painel_chat", action="store_true", help="sem cérebro aqui: o painel_claude.py conversa e usa as ferramentas"); ap.add_argument("--modelo", default=MODELO); ap.add_argument("--pensa", default="low", choices=["low", "medium", "high"]); ap.add_argument("--max_chamadas", type=int, default=120); ap.add_argument("--fotos", default="", help="pasta: guarda cada foto mandada ao Gemini"); ap.add_argument("--claude", default="", help="modelo do Claude (ex.: claude-opus-5-6) no lugar do Gemini, pela assinatura do Claude Code; só com --real"); ap.add_argument("--voz", default="pm_alex", help="voz no alto-falante do robô (só com --real): Kokoro pm_alex | pm_santa | pf_dora, ou uma voz do Gemini (Puck, Kore...); vazio = mudo"); ap.add_argument("--robo", default="192.168.123.164", help="câmeras do punho e panorâmica (só com --real); vazio = só a cabeça"); ap.add_argument("--painel", default="http://192.168.123.164:8095"); ap.add_argument("--pedido", default="", help="o que a pessoa disse: o Gemini responde e conversa enquanto faz"); ap.add_argument("--ensaio", action="store_true"); ap.add_argument("--real", action="store_true", help="robô de verdade: ver gemini_real.sh"); a = ap.parse_args()
    arq = Path.home() / ".config/gemini_key"; a.chave = os.environ.get("GEMINI_API_KEY") or (arq.read_text().strip() if arq.exists() else ""); a.ensaio = ensaio if a.ensaio else None
    if not a.chave and not a.ensaio and not a.claude and not a.painel_chat: sys.exit("falta a chave do Gemini: crie em https://aistudio.google.com/apikey e guarde em ~/.config/gemini_key")
    c = dict(CAMERAS["head_stereo_left"]); w, x, y, z = c["rot"]; Rt = Rotation.from_quat([x, y, z, w]).as_matrix().T; k = c["K"]
    if REAL:      # 29/12: no robô vale a montagem do URDF (encaixou na mão real com 0,9 cm; a da simulação errava 6 cm)
        c["pos"] = (.0576235, .01753, .42987); Rt = (Rotation.from_euler("y", .8307767).as_matrix() @ np.array([[0., 0, 1], [-1, 0, 0], [0, -1, 0]])).T
    cam = Path(tempfile.mkdtemp()) / "camera.json"
    cam.write_text(json.dumps(dict(focal_px=k[0], largura=640, altura=480, cx=k[2], cy=k[3] + 60, R_camera_tronco=Rt.tolist(), t_camera_tronco=(-Rt @ np.array(c["pos"])).tolist())))
    a.host, a.camera, a.vel_cm, a.vel_graus = "127.0.0.1", str(cam), 5.0 if REAL else 8.0, 20.0 if REAL else 40.0
    a.cerebro, a.porta_ferramentas = "gemini", a.port + 31
    s = Servidor(a); s.quadro0 = 0 if REAL else REL.t
    if REAL and a.voz: s.fila_voz = queue.Queue(); threading.Thread(target=s.locutor, daemon=True).start()
    s.run()
