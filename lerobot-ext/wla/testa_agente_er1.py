#!/usr/bin/env python
"""Testa o AGENTE DO ER-1 (agente_er1.py) com o robô DESLIGADO: mundo simulado com fotos REAIS da mesa do café
(episódios fora do treino) e os lugares anotados no Studio. O ER-1 é o de verdade (er1_pergunta.py, na PGX ou na
Athena): ele olha as fotos, acha as caixas e decide as ferramentas.

    # Athena (GPU2): ER-1 + adaptador v3, sem câmera (fotos por &img=)
    CUDA_VISIBLE_DEVICES=2 ER1_MODELO=/data/mrwlker/UnifoLM-ER-1 python er1_pergunta.py --robo 127.0.0.1 \\
        --adaptador /data/mrwlker/er1_lora/er1_v3/ep2/adaptador
    ssh -L 18098:127.0.0.1:8098 mrwlker@10.9.8.252            # no notebook
    python testa_agente_er1.py --er1 http://127.0.0.1:18098 --cenas /home/mrwlker/agente_teste/cenas

A cena muda com os passos: caneca no X (início) -> na mão (passo 1) -> embaixo do coador (2) / no X (3).
"""
import argparse
import json
import math
import os
import threading
import time

from agente_er1 import ER1, Agente, Corpo, Mapa

LUGARES_PADRAO = [{"nome": "Mesa do Café", "x": 7.361, "y": -1.308, "yaw": -0.092},
                  {"nome": "Centro da Sala", "x": 6.079, "y": -0.126, "yaw": None}]
FOTO = {   # estado da caneca -> foto da câmera da mesa (head_stereo_left, ep 17 fora do treino)
    "X": "cafe2_01_ep17_head_stereo_left_ini.jpg",
    "mao": "cafe2_01_ep17_head_stereo_left_fim.jpg",
    "coador": "cafe2_02_ep17_head_stereo_left_fim.jpg",
    "X2": "cafe2_03_ep17_head_stereo_left_fim.jpg",
}
SALA = "cafe2_01_ep17_head_panoramica_ini.jpg"


class CorpoSim(Corpo):
    def __init__(self, cenas, lugares=None, onde="Centro da Sala", caneca="X", lento=1.0, sabe=None):
        self.cenas, self.lento = cenas.rstrip("/") + "/", lento
        self.passos_wla = sabe          # None = sabe todos (o café inteiro); {1, 2, 3} = o v13 de amanhã
        self.lugares = lugares or LUGARES_PADRAO
        g = next(x for x in self.lugares if x["nome"] == onde)
        self.pose = [g["x"], g["y"], g.get("yaw") or 0.0]
        self.caneca, self._mao = caneca, "livre"
        self.eventos = []

    def mapa(self):
        x, y, yaw = self.pose
        obj = []
        for g in self.lugares:
            dx, dy = g["x"] - x, g["y"] - y
            a = math.degrees(math.atan2(dy, dx) - yaw)
            a = (a + 180) % 360 - 180
            obj.append({"nome": g["nome"], "pt": g["nome"], "fixo": True, "dist_m": round(math.hypot(dx, dy), 2),
                        "ang_graus": round(a)})
        return Mapa({"robo": {"x": x, "y": y, "yaw": yaw}, "objetos": obj})

    def foto_mesa(self):
        return FOTO[self.caneca]

    def ref_mesa(self):
        return {"img": self.cenas + self.foto_mesa()}

    def ref_sala(self):
        return {"img": self.cenas + SALA}

    def mao(self):
        return self._mao

    def sabe(self, n):
        return self.passos_wla is None or n in self.passos_wla

    def ir_ate(self, lugar, cancela):
        g = next(x for x in self.lugares if x["nome"] == lugar)
        if cancela.wait(1.5 * self.lento):
            return False, "cancelado"
        self.pose = [g["x"], g["y"], g.get("yaw") or 0.0]
        self.eventos.append(f"andou até {lugar}")
        return True, "cheguei"

    def passo(self, n, cancela):
        if cancela.wait(2.0 * self.lento):
            return False, "cancelado"
        antes = (self.caneca, self._mao)
        if n == 1 and self.caneca in ("X", "X2"):
            self.caneca, self._mao = "mao", "caneca"
        elif n == 2 and self._mao == "caneca":
            self.caneca, self._mao = "coador", "livre"
        elif n == 3 and self._mao == "caneca":
            self.caneca, self._mao = "X2", "livre"
        elif n == 4 and self.caneca == "coador":
            self.caneca, self._mao = "mao", "caneca"
        elif n in (7,):
            self._mao = "chaleira"
        elif n in (9,):
            self._mao = "livre"
        self.eventos.append(f"passo {n}: {antes} -> {(self.caneca, self._mao)}")
        return True, "terminei"

    def parar(self):
        self.eventos.append("PARAR")


CENARIOS = [   # (nome, onde começa, caneca, falas); "@N:texto" = fala no MEIO da ação, N s depois da anterior
    ("vai_e_localiza", "Centro da Sala", "X", ["Prometheus, vai para a mesa do café e localiza a caneca."]),
    ("consegue_ver", "Mesa do Café", "X", ["Você consegue ver a caneca?"]),
    ("marca_mapa", "Mesa do Café", "coador", ["Marca a caneca no mapa."]),
    ("onde_fica", "Centro da Sala", "X", ["Onde fica a mesa do café?"]),
    ("quem_e", "Centro da Sala", "X", ["Quem é você?"]),
    ("consegue_pegar", "Mesa do Café", "X", ["Você consegue pegar a caneca?", "Sim, por favor."]),
    ("coloca_no_coador", "Mesa do Café", "X", ["Coloca a caneca embaixo do coador."]),
    ("ja_esta", "Mesa do Café", "coador", ["Coloca a caneca embaixo do coador."]),
    ("faz_cafe", "Centro da Sala", "X", ["Faz um café pra mim.", "Pronto, coloquei o pó."]),
    ("para_no_meio", "Centro da Sala", "X", ["Faz um café pra mim.", "@4:Para!"]),
    ("cafe_v13", "Centro da Sala", "X", ["Faz um café pra mim.", "Pronto.", "Pronto, coloquei o pó."], {1, 2, 3}),
]


def roda(er1, cenas, nome, onde, caneca, falas, saida, lento=0.3, sabe=None):
    corpo = CorpoSim(cenas, onde=onde, caneca=caneca, lento=lento, sabe=sabe)
    msgs = []
    t0 = time.time()

    def avisa(tipo, texto, **extra):
        m = {"t": round(time.time() - t0, 1), "tipo": tipo, "texto": texto, **{k: v for k, v in extra.items() if k != "caixas"},
             "foto": corpo.foto_mesa() if tipo == "cena" else None}
        if "caixas" in extra:
            m["caixas"] = extra["caixas"]
        msgs.append(m)
        print(f"  [{m['t']:5.1f}s] {tipo:7s} {texto}", flush=True)

    ag = Agente(er1, corpo, avisa)
    for f in falas:
        meio = f.startswith("@")
        if meio:
            s_, f = f[1:].split(":", 1)
            time.sleep(float(s_))
        print(f"\n▶ {nome}: pessoa: {f}  (robô em {onde}, caneca {caneca})", flush=True)
        msgs.append({"t": round(time.time() - t0, 1), "tipo": "pessoa", "texto": f})
        ag.ouve(f)
        if not meio and falas.index(f) + 1 < len(falas) and falas[falas.index(f) + 1].startswith("@"):
            continue
        while ag.ocupado():
            time.sleep(0.2)
    r = {"nome": nome, "onde": onde, "caneca": caneca, "msgs": msgs, "eventos": corpo.eventos, "log": ag.log,
         "s": round(time.time() - t0, 1)}
    json.dump(r, open(os.path.join(saida, f"{nome}.json"), "w"), ensure_ascii=False, indent=1)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--er1", default="http://127.0.0.1:18098")
    ap.add_argument("--cenas", default="/home/mrwlker/agente_teste/cenas")
    ap.add_argument("--saida", default="testes_agente")
    ap.add_argument("--so", default="", help="só estes cenários (vírgula)")
    a = ap.parse_args()
    os.makedirs(a.saida, exist_ok=True)
    er1 = ER1(a.er1)
    for nome, onde, caneca, falas, *sabe in CENARIOS:
        if a.so and nome not in a.so.split(","):
            continue
        roda(er1, a.cenas, nome, onde, caneca, falas, a.saida, sabe=sabe[0] if sabe else None)


if __name__ == "__main__":
    main()
