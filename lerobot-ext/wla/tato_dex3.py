"""As mãos Dex3 ao vivo (09/11/2026): juntas e TATO, lidos do servidor das mãos no robô (tcp://<robô>:6002).

Usado pelo executor (sombra_wla.Maos) e pelo mapa de ocupação (o G1 3D da cabine com os dedos de verdade).

Tato: cada mão tem 9 almofadas (press_sensor_state, 12 canais cada; só 33 sensores existem de fato, os outros vêm
como 30000). Ordem do SDK (Dex3_1_*_PressureTemperatureSensors):
    0 polegar base, 1 polegar ponta, 2 médio base, 3 médio ponta, 4 indicador base, 5 indicador ponta, 6-8 palma
`almofadas(lado)` faz a MESMA conta do conversor dos datasets (converte_dataset_dex3_wla.pressao_almofadas): kPa
acima do repouso por almofada, repouso = 5º percentil de cada canal (aqui nos últimos JANELA s; lá, no episódio),
canal válido = mediana > 50000.
"""
import json
import threading
import time
from collections import deque

import numpy as np
import zmq

NOMES_ALMOFADAS = ["polegar base", "polegar ponta", "médio base", "médio ponta", "indicador base",
                   "indicador ponta", "palma 1", "palma 2", "palma 3"]
# juntas da Dex3 pelo nome do URDF, na ordem do SDK (a direita é thumb, INDEX, middle)
MAO_URDF = {"left": ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"],
            "right": ["thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"]}


class MaosDex3:
    JANELA, HZ = 60.0, 10.0

    def __init__(self, ctx, robo):
        self.q, self.t = {}, {}
        self.pressao, self._hist, self._t_hist = {}, {}, {}
        self._ativo = True
        s = ctx.socket(zmq.SUB)
        s.setsockopt_string(zmq.SUBSCRIBE, "")
        s.setsockopt(zmq.RCVTIMEO, 500)   # 09/11: para poder PARAR (o Studio reconecta com outro IP)
        s.connect(f"tcp://{robo}:6002")
        threading.Thread(target=self._laco, args=(s,), daemon=True, name="maos_dex3").start()

    def parar(self):
        self._ativo = False

    def _laco(self, s):
        while self._ativo:
            try:
                d = json.loads(s.recv().decode("utf-8"))["data"]
                lado = d["side"]
                self.q[lado] = [float(m["q"]) for m in d["motor_state"]]
                self.t[lado] = time.time()
                ps = d.get("press_sensor_state") or []
                if len(ps) == 9 and all(len(p.get("pressure", [])) == 12 for p in ps):
                    P = np.array([p["pressure"] for p in ps], np.float32)   # (9, 12)
                    self.pressao[lado] = P
                    if self.t[lado] - self._t_hist.get(lado, 0) >= 1.0 / self.HZ:
                        self._t_hist[lado] = self.t[lado]
                        self._hist.setdefault(lado, deque(maxlen=int(self.JANELA * self.HZ))).append(P)
            except zmq.Again:
                continue
            except Exception:  # noqa: BLE001
                time.sleep(0.02)
        s.close(0)

    def vivo(self, lados=("left", "right")):
        return all(time.time() - self.t.get(k, 0) < 0.5 for k in lados)

    def almofadas(self, lado):
        """(9,) kPa acima do repouso por almofada. Sem pressão ainda: zeros."""
        P, H = self.pressao.get(lado), self._hist.get(lado)
        if P is None or not H:
            return np.zeros(9, np.float32)
        X = np.stack(H)
        valido = np.median(X, 0) > 50000.0
        base = np.percentile(X, 5, axis=0)
        return (np.clip((P - base) / 1000.0, 0, None) * valido).sum(1).astype(np.float32)

    def juntas_urdf(self):
        """{nome da junta no URDF: q} das duas mãos (só as que estão chegando)."""
        j = {}
        for lado, q in self.q.items():
            if time.time() - self.t.get(lado, 0) < 1.0:
                j.update({f"{lado}_hand_{n}_joint": round(float(v), 4) for n, v in zip(MAO_URDF[lado], q)})
        return j

    def tato(self):
        """{lado: [9 kPa]} para a cabine (só as mãos que mandam pressão)."""
        return {l: [round(float(x), 2) for x in self.almofadas(l)] for l in ("left", "right")
                if l in self.pressao and time.time() - self.t.get(l, 0) < 1.0}   # mão parada some (não congela)

    def garra(self, lado):
        """Dex3 -> escala da garra Dex1 do WLA (5,5 aberta ... 0 fechada)."""
        q = self.q.get(lado)
        if q is None:
            return 5.5
        fech = float(np.clip(np.mean(np.abs(q)) / 1.5, 0, 1))
        return 5.5 * (1 - fech)
