"""10/11: LOCALIZAR DE QUALQUER PONTO — acha a pose do robô no mapa salvo da Unitree casando a varredura atual do
lidar (:5558) com o mapa (busca 2D: yaw a cada 3°, posições onde há chão; depois refino). O resultado vira o chute
inicial da localização da Unitree (que sozinha só pega a partir do ponto onde o mapeamento começou)."""
import time

import numpy as np
import zmq


def acha(M, robo):
    """M: mapa (N,3) da Unitree; robo: IP. Devolve {x, y, yaw_graus, encaixe_%, quat}."""
    ch = np.percentile(M[:, 2], 3)
    def rpy(r, p, y):
        cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
        return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr], [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]])
    R_UL = rpy(np.radians(-1.0), np.radians(2.25), 0)         # nosso lidar desvirado = R_UL · lidar da Unitree
    V = np.diag([1., -1, -1])
    s = zmq.Context.instance().socket(zmq.SUB); s.setsockopt_string(zmq.SUBSCRIBE, ""); s.setsockopt(zmq.RCVTIMEO, 3000); s.connect(f"tcp://{robo}:5558")
    P = []
    t0 = time.time()
    while len(P) < 15:
        _, b = s.recv_multipart(); P.append(np.frombuffer(b, np.float32).reshape(-1, 4)[:, :3])
    P = np.concatenate(P) @ V.T                 # lidar desvirado (nosso)
    P = P @ R_UL                                # -> lidar da Unitree (R_UL^T · p)
    r = np.linalg.norm(P[:, :2], axis=1)
    h = P[:, 2] - ch
    S2 = P[(h > 0.25) & (h < 1.9) & (r > 0.5) & (r < 15), :2]
    Mh = M[:, 2] - ch
    M2 = M[(Mh > 0.25) & (Mh < 1.9), :2]
    C = 0.10
    lo = M2.min(0) - 1
    W, H = (np.ceil((M2.max(0) - lo + 1) / C)).astype(int) + 1
    occ = np.zeros((W, H), np.float32)
    ij = ((M2 - lo) / C).astype(int); occ[ij[:, 0], ij[:, 1]] = 1
    from numpy.lib.stride_tricks import sliding_window_view as sw
    pad = np.pad(occ, 1); occ = np.maximum(occ, sw(pad, (3, 3)).max(axis=(2, 3)))   # tolerância de 10 cm
    S2 = S2[np.random.default_rng(0).choice(len(S2), min(1500, len(S2)), replace=False)]
    livre = (M[(Mh < 0.1), :2] - lo) / C                         # posições candidatas: onde há chão no mapa
    cand = np.unique(livre.astype(int) // 3, axis=0) * 3          # grade de 30 cm
    melhor = (-1, None)
    for yaw in np.radians(np.arange(0, 360, 3)):
        c, sn = np.cos(yaw), np.sin(yaw)
        Q = (S2 @ np.array([[c, sn], [-sn, c]])) / C                # rotacionado, em células
        for x0, y0 in cand:
            q = (Q + [x0, y0]).astype(int)
            ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
            sc = occ[q[ok, 0], q[ok, 1]].sum() / len(q)
            if sc > melhor[0]:
                melhor = (sc, (yaw, x0, y0))
    sc, (yaw, x0, y0) = melhor
    for _ in range(2):                                           # refino fino
        best = melhor
        for dy in np.radians(np.arange(-3, 3.1, 0.5)):
            c, sn = np.cos(yaw + dy), np.sin(yaw + dy)
            Q = (S2 @ np.array([[c, sn], [-sn, c]])) / C
            for dx in range(-4, 5):
                for dz in range(-4, 5):
                    q = (Q + [x0 + dx, y0 + dz]).astype(int)
                    ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
                    v = occ[q[ok, 0], q[ok, 1]].sum() / len(q)
                    if v > best[0]:
                        best = (v, (yaw + dy, x0 + dx, y0 + dz))
        melhor = best; sc, (yaw, x0, y0) = melhor
    x, y = np.array([x0, y0]) * C + lo
    s.close()
    return {"x": round(float(x), 2), "y": round(float(y), 2), "yaw_graus": round(float(np.degrees(yaw)) % 360, 1),
            "encaixe_%": round(100 * float(sc), 1), "quat": [0, 0, round(float(np.sin(yaw / 2)), 4), round(float(np.cos(yaw / 2)), 4)]}
