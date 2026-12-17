#!/usr/bin/env python
"""MAPA 3D DA SALA (09/11/2026) — nvblox + FAST-LIO2: o robô pode andar, o mapa fica preso na SALA e se limpa sozinho.

Etapa 1 do "ER-1 que sabe onde as coisas estão". Diferente do mapa_nvblox.py (03/11, preso à pelve, robô parado):
  - POSE: o FAST-LIO2 (MID-360 + IMU) dá a pose do corpo na sala; a sala começa onde o FAST-LIO ligou. Chega pela
    ponte ROS->ZMQ (slam_lio/g1_lio_ponte/scripts/ponte_lio_zmq.py, tcp://pgx:5570) junto com a varredura no corpo;
  - LIDAR -> nvblox como imagem de distância (mapa 0, 4 cm), já sem os pontos do próprio corpo (juntas :6001 + FK);
  - D435i -> profundidade + cor (mapa 1, 2 cm, até 2,5 m), na pose do FAST-LIO interpolada no instante do quadro,
    com a calibração câmera-lidar da caixa (mapa_ocupacao.RCL_D435/PCL_D435);
  - O QUE SE MEXE SOME: cada raio que atravessa um lugar livre o limpa, e o TSDF DINÂMICO do nvblox sobrescreve na hora
    quando a medida nova discorda da guardada em mais de --dinamico m (pessoa que saiu, objeto que mudou de lugar).
    --decai N (s) esquece aos poucos o que não é mais visto (desligado: o robô deve LEMBRAR da sala);
  - HTTP :8605  /sala.json (malhas da sala, a pose, o rastro e T_pelve_sala para as cabines desenharem em volta do
    G1), /sala_pose.json (leve, ~4 Hz), /limpa.

09/11 (noite) — POSE DA UNITREE (--pose unitree, o padrão agora): o FAST-LIO se perdia na translação; a localização
da Unitree (slam_unitree.py localizar + ponte, robô :5572) não. A pose dela é a do LIDAR DESVIRADO no mapa salvo
(sala.pcd), e a varredura vem crua do nosso formato (lidar_ponte_unitree.py, robô :5558). A SALA passa a ser o quadro
do mapa da Unitree (o mesmo do Studio "mapa Unitree", da Navegação e dos objetos). Com a pose boa, a LIMPEZA volta
(--limpa-s 5): o que o lidar enxerga através some do mapa (as manchas de quem andou perto).
  SALVAR / CARREGAR: GET /salva grava ~/mapas/sala_unitree.npz (nuvem do lidar + da câmera); --carrega o lê na
  partida. --congela 1: só carrega e mostra (não junta nem limpa) — mapa pronto, a Unitree só localiza.

    bash lerobot-ext/wla/sobe_mapa_sala.sh          (env ~/nvblox_teste/env; FAST-LIO no ar: roslaunch g1_lio_ponte fast_lio_g1.launch)
"""
import argparse
import base64
import json
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
import zmq
from scipy.spatial.transform import Rotation as Rt, Slerp

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent))
import mapa_ocupacao as mo  # noqa: E402
from fk_g1 import FK  # noqa: E402
from odometria_fusao import FusaoOdom, inv  # noqa: E402  (09/11: pernas do G1 + FAST-LIO pela postura)
from nvblox_torch.mapper import Mapper, QueryType  # noqa: E402
from nvblox_torch.mapper_params import MapperParams  # noqa: E402
from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType  # noqa: E402
from nvblox_torch.sensor import Sensor  # noqa: E402

# extrinsic_T do FAST-LIO (g1_mid360.yaml): o lidar no referencial do corpo (= o IMU do MID-360), sem rotação
T_CORPO_LIDAR = np.array([-0.011, 0.02329, -0.04412])
FOV_LIDAR = np.radians(104.0)       # ±52° (o modelo de lidar do nvblox é simétrico; o MID-360 virado vê -52..+7°)
N_AZ, N_EL = 1440, 104              # 0,25° x 1° (múltiplos de 8)
JANELA_LIDAR = 0.5                  # s: a varredura do MID-360 não se repete; 0,5 s enche a imagem (menos listras)
MAX_TRI = 250000


class NuvemSala:
    """09/11: a NUVEM ACUMULADA da sala (como o mapa do LIO-SAM): todo ponto que o lidar já viu fica no lugar, um por
    cubo de VOX m (o mais novo ganha), inclusive o que está longe e com poucos pontos (que nunca vira superfície no
    TSDF). COR: a câmera pinta os pontos que ela enxerga (conferindo a profundidade); o resto sai pela altura.
    LIMPEZA: de tempos em tempos, o ponto que o TSDF do lidar mostra LIVRE (distância > LIVRE, com peso) é apagado
    (pessoa que saiu, objeto que mudou)."""
    def __init__(self, vox=0.04, maximo=1_500_000, livre=0.12, mapa=0):
        self.VOX, self.MAX, self.livre, self.mapa = vox, maximo, livre, mapa   # mapa: qual TSDF limpa (0 lidar, 1 câmera)
        self.chave = np.zeros(0, np.int64)
        self.pos = np.zeros((0, 3), np.float32)
        self.cor = np.zeros((0, 3), np.uint8)
        self.tem_cor = np.zeros(0, bool)
        self.trava = threading.Lock()
        self.versao = 0

    def _chaves(self, W):
        i = np.floor(W / self.VOX).astype(np.int64) + (1 << 20)
        return (i[:, 0] << 42) | (i[:, 1] << 21) | i[:, 2]

    def junta(self, W, C=None):
        if not len(W):
            return
        k = self._chaves(W)
        k, u = np.unique(k, return_index=True)
        W = W[u].astype(np.float32)
        C = None if C is None else C[u].astype(np.uint8)
        with self.trava:
            j = np.searchsorted(self.chave, k)
            ja = (j < len(self.chave)) & (self.chave[np.minimum(j, len(self.chave) - 1)] == k) if len(self.chave) else \
                np.zeros(len(k), bool)
            self.pos[j[ja]] = W[ja]                                   # o mais novo ganha (o objeto se mexeu pouco)
            if C is not None:
                self.cor[j[ja]], self.tem_cor[j[ja]] = C[ja], True
            nk, nW = k[~ja], W[~ja]
            if len(nk):
                o = np.argsort(np.concatenate([self.chave, nk]), kind="stable")
                nC = C[~ja] if C is not None else np.zeros((len(nk), 3), np.uint8)
                self.chave = np.concatenate([self.chave, nk])[o]
                self.pos = np.concatenate([self.pos, nW])[o]
                self.cor = np.concatenate([self.cor, nC])[o]
                self.tem_cor = np.concatenate([self.tem_cor, np.full(len(nk), C is not None)])[o]
                if len(self.chave) > self.MAX:                       # cheio: tira uma amostra (não deve acontecer numa sala)
                    m = np.sort(np.random.default_rng().choice(len(self.chave), self.MAX, replace=False))
                    self.chave, self.pos, self.cor, self.tem_cor = self.chave[m], self.pos[m], self.cor[m], self.tem_cor[m]
            self.versao += 1

    def pinta(self, T_sc, Z, rgb, K, alcance=3.0):
        """A cor da câmera nos pontos que ela vê de verdade (o ponto bate com a profundidade medida, ±4 cm)."""
        with self.trava:
            if not len(self.pos):
                return
            R, t = T_sc[:3, :3], T_sc[:3, 3]
            Pc = (self.pos - t) @ R                                   # na câmera
            ok = (Pc[:, 2] > 0.25) & (Pc[:, 2] < alcance)
            idx = np.nonzero(ok)[0]
            if not len(idx):
                return
            u = np.round(K["fx"] * Pc[idx, 0] / Pc[idx, 2] + K["cx"]).astype(int)
            v = np.round(K["fy"] * Pc[idx, 1] / Pc[idx, 2] + K["cy"]).astype(int)
            den = (u >= 0) & (u < Z.shape[1]) & (v >= 0) & (v < Z.shape[0])
            idx, u, v = idx[den], u[den], v[den]
            bate = np.abs(Z[v, u] - Pc[idx, 2]) < 0.04
            idx, u, v = idx[bate], u[bate], v[bate]
            if len(idx):
                self.cor[idx] = rgb[v, u]
                self.tem_cor[idx] = True
                self.versao += 1

    def limpa_livres(self, sala, livre=None):
        livre = self.livre if livre is None else livre
        """Apaga os pontos em lugar que o TSDF do lidar hoje vê LIVRE."""
        with self.trava:
            P = self.pos.copy()
        if not len(P):
            return 0
        with sala.gpu:
            q = sala.nv.query_layer(QueryType.TSDF, torch.from_numpy(P).cuda(), mapper_id=self.mapa).cpu().numpy()
        apaga = (q[:, 1] > 0.5) & (q[:, 0] > livre)
        if apaga.any():
            with self.trava:
                if len(self.pos) == len(P):                           # ninguém juntou no meio (senão fica para a próxima)
                    m = ~apaga
                    self.chave, self.pos, self.cor, self.tem_cor = self.chave[m], self.pos[m], self.cor[m], self.tem_cor[m]
                    self.versao += 1
        return int(apaga.sum())

    def salva(self):
        with self.trava:
            return {"pos": self.pos.copy(), "cor": self.cor.copy(), "tem_cor": self.tem_cor.copy()}

    def carrega(self, pos, cor, tem_cor):
        with self.trava:
            self.chave = np.zeros(0, np.int64)
            self.pos = np.zeros((0, 3), np.float32)
            self.cor = np.zeros((0, 3), np.uint8)
            self.tem_cor = np.zeros(0, bool)
        self.junta(pos, None)
        with self.trava:        # a cor de volta, pela chave (junta ordena)
            k = self._chaves(pos)
            j = np.searchsorted(self.chave, k)
            ok = (j < len(self.chave)) & (self.chave[np.minimum(j, len(self.chave) - 1)] == k)
            self.cor[j[ok]], self.tem_cor[j[ok]] = cor[ok], tem_cor[ok]
            self.versao += 1

    def copia(self):
        with self.trava:
            P, C, tc = self.pos.copy(), self.cor.copy(), self.tem_cor.copy()
        g = np.clip(110 + 60 * P[:, 2], 70, 200).astype(np.uint8) if len(P) else np.zeros(0, np.uint8)
        C[~tc] = np.stack([g, g, np.minimum(g + 25, 255)], 1)[~tc]    # sem cor da câmera: cinza pela altura
        return P, C


def nuvem_npz(lidar, cam, perto=0.03):
    """09/11: a nuvem da sala para o app: a da CÂMERA (1 cm, colorida, precisa perto) + a do LIDAR (4 cm, a sala toda),
    sem os pontos do lidar a menos de `perto` m de algum ponto da câmera (o ruído de ~2 cm do MID-360 em cima da
    caneca deformava os objetos da mesa)."""
    import io
    from scipy.spatial import cKDTree
    Pl, Cl = lidar.copia()
    Pc, Cc = cam.copia()
    if len(Pc) and len(Pl):
        longe = cKDTree(Pc).query(Pl, distance_upper_bound=perto)[0] > perto
        Pl, Cl = Pl[longe], Cl[longe]
    P, C = np.concatenate([Pl, Pc]), np.concatenate([Cl, Cc])
    b = io.BytesIO()
    np.savez(b, mm=np.clip(np.round(P * 1000), -32767, 32767).astype(np.int16), cor=C)
    return b.getvalue()


def T44(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


class Sala:
    def __init__(self, a):
        par = MapperParams()
        pi = par.get_projective_integrator_params()
        pi.projective_dynamic_tsdf_integrator_discrepancy_threshold_m = float(a.dinamico)
        pi.lidar_projective_integrator_max_integration_distance_m = float(a.alcance)
        par.set_projective_integrator_params(pi)
        mi = par.get_mesh_integrator_params()
        mi.mesh_integrator_min_weight = a.peso_min
        par.set_mesh_integrator_params(mi)
        self.nv = Mapper(voxel_sizes_m=[a.vox_lidar, a.vox_cam],
                         integrator_types=[ProjectiveIntegratorType.TSDF, ProjectiveIntegratorType.TSDF],
                         mapper_parameters=par)
        self.ID_LIDAR, self.ID_CAM = 0, 1
        # ERRO do nvblox_torch (py_sensor.cu fromLidar): repassa (vertical_fov, min_range) TROCADOS (ver mapa_nvblox.py)
        self.sensor_lidar = Sensor.from_lidar(N_AZ, N_EL, 0.15, float(FOV_LIDAR))
        self.rpe, self.rpa = FOV_LIDAR / (N_EL - 1), 2 * np.pi / N_AZ
        self.polar0 = np.pi / 2 - (FOV_LIDAR / 2 + self.rpe / 2)
        self.az0 = -np.pi - self.rpa / 2
        self.gpu, self.trava = threading.Lock(), threading.Lock()
        self.poses = deque(maxlen=400)          # (t, T_sala_corpo)
        self.rastro = deque(maxlen=600)         # xyz do corpo na sala, 1 a cada ~0,2 s
        self.malha, self.ms, self.n = None, {}, {"lidar": 0, "cam": 0}
        self.T_pelve_lidar = None               # FK: o lidar (desvirado) na pelve, para filtrar o corpo e as cabines
        self.colisao = np.zeros((0, 7))
        self.t_lio = self.t_cam = 0.0
        self.a = a
        self.quadro, self.congela = ("unitree" if a.pose == "unitree" else "sala"), bool(a.congela)
        self.fusao = FusaoOdom(a.robo) if a.fusao and a.pose != "unitree" else None
        self.usa_fusao = bool(a.usa_fusao)
        self.nuvem = NuvemSala(0.04, 1_500_000, livre=a.livre, mapa=0)        # lidar: a sala toda
        self.nuvem_cam = NuvemSala(0.01, 2_500_000, livre=0.03, mapa=1)        # câmera: fina, perto, colorida

    # ── poses ──
    def pose_em(self, t):
        """T_sala_corpo no instante t (interpola entre as poses do FAST-LIO; fora delas, a mais perto se < 0,15 s)."""
        with self.trava:
            P = list(self.poses)
        if not P:
            return None
        ts = np.array([p[0] for p in P])
        if t <= ts[0] or t >= ts[-1]:
            k = 0 if t <= ts[0] else -1
            return P[k][1] if abs(ts[k] - t) < 0.15 else None
        i = int(np.searchsorted(ts, t))
        (t0, A), (t1, B) = P[i - 1], P[i]
        s = (t - t0) / max(1e-6, t1 - t0)
        R = Slerp([0, 1], Rt.from_matrix([A[:3, :3], B[:3, :3]]))(s).as_matrix()
        return T44(R, (1 - s) * A[:3, 3] + s * B[:3, 3])

    # ── entradas ──
    def integra_lidar(self, U, T_sU):
        """U: pontos no lidar desvirado (x frente, z cima); T_sU: o lidar na sala."""
        r = np.linalg.norm(U, axis=1)
        v = np.floor((np.arccos(np.clip(U[:, 2] / np.maximum(r, 1e-6), -1, 1)) - self.polar0) / self.rpe).astype(int)
        u = np.floor((np.arctan2(U[:, 1], U[:, 0]) - self.az0) / self.rpa).astype(int) % N_AZ
        ok = (v >= 0) & (v < N_EL) & (r > 0.15)
        img = np.full(N_EL * N_AZ, np.inf, np.float32)
        np.minimum.at(img, v[ok] * N_AZ + u[ok], r[ok].astype(np.float32))
        img[~np.isfinite(img)] = 0.0              # 0 = sem medida (não limpa nada)
        t0 = time.time()
        with self.gpu:
            self.nv.add_depth_frame(torch.from_numpy(img.reshape(N_EL, N_AZ)).cuda(),
                                    torch.from_numpy(T_sU.astype(np.float32)), self.sensor_lidar, mapper_id=self.ID_LIDAR)
        self.ms["lidar"] = round((time.time() - t0) * 1000, 1)
        self.n["lidar"] += 1

    def integra_cam(self, Z, rgb, T_sc, sensor):
        t0 = time.time()
        with self.gpu:
            pose = torch.from_numpy(T_sc.astype(np.float32))
            self.nv.add_depth_frame(torch.from_numpy(Z).cuda(), pose, sensor, mapper_id=self.ID_CAM)
            cor = torch.from_numpy(np.ascontiguousarray(rgb)).cuda()
            self.nv.add_color_frame(cor, pose, sensor, mapper_id=self.ID_CAM)
            # 09/11: a COR também na superfície do lidar (a sala inteira): onde a câmera passa, pinta as paredes,
            # a mesa e o chão de verdade; o que ela nunca viu fica cinza pela altura
            self.nv.add_color_frame(cor, pose, sensor, mapper_id=self.ID_LIDAR)
        self.ms["cam"] = round((time.time() - t0) * 1000, 1)
        self.n["cam"] += 1

    # ── saídas ──
    def atualiza_malha(self, decai):
        t0 = time.time()
        Vs, Ts, Cs, base = [], [], [], 0
        with self.gpu:
            if decai:
                self.nv.decay()
            self.nv.update_color_mesh()
            for mid in (self.ID_LIDAR, self.ID_CAM):
                m = self.nv.get_color_mesh(mid)
                V_, T_ = m.vertices().cpu().numpy(), m.triangles().cpu().numpy()
                C_ = m.vertex_colors().cpu().numpy() if len(V_) else None
                if len(V_):
                    if mid == self.ID_LIDAR:   # lidar: a cor da câmera onde ela já viu; o resto, cinza pela altura
                        g = np.clip(110 + 60 * V_[:, 2], 70, 200).astype(np.uint8)
                        cinza = np.stack([g, g, np.minimum(g + 25, 255)], 1)
                        sem_cor = C_ is None or len(C_) != len(V_)
                        if sem_cor:
                            C_ = cinza
                        else:
                            C_ = np.asarray(C_, np.uint8)
                            nunca = C_.astype(int).sum(1) < 6     # nvblox: cor (0,0,0) = nenhum quadro de cor ali
                            C_[nunca] = cinza[nunca]
                    Vs.append(V_); Ts.append(T_ + base); Cs.append(C_); base += len(V_)
        if not Vs:
            self.malha = None
            return
        V, T, C = np.concatenate(Vs), np.concatenate(Ts), np.concatenate(Cs)
        if len(Vs) == 2 and len(Vs[1]):   # 09/11: perto, onde a câmera tem superfície, sai a do lidar (era dupla e borrada)
            from scipy.spatial import cKDTree
            nl = len(Vs[0])
            perto = cKDTree(Vs[1]).query(V[:nl], distance_upper_bound=0.05)[0] <= 0.05
            ruim = perto[T[np.all(T < nl, axis=1)]].any(1) if nl else np.zeros(0, bool)
            T_l = T[np.all(T < nl, axis=1)]
            T = np.concatenate([T_l[~ruim], T[~np.all(T < nl, axis=1)]])
        if len(T) > MAX_TRI:
            T = T[np.random.default_rng().choice(len(T), MAX_TRI, replace=False)]
        usados = np.unique(T.ravel())
        nova = np.full(len(V), -1, np.int64)
        nova[usados] = np.arange(len(usados))
        self.versao = getattr(self, "versao", 0) + 1   # a página só baixa a malha quando muda
        self.malha = (np.clip(np.round(V[usados] * 1000), -32767, 32767).astype(np.int16),
                      nova[T].astype(np.uint32), C[usados].astype(np.uint8))
        self.ms["malha"] = round((time.time() - t0) * 1000, 1)

    def pose_json(self):
        with self.trava:
            T = self.poses[-1][1] if self.poses else None
            rastro = [list(map(lambda x: round(float(x), 3), p)) for p in self.rastro]
        d = {"t": time.time(), "lio_vivo": time.time() - self.t_lio < 1.0, "cam_viva": time.time() - self.t_cam < 2.0,
             "rastro": rastro, "malha_v": getattr(self, "versao", 0),
             "nuvem_v": self.nuvem.versao + self.nuvem_cam.versao,
             "nuvem_n": int(len(self.nuvem.pos) + len(self.nuvem_cam.pos)),
             "odometria": ("FAST-LIO + pernas" if self.usa_fusao else "FAST-LIO (pernas só comparando)")
             if self.fusao is not None and self.fusao.viva() else "só FAST-LIO",
             "fusao": None if self.fusao is None else self.fusao.info,
             "quadro": getattr(self, "quadro", "sala"), "fonte_pose": getattr(self, "fonte_pose", None),
             "congelado": bool(getattr(self, "congela", False))}
        if d["quadro"] == "unitree":
            d["odometria"] = f"Unitree ({d['fonte_pose']})" 
        if T is not None:
            d["T_sala_corpo"] = np.round(T, 4).tolist()
            if self.T_pelve_lidar is not None:   # a sala vista da pelve: T_pelve_sala = T_pelve_lidar · T_lidar_corpo · T_corpo_sala
                T_sala_lidar = T @ T44(np.eye(3), T_CORPO_LIDAR)
                d["T_pelve_sala"] = np.round(self.T_pelve_lidar @ np.linalg.inv(T_sala_lidar), 4).tolist()
        return d

    def json(self):
        d = self.pose_json()
        d.update(pronto=True, ms=self.ms, n=self.n)
        m = self.malha
        if m is not None:
            d["malha"] = {"v_mm_b64": base64.b64encode(m[0].tobytes()).decode(),
                          "tri_b64": base64.b64encode(m[1].tobytes()).decode(),
                          "cor_b64": base64.b64encode(m[2].tobytes()).decode(),
                          "n_v": int(len(m[0])), "n_tri": int(len(m[1]))}
        return d


def laco_corpo(a, sala):
    """As juntas (:6001) -> o lidar na pelve e as cápsulas do corpo (para tirar o próprio robô do mapa)."""
    ctx = zmq.Context.instance()
    fk, robo = FK(), mo.Robo(ctx, a.robo)
    C_torso = np.eye(3)
    cal = Path("~/mapas/calib_lidar_camera.json").expanduser()
    if cal.exists():
        C_torso = np.array(json.loads(cal.read_text())["lidar_correcao_torso"])
    while True:
        q, vivo = robo.q29()
        if vivo:
            R_tp, p_tp = mo.cadeia_pts(fk, q, "right")[1]
            sala.T_pelve_lidar = T44(R_tp @ C_torso @ mo.R_URDF, p_tp + R_tp @ mo.P_LIDAR)   # lidar DESVIRADO
            sala.colisao = mo.corpo_colisao(fk, q)
        time.sleep(0.1)


def sem_corpo(sala, U):
    """Tira os pontos (lidar desvirado) que caem no tronco/cabeça ou nas cápsulas do corpo."""
    T = sala.T_pelve_lidar
    if T is None or not len(U):
        return U
    W = U @ T[:3, :3].T + T[:3, 3]
    fora = np.linalg.norm(U, axis=1) > 0.15
    fora[fora] = ~mo.dentro_do_corpo(W[fora], sala.colisao)
    return U[fora]


def laco_lidar(a, sala):
    ctx = zmq.Context.instance()
    s = ctx.socket(zmq.SUB)
    s.setsockopt_string(zmq.SUBSCRIBE, "")
    s.setsockopt(zmq.RCVHWM, 8)
    s.setsockopt(zmq.RCVTIMEO, 2000)
    s.connect(a.lio)
    junta, t_j, ult_r = [], time.time(), 0.0
    print(f"🛰  FAST-LIO por {a.lio}", flush=True)
    while True:
        try:
            cab, b = s.recv_multipart()
        except zmq.Again:
            continue
        h = json.loads(cab)
        T_sc = T44(Rt.from_quat(h["q"]).as_matrix(), np.array(h["p"]))   # o corpo na sala (FAST-LIO puro)
        T_cl = T44(np.eye(3), T_CORPO_LIDAR)
        if sala.fusao is not None and sala.T_pelve_lidar is not None and sala.fusao.viva():
            # 09/11: a pose do FAST-LIO vai para a pelve pela postura, junta com as pernas e volta para o corpo
            T_sp = sala.fusao.corrige(h["t"], T_sc @ T_cl, sala.T_pelve_lidar)
            # 09/11 (tarde): o MAPA usa o FAST-LIO puro (as varreduras dele são as que geram a pose dele: no giro, a
            # fusão com as pernas ficava um pouco atrás e os pontos caíam tortos). A fusão segue calculada (painel
            # Odometria) e entra só com --usa-fusao 1.
            if a.usa_fusao:
                T_sc = T_sp @ sala.T_pelve_lidar @ inv(T_cl)
        with sala.trava:
            sala.poses.append((h["t"], T_sc))
            if h["t"] - ult_r > 0.2:
                sala.rastro.append(T_sc[:3, 3].copy())
                ult_r = h["t"]
        sala.t_lio = time.time()
        U = np.frombuffer(b, np.float32).reshape(-1, 3) - T_CORPO_LIDAR     # no lidar desvirado (sem rotação)
        # 09/11: cada varredura vai para a SALA com a SUA pose (antes a janela inteira ia na pose do fim: girando a
        # ~100°/s as varreduras do começo caíam até ~50° fora do lugar e a sala "escorregava")
        T_sl = T_sc @ T_cl
        Us = sem_corpo(sala, U)
        junta.append(Us @ T_sl[:3, :3].T + T_sl[:3, 3])
        if time.time() - t_j >= JANELA_LIDAR:
            W = np.concatenate(junta)                                     # na sala
            sala.nuvem.junta(W)
            sala.integra_lidar((W - T_sl[:3, 3]) @ T_sl[:3, :3], T_sl)    # de volta ao lidar do instante final
            junta, t_j = [], time.time()


def laco_cam(a, sala, periodo=0.2):
    from robot.Scripts_Prometheus_int.sim.sensor_utils import ImageUtils, SensorClient
    K = mo.K_D435
    R_lc = mo.RCL_D435.T                                   # a câmera no lidar: R = Rcl^T, t = -Rcl^T Pcl
    T_lc = T44(R_lc, -R_lc @ mo.PCL_D435)
    T_cl_corpo = T44(np.eye(3), T_CORPO_LIDAR) @ T_lc       # a câmera no corpo
    cli = SensorClient()
    cli.start_client(server_ip=a.robo, port=5555)
    sensor, ult = None, 0.0
    while True:
        try:
            msg = cli.receive_message()
            if time.time() - ult < periodo or sala.congela:
                continue
            ims = msg.get("images") or {}
            if "head_d435_depth" not in ims or "head_d435_raw" not in ims:
                continue
            t_q = float((msg.get("timestamps") or {}).get("head_d435_depth", time.time()))
            if sala.quadro == "unitree":     # as poses da Unitree estão na hora da PGX (chegada), não na do robô
                t_q = time.time() - a.atraso_lidar
            T_s = sala.pose_em(t_q)
            if T_s is None:
                continue
            ult = time.time()
            Z = ImageUtils.decode_depth_image(ims["head_d435_depth"]).astype(np.float32) / 1000.0
            cor = ImageUtils.decode_image(ims["head_d435_raw"])
            Z[(Z < 0.25) | (Z > a.cam_max)] = 0.0
            # 09/11: sem os "pixels voando" da D435i nas bordas dos objetos (a profundidade salta entre vizinhos)
            import cv2
            Zi = np.where(Z > 0, Z, 99.0).astype(np.float32)
            k3 = np.ones((5, 5), np.uint8)
            salto = cv2.dilate(Z, k3) - cv2.erode(Zi, k3)
            Z[(salto > 0.02 + 0.03 * Z) | (cv2.erode(Zi, k3) > 50)] = 0.0
            if sensor is None:
                sensor = Sensor.from_camera(K["fx"], K["fy"], K["cx"], K["cy"], Z.shape[1], Z.shape[0])
                print(f"📷 D435i no nvblox: {Z.shape[1]}x{Z.shape[0]}, até {a.cam_max} m", flush=True)
            # as mãos/braços na frente da câmera não viram parede: pixels que caem dentro do corpo ficam sem medida
            if sala.T_pelve_lidar is not None and len(sala.colisao):
                vv, uu = np.nonzero(Z[::2, ::2] > 0)
                vv, uu = vv * 2, uu * 2
                if len(vv):
                    Zv = Z[vv, uu]
                    Pc = np.c_[(uu - K["cx"]) / K["fx"] * Zv, (vv - K["cy"]) / K["fy"] * Zv, Zv]
                    T_pc = sala.T_pelve_lidar @ T_lc
                    W = Pc @ T_pc[:3, :3].T + T_pc[:3, 3]
                    dentro = mo.dentro_do_corpo(W, sala.colisao)
                    if dentro.any():
                        M = np.zeros(((Z.shape[0] + 1) // 2, (Z.shape[1] + 1) // 2), bool)
                        M[vv[dentro] // 2, uu[dentro] // 2] = True
                        Z[np.repeat(np.repeat(M, 2, 0), 2, 1)[:Z.shape[0], :Z.shape[1]]] = 0.0
            sala.integra_cam(Z, cor, T_s @ T_cl_corpo, sensor)
            sala.nuvem.pinta(T_s @ T_cl_corpo, Z, cor, K)
            # a nuvem FINA da câmera (até 1,5 m, 1 a cada 2 pixels): a forma certa da caneca e da chaleira
            T_sc_ = T_s @ T_cl_corpo
            vv, uu = np.nonzero(Z[::2, ::2] > 0)
            vv, uu = vv * 2, uu * 2
            Zv = Z[vv, uu]
            perto = Zv < 1.5
            vv, uu, Zv = vv[perto], uu[perto], Zv[perto]
            if len(Zv):
                Pc = np.c_[(uu - K["cx"]) / K["fx"] * Zv, (vv - K["cy"]) / K["fy"] * Zv, Zv]
                sala.nuvem_cam.junta(Pc @ T_sc_[:3, :3].T + T_sc_[:3, 3], cor[vv, uu])
            sala.t_cam = time.time()
        except Exception as e:  # noqa: BLE001
            print(f"   (câmera: {e!r})", flush=True)
            time.sleep(1)


ARQ_UNITREE = Path("~/mapas/sala_unitree.npz").expanduser()


def salva_mapa(sala, arq=ARQ_UNITREE):
    a, b = sala.nuvem.salva(), sala.nuvem_cam.salva()
    arq.parent.mkdir(parents=True, exist_ok=True)
    tmp = arq.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, l_pos=a["pos"], l_cor=a["cor"], l_tc=a["tem_cor"],
                        c_pos=b["pos"], c_cor=b["cor"], c_tc=b["tem_cor"], t=time.time())
    tmp.replace(arq)
    return {"ok": True, "arquivo": str(arq), "lidar": int(len(a["pos"])), "camera": int(len(b["pos"]))}


def carrega_mapa(sala, arq):
    d = np.load(arq)
    sala.nuvem.carrega(d["l_pos"], d["l_cor"], d["l_tc"])
    sala.nuvem_cam.carrega(d["c_pos"], d["c_cor"], d["c_tc"])
    print(f"📂 mapa carregado de {arq}: lidar {len(d['l_pos'])} + câmera {len(d['c_pos'])} pts", flush=True)


def laco_pose_unitree(a, sala):
    """A pose da localização da Unitree (lidar desvirado no mapa) -> sala.poses como T_sala_corpo (corpo = o do
    FAST-LIO, lidar - T_CORPO_LIDAR, para o resto do código seguir igual). Hora: a da CHEGADA aqui, a mesma usada
    nas varreduras (o relógio do PC interno do robô não é o da PGX)."""
    s = zmq.Context.instance().socket(zmq.SUB)
    s.setsockopt_string(zmq.SUBSCRIBE, "")
    s.setsockopt(zmq.RCVHWM, 50)
    s.setsockopt(zmq.RCVTIMEO, 2000)
    s.connect(f"tcp://{a.robo}:5572")
    inv_cl = T44(np.eye(3), -T_CORPO_LIDAR)
    ult_r = 0.0
    print(f"🛰  pose da Unitree por tcp://{a.robo}:5572", flush=True)
    while True:
        try:
            cab, _ = s.recv_multipart()
        except zmq.Again:
            continue
        h = json.loads(cab)
        if h.get("tipo") != "odom":
            continue
        t = time.time()
        T_sl = T44(Rt.from_quat(h["quat"]).as_matrix() @ mo.R_UNITREE_LIDAR, np.array(h["pos"], float))
        T_sc = T_sl @ inv_cl
        with sala.trava:
            sala.poses.append((t, T_sc))
            if t - ult_r > 0.2:
                sala.rastro.append(T_sc[:3, 3].copy())
                ult_r = t
        sala.t_lio = t
        sala.fonte_pose = h.get("fonte")


def laco_lidar_unitree(a, sala):
    """A varredura crua (lidar_ponte_unitree.py :5558, MID-360 de cabeça para baixo) -> desvirada -> sala."""
    s = zmq.Context.instance().socket(zmq.SUB)
    s.setsockopt_string(zmq.SUBSCRIBE, "")
    s.setsockopt(zmq.RCVHWM, 4)
    s.setsockopt(zmq.RCVTIMEO, 2000)
    s.connect(f"tcp://{a.robo}:5558")
    VIRA = mo.VIRADAS["rx"]
    T_cl = T44(np.eye(3), T_CORPO_LIDAR)
    junta, t_j = [], time.time()
    while True:
        try:
            _, b = s.recv_multipart()
        except zmq.Again:
            continue
        if a.congela:
            continue
        T_sc = sala.pose_em(time.time() - a.atraso_lidar)
        if T_sc is None:
            continue
        P = np.frombuffer(b, np.float32).reshape(-1, 4)[:, :3]
        r = np.linalg.norm(P, axis=1)
        U = P[(r > 0.3) & (r < a.alcance)] @ VIRA.T                       # no lidar desvirado
        T_sl = T_sc @ T_cl
        Us = sem_corpo(sala, U)
        junta.append(Us @ T_sl[:3, :3].T + T_sl[:3, 3])
        if time.time() - t_j >= JANELA_LIDAR:
            W = np.concatenate(junta)
            sala.nuvem.junta(W)
            sala.integra_lidar((W - T_sl[:3, 3]) @ T_sl[:3, :3], T_sl)
            junta, t_j = [], time.time()


def sobe_http(porta, sala):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            """09/11: /consulta {"pontos": [[x,y,z],...], "mapa": 0|1} -> {"tsdf": [[distância, peso],...]} na SALA
            (objetos_sala.py usa para saber se um objeto marcado ainda está lá)."""
            try:
                n = int(self.headers.get("Content-Length", 0) or 0)
                d = json.loads(self.rfile.read(n) or b"{}")
                if not self.path.startswith("/consulta"):
                    raise ValueError("rota")
                P = np.asarray(d.get("pontos") or [], np.float32).reshape(-1, 3)
                mid = int(d.get("mapa", 1))
                q = np.zeros((0, 2), np.float32)
                if len(P):
                    with sala.gpu:
                        q = sala.nv.query_layer(QueryType.TSDF, torch.from_numpy(P).cuda(), mapper_id=mid).cpu().numpy()
                b = json.dumps({"tsdf": np.round(q, 4).tolist()}).encode()
                self.send_response(200)
            except Exception as e:  # noqa: BLE001
                b = json.dumps({"erro": str(e)}).encode()
                self.send_response(400)
            try:
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path.startswith("/sala.json"):
                d = sala.json()
            elif self.path.startswith("/sala_pose.json"):
                d = sala.pose_json()
            elif self.path.startswith("/sala_nuvem.npz"):
                b = nuvem_npz(sala.nuvem, sala.nuvem_cam)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            elif self.path.startswith("/carrega"):
                carrega_mapa(sala, ARQ_UNITREE)
                d = {"ok": True}
            elif self.path.startswith("/congela"):
                sala.congela = sala.a.congela = "c=1" in self.path
                d = {"ok": True, "congelado": sala.congela}
            elif self.path.startswith("/salva"):
                d = salva_mapa(sala)
                print(f"💾 {d}", flush=True)
            elif self.path.startswith("/limpa"):
                with sala.gpu:
                    sala.nv.clear()
                sala.malha = None
                sala.nuvem = NuvemSala(0.04, 1_500_000, livre=sala.nuvem.livre, mapa=0)
                sala.nuvem_cam = NuvemSala(0.01, 2_500_000, livre=0.03, mapa=1)
                d = {"ok": True}
            else:
                self.send_response(404)
                self.end_headers()
                return
            b = json.dumps(d).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            except (BrokenPipeError, ConnectionResetError):
                pass   # o cliente (Studio/navegador) fechou no meio: normal

    srv = ThreadingHTTPServer(("0.0.0.0", porta), H)
    threading.Thread(target=srv.serve_forever, daemon=True, name="http").start()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robo", default="192.168.123.164")
    ap.add_argument("--lio", default="tcp://127.0.0.1:5570", help="ponte_lio_zmq.py")
    ap.add_argument("--porta", type=int, default=8605)
    ap.add_argument("--vox-lidar", type=float, default=0.04)
    ap.add_argument("--vox-cam", type=float, default=0.01, help="m: cubo do mapa da câmera (1 cm: objetos da mesa)")
    ap.add_argument("--alcance", type=float, default=12.0, help="m: até onde o lidar entra no mapa")
    ap.add_argument("--cam-max", type=float, default=1.8, help="m: até onde a profundidade da D435i entra (perto é melhor)")
    ap.add_argument("--dinamico", type=float, default=0.15,
                    help="m: medida nova que discorda da guardada em mais que isto sobrescreve na hora (<0 = desliga)")
    ap.add_argument("--decai", type=float, default=0.0, help="s entre 'esquecimentos' do que não é visto (0 = lembra)")
    ap.add_argument("--peso-min", type=float, default=3.0,
                    help="peso mínimo do TSDF para virar malha (máx. 5): mais alto = só superfície vista várias vezes")
    ap.add_argument("--cam", type=int, default=1)
    ap.add_argument("--limpa-s", type=float, default=0.0,
                    help="s entre as limpezas da nuvem acumulada (0 = DESLIGADA: no giro ela apagava paredes boas)")
    ap.add_argument("--livre", type=float, default=0.12, help="m: ponto com o TSDF do lidar mais livre que isto é apagado")
    ap.add_argument("--fusao", type=int, default=1, help="1 = calcula a fusão pernas (:6008) + FAST-LIO (diagnóstico)")
    ap.add_argument("--usa-fusao", type=int, default=1,
                    help="1 = o MAPA usa a fusão (rotação do FAST-LIO, posição das pernas); 0 = o FAST-LIO puro")
    ap.add_argument("--ganho", type=float, default=0.5, help="quanto cada pose do FAST-LIO puxa a estimativa (0..1)")
    ap.add_argument("--pose", choices=["unitree", "fastlio"], default="unitree",
                    help="unitree: localização da Unitree (:5572) + lidar cru (:5558); fastlio: o antigo (:5570)")
    ap.add_argument("--carrega", default="", help="npz salvo por /salva (vazio = começa sem nada; 'sim' = o padrão)")
    ap.add_argument("--congela", type=int, default=0, help="1 = só mostra o mapa carregado (não junta nem limpa)")
    ap.add_argument("--atraso-lidar", type=float, default=0.05, help="s: a varredura chega depois da pose (rede)")
    a = ap.parse_args()
    if a.pose == "unitree" and a.limpa_s == 0.0 and "--limpa-s" not in sys.argv:
        a.limpa_s = 5.0                      # com a pose boa a limpeza não apaga parede: liga
    sala = Sala(a)
    if a.carrega:
        arq = ARQ_UNITREE if a.carrega == "sim" else Path(a.carrega).expanduser()
        if arq.exists():
            carrega_mapa(sala, arq)
        else:
            print(f"⚠  {arq} não existe: começando vazio", flush=True)
    sobe_http(a.porta, sala)
    lacos = (laco_corpo,) + ((laco_pose_unitree, laco_lidar_unitree) if a.pose == "unitree" else (laco_lidar,))
    if a.cam:
        lacos += (laco_cam,)
    for alvo in lacos:
        threading.Thread(target=alvo, args=(a, sala), daemon=True, name=alvo.__name__).start()
    print(f"🏠 mapa da sala em http://0.0.0.0:{a.porta}/sala.json (nvblox, GPU {torch.cuda.get_device_name(0)})", flush=True)
    t_dec, t_log, t_limpa = time.time(), time.time(), time.time()
    while True:
        time.sleep(1.0)
        decai = a.decai > 0 and time.time() - t_dec >= a.decai
        if decai:
            t_dec = time.time()
        try:
            sala.atualiza_malha(decai)
        except Exception as e:  # noqa: BLE001
            print(f"   (malha: {e!r})", flush=True)
        if a.limpa_s > 0 and not sala.congela and time.time() - t_limpa > a.limpa_s:
            t_limpa = time.time()
            try:
                sala.ms["limpos"] = sala.nuvem.limpa_livres(sala) + sala.nuvem_cam.limpa_livres(sala)
            except Exception as e:  # noqa: BLE001
                print(f"   (limpeza da nuvem: {e!r})", flush=True)
        if time.time() - t_log > 10:
            t_log = time.time()
            m = sala.malha
            print(f"   nuvem lidar {len(sala.nuvem.pos)} pts ({int(sala.nuvem.tem_cor.sum())} com cor) + câmera "
                  f"{len(sala.nuvem_cam.pos)} · "
                  f"lidar {sala.n['lidar']} · câmera {sala.n['cam']} · {0 if m is None else len(m[1])} triângulos · "
                  f"ms {sala.ms} · {'Unitree' if a.pose == 'unitree' else 'FAST-LIO'} "
                  f"{'ok' if time.time() - sala.t_lio < 1 else 'PARADO'} · limpos {sala.ms.get('limpos', 0)}"
                  f" · fusão {sala.fusao.info if sala.fusao else 'desligada'}", flush=True)


if __name__ == "__main__":
    main()
