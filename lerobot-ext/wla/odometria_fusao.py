"""FUSÃO DE ODOMETRIA (09/11/2026): pernas do G1 + FAST-LIO2, pela POSTURA do robô.

  - PREVISÃO: a odometria da Unitree (pernas + IMU da pelve, tcp://<robô>:6008 ~50 Hz, pose da PELVE no referencial
    dela) dá o movimento de curto prazo: suave, sem pulos, mas deriva com o tempo;
  - POSTURA: o lidar está na cabeça, em cima da cintura (yaw/roll/pitch) — a cinemática das juntas medidas
    (T_pelve_lidar) leva a pose do FAST-LIO (do LIDAR) para a PELVE, então o tronco girando não vira "o robô andou";
  - CORREÇÃO: cada pose do FAST-LIO (10 Hz) puxa a estimativa para ela aos poucos (ganho --ganho), o que tira a deriva
    das pernas; uma pose que discorda da previsão mais que o portão (salto de varredura ruim) é RECUSADA. Se as
    recusas seguirem por muito tempo (o FAST-LIO relocalizou de verdade), aceita a nova pose de uma vez.

Tudo em matrizes 4x4 no referencial da SALA (= camera_init do FAST-LIO).
"""
import json
import threading
import time
from collections import deque

import numpy as np
import zmq
from scipy.spatial.transform import Rotation as Rt


def T44(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return T44(R.T, -R.T @ t)


class FusaoOdom:
    # 09/11 (tarde): ROTAÇÃO e POSIÇÃO separadas. O lidar de cabeça para baixo vê quase só chão: o FAST-LIO acerta
    # a rotação (180° com 0,3° de erro contra as pernas) mas ESCORREGA na posição (achou 2,8 m andando só girando).
    # As pernas são o contrário: posição boa no curto prazo. Então a rotação segue o FAST-LIO (ganho alto, portão
    # largo) e a posição segue as pernas, com o FAST-LIO corrigindo devagar; salto de posição que as pernas não
    # confirmam é recusado, e só se o FAST-LIO insistir por vários segundos a posição dele é aceita de uma vez.
    def __init__(self, robo_ip, ganho_rot=0.8, ganho_pos=0.12, portao_m=0.15, portao_graus=20.0,
                 reset_rot=8, reset_pos=60, ganho=None):
        self.g_rot, self.g_pos = ganho_rot, ganho_pos
        self.portao_m, self.portao_r = portao_m, np.radians(portao_graus)
        self.reset_rot, self.reset_pos = reset_rot, reset_pos
        self.odom = deque(maxlen=600)            # (t, T_odom_pelve)
        self.T = None                            # T_sala_pelve na última correção
        self.t_T, self.T_odom_T = 0.0, None      # instante e a odometria das pernas nesse instante
        self.trava = threading.Lock()
        self.info = {"aceitas": 0, "recusadas": 0, "pos_recusadas": 0, "resets": 0, "inov_cm": 0.0, "inov_graus": 0.0,
                     "odom_hz": 0.0}
        self._seg_rot = self._seg_pos = 0
        s = zmq.Context.instance().socket(zmq.SUB)
        s.setsockopt_string(zmq.SUBSCRIBE, "")
        s.setsockopt(zmq.RCVHWM, 50)
        s.connect(f"tcp://{robo_ip}:6008")
        threading.Thread(target=self._laco, args=(s,), daemon=True, name="odom_pernas").start()

    def _laco(self, s):
        n, t0 = 0, time.time()
        while True:
            try:
                d = json.loads(s.recv())
                w, x, y, z = d["quat"]
                T = T44(Rt.from_quat([x, y, z, w]).as_matrix(), np.array(d["pos"], float))
                with self.trava:
                    self.odom.append((float(d["t"]), T))
                n += 1
                if time.time() - t0 > 2:
                    self.info["odom_hz"] = round(n / (time.time() - t0), 1)
                    n, t0 = 0, time.time()
            except Exception:  # noqa: BLE001
                time.sleep(0.05)

    def viva(self):
        with self.trava:
            return bool(self.odom) and time.time() - self.odom[-1][0] < 0.5

    def _odom_em(self, t):
        """T_odom_pelve no instante t (interpolada)."""
        with self.trava:
            O = list(self.odom)
        if not O:
            return None
        ts = np.array([o[0] for o in O])
        if t <= ts[0] or t >= ts[-1]:
            k = 0 if t <= ts[0] else -1
            return O[k][1] if abs(ts[k] - t) < 0.2 else None
        i = int(np.searchsorted(ts, t))
        (t0, A), (t1, B) = O[i - 1], O[i]
        s = (t - t0) / max(1e-6, t1 - t0)
        dR = Rt.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()
        return T44(A[:3, :3] @ Rt.from_rotvec(s * dR).as_matrix(), (1 - s) * A[:3, 3] + s * B[:3, 3])

    def preve(self, t):
        """T_sala_pelve no instante t: a última estimativa + o que as pernas andaram desde então."""
        if self.T is None:
            return None
        O = self._odom_em(t)
        if O is None or self.T_odom_T is None:
            return self.T
        return self.T @ (inv(self.T_odom_T) @ O)

    def corrige(self, t, T_sala_lidar, T_pelve_lidar):
        """Uma pose do FAST-LIO (do lidar) no instante t; devolve a T_sala_pelve fundida."""
        M = T_sala_lidar @ inv(T_pelve_lidar)              # a pelve na sala segundo o FAST-LIO + a postura
        O = self._odom_em(t)
        P = self.preve(t)
        if P is None or O is None:                         # começo (ou sem pernas): usa o FAST-LIO puro
            self.T, self.t_T, self.T_odom_T = M, t, O
            return M
        d = inv(P) @ M
        dt, dr = d[:3, 3], Rt.from_matrix(d[:3, :3]).as_rotvec()
        self.info["inov_cm"] = round(float(np.linalg.norm(dt)) * 100, 1)
        self.info["inov_graus"] = round(float(np.degrees(np.linalg.norm(dr))), 2)
        # rotação: o FAST-LIO manda (só um salto absurdo é recusado)
        if np.linalg.norm(dr) > self.portao_r:
            self._seg_rot += 1
            self.info["recusadas"] += 1
            if self._seg_rot >= self.reset_rot:
                self.info["resets"] += 1
                self.T, self.t_T, self.T_odom_T, self._seg_rot, self._seg_pos = M, t, O, 0, 0
                return M
            self.T, self.t_T, self.T_odom_T = P, t, O
            return P
        self._seg_rot = 0
        R_novo = P[:3, :3] @ Rt.from_rotvec(self.g_rot * dr).as_matrix()
        # posição: as pernas mandam; o FAST-LIO corrige devagar, e salto que as pernas não confirmam é recusado
        pos = P[:3, 3]
        dt_sala = M[:3, 3] - P[:3, 3]
        if np.linalg.norm(dt_sala) > self.portao_m:
            self._seg_pos += 1
            self.info["pos_recusadas"] += 1
            if self._seg_pos >= self.reset_pos:            # o FAST-LIO insistiu por ~6 s: aceita a posição dele
                self.info["resets"] += 1
                pos, self._seg_pos = M[:3, 3], 0
        else:
            self._seg_pos = 0
            pos = P[:3, 3] + self.g_pos * dt_sala
        self.info["aceitas"] += 1
        self.T = T44(R_novo, pos)
        self.t_T, self.T_odom_T = t, O
        return self.T
