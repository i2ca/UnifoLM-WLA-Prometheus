"""alcance.py: escolhe o giro do tronco para a mão DIREITA antes de o robô real se mexer (30/12). Repete a conta do executor (fk_g1.ik) ao longo do caminho e confere, com as peças do
G1 em 3D, se o braço não encosta no peito nem no outro braço. Nasceu do teste de 30/12: com o tronco a 33 graus, a mão foi mandada para y +6, o ombro bateu no peito e ficou 30 s forçando."""
from pathlib import Path
import mujoco
import numpy as np
from fk_g1 import BRACO, FK, NOMES
from scipy.spatial.transform import Rotation
XML = Path(__file__).resolve().parent.parent / "lerobot-ext/assets/g1/g1_body29_hand14.xml"; D = BRACO["right"]


class Alcance:
    def __init__(self, repouso, peso_rot=.15, peso_repouso=.0002, folga=.001):
        self.fk, self.pr, self.prep, self.q0, self.folga = FK(), peso_rot, peso_repouso, np.array(repouso, float), folga
        m = self.m = mujoco.MjModel.from_xml_path(str(XML)); self.d = mujoco.MjData(m); m.geom_margin[:] = .01; m.geom_gap[:] = .01
        self.A = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in NOMES]; nome = [m.body(b).name for b in m.geom_bodyid]
        self.meu = np.array([n.startswith("right_") and any(k in n for k in ("shoulder_yaw", "elbow", "wrist", "hand")) for n in nome]); self.dir = np.array([n.startswith("right_") for n in nome])

    def bate_esq(self, q):
        """O mesmo para o braço ESQUERDO contra o tronco e o braço direito."""
        if not hasattr(self, "meuE"): n = [self.m.body(b).name for b in self.m.geom_bodyid]; self.meuE = np.array([x.startswith("left_") and any(k in x for k in ("shoulder", "elbow", "wrist", "hand")) and "shoulder_pitch" not in x for x in n]); self.esq = np.array([x.startswith("left_") for x in n])
        self.bate(q); d = self.d
        return max([-c.dist for c in d.contact[:d.ncon] if (self.meuE[c.geom1] and not self.esq[c.geom2]) or (self.meuE[c.geom2] and not self.esq[c.geom1])], default=-.01)

    def bate(self, q):
        """Maior invasão (m) do braço direito no resto do corpo; negativo = folga."""
        d = self.d; d.qpos[:] = 0; d.qpos[2] = d.qpos[3] = 1; d.qpos[self.A] = q; mujoco.mj_kinematics(self.m, d); mujoco.mj_comPos(self.m, d); mujoco.mj_collision(self.m, d)
        return max([-c.dist for c in d.contact[:d.ncon] if (self.meu[c.geom1] and not self.dir[c.geom2]) or (self.meu[c.geom2] and not self.dir[c.geom1])], default=-.01)

    def _ik(self, q, R, p, n=1):
        for _ in range(n): q, e, _g = self.fk.ik(q, "right", R, p, iters=15, peso_rot=self.pr, q_repouso=self.q0, peso_repouso=self.prep)
        return q, e

    def segue(self, q, low, R, p):
        """Acompanha a mão medida para saber como está o cotovelo (o executor não manda as juntas da direita)."""
        q = q.copy(); q[:15] = low; return self._ik(q, R, p)[0]

    def caminho(self, q, R1, p1, giro, passos=10):
        """(erro de posição final m, erro de giro final graus, pior invasão no caminho m) indo até lá em linha reta enquanto o tronco vai a `giro` (rad)."""
        R0, p0 = self.fk.pose(q, "right")[:2]; rel = Rotation.from_matrix(R1 @ R0.T).as_rotvec(); y0 = q[12]; pior = -.01; q = q.copy(); ini = self.bate(q)
        for k in range(1, passos + 1):
            s = k / passos; q[12] = y0 + (giro - y0) * s; q, e = self._ik(q, Rotation.from_rotvec(rel * s).as_matrix() @ R0, p0 + (p1 - p0) * s, 2); b = self.bate(q)
            if e > .03: return e + .01 * (passos - k), 99., pior      # nem no meio do caminho chega
            if b > max(-self.folga, ini - .001 * k): pior = max(pior, b); 
            if pior > -self.folga: return e, 0., pior
        R, p, _ = self.fk.pose_jac(q, "right"); self.fim = p.copy(); return float(np.linalg.norm(p - p1)), float(np.degrees(np.linalg.norm(Rotation.from_matrix(R1 @ R.T).as_rotvec()))), pior

    def escolhe(self, q, R1, p1, pedido=None, limite=34):
        """Giro (graus) que serve, começando pelo pedido (ou pelo atual) e abrindo aos poucos; None = nenhum serve. Devolve (giro, motivo de o giro atual não servir,
        ponto mais perto quando falta até 2,5 cm, senão None)."""
        c = np.degrees(q[12]) if pedido is None else float(pedido); motivo = ""; vistos = [c] + [g for k in range(1, 15) for g in (c + 5 * k, c - 5 * k)] + [limite, -limite]; perto = None
        for g in (g for g in vistos if abs(g) <= limite + .5):
            e, r, b = self.caminho(q, R1, p1, np.radians(g))
            if e < .008 and r < 20 and b <= -self.folga: return g, motivo, None
            if e < .025 and g > np.degrees(q[12]) - 15 and r < 20 and b <= -self.folga and (perto is None or e < perto[0] - .002): perto = (e, g, self.fim)
            motivo = motivo or ("o braço encostaria no peito" if b > -self.folga else "o braço não alcança")
        return (perto[1], motivo, perto[2]) if perto else (None, motivo, None)

    def sugere(self, q, R1, p1):
        """Nada serviu: até onde dá na mesma linha, e se virar a mão (yaw) resolve. Texto curto para o Claude decidir de uma vez."""
        p0 = self.fk.pose(q, "right")[1]; r = Rotation.from_matrix(R1).as_euler("xyz", degrees=True); c = float(np.degrees(q[12])); G = sorted({c, -30., -15., 0., 15., 30., 34.}, key=lambda g: abs(g - c)); S = []
        ok = lambda R, p: next((g for g in G if (lambda e: e[0] < .008 and e[1] < 20 and e[2] <= -self.folga)(self.caminho(q, R, p, np.radians(g), 6))), None)
        for f in (.85, .7, .5):
            g = ok(R1, p0 + (p1 - p0) * f)
            if g is not None: S.append(f"com a mesma orientação dá para ir até {np.round((p0 + (p1 - p0) * f) * 100, 1).tolist()}"); break
        for dy in (20, -20, 40, -40):
            g = ok(Rotation.from_euler("xyz", (r[0], r[1], r[2] + dy), degrees=True).as_matrix(), p1)
            if g is not None: S.append(f"esse ponto dá com yaw {r[2] + dy:.0f}"); break
        return "; ".join(S) or "nem virando a mão: aproxime o objeto ou o robô"
