"""Tato da Dex3 na simulação, no formato dos datasets reais: 9 almofadas por mão (polegar base e ponta, médio base e ponta,
indicador base e ponta, palma 1-3), em kPa acima do repouso. A almofada só existe na face de dentro: conta só a força que
empurra o dedo no sentido de abrir."""
import numpy as np
ELOS = ("thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1", "palm"); N = 9
KPA_POR_N = np.array(([.3] * 6 + [.02] * 3) * 2, np.float32)      # pega real da caneca (cafe3_01): ponta do polegar 8,6, médio 5,0, indicador 5,6; a palma real quase não acusa


class Tato:
    def __init__(self, nomes_corpos, xml, fecha):
        """fecha: {"left"/"right": [sinal de fechar de thumb_1, thumb_2, middle_0, middle_1, index_0, index_1]}"""
        import mujoco
        m = mujoco.MjModel.from_xml_path(str(xml)); self.i, self.d = {}, {}
        for l in ("left", "right"):
            for k, e in enumerate(ELOS):
                achados = [i for i, n in enumerate(nomes_corpos) if n.startswith(f"{l}_hand_{e}")]
                if not achados:
                    continue
                self.i[l, k] = achados[0]
                if e == "palm":
                    n = np.array([0, 1. if l == "right" else -1., 0]); self.d[l, k] = n; continue      # a palma olha para a caneca (tarefas.PALMA)
                b = m.body(f"{l}_hand_{e}_link"); eixo = m.jnt_axis[b.jntadr[0]]; f = {"thumb_1": "thumb_2", "middle_0": "middle_1", "index_0": "index_1"}.get(e)
                u = m.body(f"{l}_hand_{f}_link").pos if f else b.pos; v = fecha[l][k] * np.cross(eixo, u / np.linalg.norm(u)); self.d[l, k] = v / np.linalg.norm(v)
        self.nomes = [nomes_corpos[i] for i in self.i.values()]

    def le(self, F, Q):
        """F (corpos, 3) em N no mundo; Q (corpos, 4) wxyz. Devolve (18,) newtons: 9 da esquerda, 9 da direita."""
        s = np.zeros(18, np.float32)
        for (l, k), i in self.i.items():
            f, (w, *v) = F[i], Q[i]; v = np.array(v); x = f + 2 * np.cross(-v, np.cross(-v, f) + w * f); p = max(0., -float(x @ self.d[l, k])); o = 0 if l == "left" else 9
            if k == 6: s[o + 6:o + 9] = p / 3
            else: s[o + k] = p
        return s


def kpa(newtons, rng=None):
    """Newtons -> kPa como o sensor real: repouso com ruído pequeno (mediana real 0,05) e teto."""
    x = np.clip(np.asarray(newtons, np.float32) * KPA_POR_N, 0, 40)
    return x + np.abs(rng.normal(0, .07, x.shape)).astype(np.float32) if rng is not None else x
