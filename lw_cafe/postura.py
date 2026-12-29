"""Postura inicial com as mãos `sobe` metros acima da postura real (média do 1o quadro do cafe3_03), mesma orientação.
IK numérica no MJCF do G1; imprime o dicionário usado no cozinhas_web.py."""
import sys
from pathlib import Path

import mujoco
import numpy as np
XML = next((Path(__file__).resolve().parents[1] / "unitree-g1-mujoco").rglob(sys.argv[2] if len(sys.argv) > 2 else "g1_29dof*hand*.xml"))
POSE = {"left_shoulder_pitch": -.295, "left_shoulder_roll": .261, "left_shoulder_yaw": .632, "left_elbow": -.247,
        "left_wrist_roll": -.055, "left_wrist_pitch": .205, "left_wrist_yaw": -.923, "right_shoulder_pitch": -.409,
        "right_shoulder_roll": -.270, "right_shoulder_yaw": -.280, "right_elbow": .183, "right_wrist_roll": .181,
        "right_wrist_pitch": -.196, "right_wrist_yaw": .099}
sobe = float(sys.argv[1]) if len(sys.argv) > 1 else .16
m = mujoco.MjModel.from_xml_path(str(XML)); d = mujoco.MjData(m); J = lambda n: m.joint(n + "_joint")
for n, v in POSE.items():
    d.qpos[J(n).qposadr[0]] = v
mujoco.mj_forward(m, d); saida = {}
pel = d.body("pelvis").xpos.copy()
for l in ("left", "right"):
    b = m.body(f"{l}_wrist_yaw_link").id; js = [n for n in POSE if n.startswith(l)]; dof = [J(n).dofadr[0] for n in js]
    alvo, R0 = d.xpos[b] + (0, 0, sobe), d.xmat[b].reshape(3, 3).copy(); q0 = np.array([POSE[n] for n in js])
    for _ in range(400):
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, jp, jr, b)
        R = R0 @ d.xmat[b].reshape(3, 3).T; w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
        e = np.r_[alvo - d.xpos[b], .3 * w]; A = np.r_[jp[:, dof], .3 * jr[:, dof]]
        q = np.array([d.qpos[J(n).qposadr[0]] for n in js])
        P = np.linalg.solve(A.T @ A + 1e-3 * np.eye(7), A.T); q = q + P @ e + .02 * (np.eye(7) - P @ A) @ (q0 - q)
        for n, v in zip(js, q):
            lo, hi = J(n).range; d.qpos[J(n).qposadr[0]] = np.clip(v, lo + .03, hi - .03)
        mujoco.mj_forward(m, d)
    print(l, "punho na pelvis", (d.xpos[b] - pel).round(3), "erro mm", (1000 * np.linalg.norm(alvo - d.xpos[b])).round(1), "rot", np.linalg.norm(w).round(3))
    saida.update({n: round(float(d.qpos[J(n).qposadr[0]]), 3) for n in js})
print(saida)
