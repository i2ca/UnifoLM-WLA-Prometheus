#!/usr/bin/env python
"""PROCESSA UMA GRAVAÇÃO DO ÓCULOS (13/11/2026) — a demonstração humana (assistente_ar.py, "começa a gravar" ...
"terminei") vira: (1) AÇÃO DO ROBÔ, (2) NARRAÇÃO com tempo, (3) RÓTULOS do ER-1 por trecho.

    ~/miniconda3/envs/prometheus-vla/bin/python processa_gravacao_ar.py ~/assistente_ar/gravacoes/<sessão>
        [--sem-er1] [--sem-fala] [--passo-er1 1.0]

0) VÍDEO (video_30fps.mp4): 30 quadros/s FIXOS; o quadro i = a linha i do robo.npz (mesma grade de tempo).
1) ROBÔ (robo.npz): as mãos do Quest passam EXATAMENTE pelo caminho da teleoperação (televuer.TeleVuerWrapper.
   get_tele_data com a mão rastreada -> pose do punho na convenção Unitree; G1_29_ArmIK -> 14 juntas dos braços;
   HandRetargeting(UNITREE_DEX3) -> 7 juntas por mão: os 5 dedos humanos viram os 3 da Dex3). 30 Hz.
2) FALA (fala_ts.jsonl): o áudio do vídeo inteiro pelo Whisper da PGX com tempo por frase (ouvido_http.py ?ts=1);
   sem a PGX, usa a narração ao vivo (fala.jsonl).
3) RÓTULOS (rotulos.jsonl): um quadro a cada --passo-er1 s; o ER-1 descreve a ação ("A pessoa está ...") com a
   narração daquele momento como contexto, e escolhe qual dos 10 passos do café está acontecendo (0 = nenhum).
Tempos: tudo no relógio do notebook (t absoluto, s); o vídeo começa em video_inicio.txt.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # 13/11: matrizes 4x4 -> 1 thread (16 brigavam)
    os.environ.setdefault(_v, "1")
import argparse
import json
import struct
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
LEROBOT_EXT = AQUI.parent
sys.path.insert(0, str(LEROBOT_EXT))
sys.path.insert(0, str(AQUI / "er1" / "v3"))
sys.path.insert(0, str(Path.home() / "DEV/prometheus-vla/lerobot-ext/teleop/televuer/src"))   # televuer (tv_wrapper)

REG_MAO, REG_CAB = 9 + 800 * 4, 8 + 16 * 4


def le_maos(pasta):
    b = (pasta / "maos.bin").read_bytes()
    n = len(b) // REG_MAO
    t, bits, E, D = np.zeros(n), np.zeros(n, np.uint8), np.zeros((n, 400), np.float32), np.zeros((n, 400), np.float32)
    for i in range(n):
        r = b[i * REG_MAO:(i + 1) * REG_MAO]
        t[i], bits[i] = struct.unpack("<dB", r[:9])
        v = np.frombuffer(r[9:], np.float32)
        E[i], D[i] = v[:400], v[400:]
    return t, bits, E, D


def le_cabeca(pasta):
    b = (pasta / "cabeca.bin").read_bytes()
    n = len(b) // REG_CAB
    t, H = np.zeros(n), np.zeros((n, 16), np.float32)
    for i in range(n):
        r = b[i * REG_CAB:(i + 1) * REG_CAB]
        t[i] = struct.unpack("<d", r[:8])[0]
        H[i] = np.frombuffer(r[8:], np.float32)
    return t, H


class _Stub:
    """O pedaço do TeleVuer que o get_tele_data lê (mesmos nomes/formatos do televuer.py)."""
    left_hand_pinch = right_hand_pinch = left_hand_squeeze = right_hand_squeeze = False
    left_hand_pinchValue = right_hand_pinchValue = left_hand_squeezeValue = right_hand_squeezeValue = 0.0

    def poe(self, cab16, esq400, dir400):
        self.head_pose = np.asarray(cab16, float).reshape(4, 4, order="F")
        for lado, h in (("left", esq400), ("right", dir400)):
            h = np.asarray(h, float)
            setattr(self, f"{lado}_arm_pose", h[0:16].reshape(4, 4, order="F"))
            setattr(self, f"{lado}_hand_positions", h.reshape(25, 16)[:, 12:15].copy())
            R = h.reshape(25, 16)[:, [0, 1, 2, 4, 5, 6, 8, 9, 10]].reshape(25, 3, 3).transpose(0, 2, 1)   # col-maior
            setattr(self, f"{lado}_hand_orientations", R)


def video_30fps(pasta, t_video0, hz=30):
    """13/11: o vídeo do navegador (webm, quadros em tempos irregulares) -> video_30fps.mp4 com 30 quadros/s FIXOS,
    começando em t_video0; o quadro i vale o instante t_video0 + i/30 (= linha i do robo.npz)."""
    src, dst = pasta / "video.webm", pasta / "video_30fps.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-an", "-vf", f"fps={hz}", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", str(dst)], check=True)
    n = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_read_packets", "-of", "csv=p=0", str(dst)], capture_output=True, text=True).stdout.strip() or 0)
    print(f"🎞️ video_30fps.mp4: {n} quadros ({n / hz:.1f} s) a {hz} fps fixos", flush=True)
    return t_video0 + np.arange(n) / hz


def robo(pasta, t_m, bits, E, D, t_c, H, hz=30.0, grade=None, corpo=None, saida_npz="robo.npz"):
    """Mãos humanas -> o que a teleoperação mandaria ao robô (punhos, 14 juntas, 2x7 dedos Dex3).
    16/11: corpo = calibração (corpo_humano.calibra) -> o punho é levado ao ALCANCE do G1 antes da IK; mede também o
    ERRO DE ALCANCE (onde a IK pôs o punho x onde a demonstração pediu) por quadro."""
    from televuer.tv_wrapper import TeleVuerWrapper
    from teleop.robot_control.robot_arm_ik import G1_29_ArmIK
    from teleop.robot_control.hand_retargeting import HandRetargeting, HandType
    ik, rt, stub = G1_29_ArmIK(juntas_fixas={}), HandRetargeting(HandType.UNITREE_DEX3), _Stub()
    eu = type("W", (), {})()
    eu.tvuer, eu.use_hand_tracking, eu.return_hand_rot_data = stub, True, False
    if grade is None:                       # sem vídeo: grade própria; com vídeo: a MESMA dos quadros do video_30fps.mp4
        grade = np.arange(t_m[0], t_m[-1], 1.0 / hz)
    # 13/11: o Quest mede num referencial FIXO da sala; a pessoa anda e gira. Como na teleoperação (head_yaw_lock),
    # tudo é girado em torno do eixo vertical pela direção para onde a pessoa olha, suavizada (tau 2 s): o robô fica
    # sempre "de frente" para a pessoa, e virar só o pescoço não arrasta os braços.
    iy = [int(np.clip(np.searchsorted(t_c, tg), 0, len(t_c) - 1)) for tg in grade]
    frente = np.array([-np.asarray(H[j], float).reshape(4, 4, order="F")[:3, 2] for j in iy])   # -Z da cabeça
    yaw = np.unwrap(np.arctan2(frente[:, 0], -frente[:, 2]))       # 0 = olhando para -Z (frente do OpenXR)
    alfa, suave = 1.0 / (1.0 + 2.0 * hz), yaw.copy()
    for k in range(1, len(suave)):
        suave[k] = suave[k - 1] + alfa * (yaw[k] - suave[k - 1])

    def Ry(ang):
        c, s_ = np.cos(ang), np.sin(ang)
        return np.array([[c, 0, s_, 0], [0, 1, 0, 0], [-s_, 0, c, 0], [0, 0, 0, 1]])   # em torno de +Y (vertical)

    # tudo girado de uma vez (vetorizado): [n, 25, 4, 4] por mão, [n, 4, 4] da cabeça
    # 13/11: o óculos manda as mãos em RAJADAS (intervalos de 0,1-0,2 s): INTERPOLA entre as duas leituras vizinhas
    # quando o buraco é < 0,35 s (antes exigia leitura a < 0,1 s e jogava fora ~15% dos quadros); maior = sem mão.
    i1 = np.clip(np.searchsorted(t_m, grade), 1, len(t_m) - 1)
    i0 = i1 - 1
    w = np.clip((grade - t_m[i0]) / np.maximum(t_m[i1] - t_m[i0], 1e-6), 0, 1)
    perto = (t_m[i1] - t_m[i0] < 0.35) & (grade >= t_m[0]) & (grade <= t_m[-1]) & (bits[i0] == 3) & (bits[i1] == 3)
    Ei = E[i0] * (1 - w[:, None]) + E[i1] * w[:, None]
    Di = D[i0] * (1 - w[:, None]) + D[i1] * w[:, None]
    for X in (Ei, Di):                                     # rotação do punho (junta 0) volta a ser ortonormal
        R = X[:, [0, 1, 2, 4, 5, 6, 8, 9, 10]].reshape(-1, 3, 3)
        U, _, Vt = np.linalg.svd(R)
        X[:, [0, 1, 2, 4, 5, 6, 8, 9, 10]] = (U @ Vt).reshape(-1, 9)
    # 13/11: GIRAR O CORPO = CINTURA (como o torso_follows_head da teleoperação): a diferença entre a direção ATUAL e a
    # suavizada vira giro da cintura (±1 rad); os braços ficam no referencial do TRONCO já girado. Antes o atraso da
    # suavização jogava a mão esquerda para trás quando a pessoa girava.
    cint_xr = np.clip(yaw - suave, -1.0, 1.0)
    Rs = np.stack([Ry(a_) for a_ in suave + cint_xr])
    def em_matrizes(X):   # [n, 400] col-maior por junta -> [n, 25, 4, 4]
        return np.asarray(X, float).reshape(len(X), 25, 4, 4).transpose(0, 1, 3, 2)
    Eg = np.einsum("nij,nkjl->nkil", Rs, em_matrizes(Ei))
    Dg = np.einsum("nij,nkjl->nkil", Rs, em_matrizes(Di))
    Hg = np.einsum("nij,njl->nil", Rs, np.asarray(H[iy], float).reshape(len(iy), 4, 4).transpose(0, 2, 1))
    volta = lambda M: M.transpose(0, 2, 1).reshape(len(M), -1)   # noqa: E731  [k,4,4] -> col-maior achatado

    q, dq = np.zeros(14), np.zeros(14)
    import pinocchio as pin
    import corpo_humano as CH
    g1 = CH.geometria_g1(ik)
    g1["mesa_rel"] = CH.MESA_REL_G1
    mod, dat = ik.reduced_robot.model, ik.reduced_robot.model.createData()
    saida = {k: [] for k in ("t", "cintura_yaw", "valido", "punho_esq", "punho_dir", "cabeca", "q_bracos", "q_mao_esq", "q_mao_dir",
                             "erro_alcance_esq", "erro_alcance_dir")}
    for tg in grade:
        i = int(np.clip(np.searchsorted(t_m, tg), 0, len(t_m) - 1))
        j = int(np.clip(np.searchsorted(t_c, tg), 0, len(t_c) - 1))
        ok = bool(perto[len(saida["t"])])
        k_ = len(saida["t"])
        stub.poe(Hg[k_].T.ravel(), volta(Eg[k_]).ravel(), volta(Dg[k_]).ravel())
        if k_ % 300 == 0:
            print(f"   ... quadro {k_}/{len(grade)}", flush=True)
        td = TeleVuerWrapper.get_tele_data(eu)
        if corpo is not None:              # 16/11: punho no alcance do G1 (ombro humano -> ombro do robô, escala do braço)
            td.left_wrist_pose[:3, 3] = CH.normaliza(td.left_wrist_pose[:3, 3], "esq", corpo, g1)
            td.right_wrist_pose[:3, 3] = CH.normaliza(td.right_wrist_pose[:3, 3], "dir", corpo, g1)
        eE = eD = np.nan
        if ok:
            q_novo, _ = ik.solve_ik(td.left_wrist_pose, td.right_wrist_pose, q, dq)
            dq, q = (q_novo - q) * hz, q_novo
            pin.forwardKinematics(mod, dat, q)
            pin.updateFramePlacements(mod, dat)
            eE = float(np.linalg.norm(dat.oMf[ik.L_hand_id].translation - td.left_wrist_pose[:3, 3]))
            eD = float(np.linalg.norm(dat.oMf[ik.R_hand_id].translation - td.right_wrist_pose[:3, 3]))
            mE, mD = td.left_hand_pos.reshape(25, 3), td.right_hand_pos.reshape(25, 3)
            qE = rt.left_retargeting.retarget(mE[rt.left_indices[1, :]] - mE[rt.left_indices[0, :]])[rt.left_dex_retargeting_to_hardware]
            qD = rt.right_retargeting.retarget(mD[rt.right_indices[1, :]] - mD[rt.right_indices[0, :]])[rt.right_dex_retargeting_to_hardware]
        else:
            qE = saida["q_mao_esq"][-1] if saida["q_mao_esq"] else np.zeros(7)
            qD = saida["q_mao_dir"][-1] if saida["q_mao_dir"] else np.zeros(7)
        for k, v in (("t", tg), ("cintura_yaw", -float(cint_xr[len(saida["t"])])), ("valido", ok), ("punho_esq", td.left_wrist_pose), ("punho_dir", td.right_wrist_pose),
                     ("cabeca", td.head_pose), ("q_bracos", q.copy()), ("q_mao_esq", np.asarray(qE)),
                     ("q_mao_dir", np.asarray(qD)), ("erro_alcance_esq", eE), ("erro_alcance_dir", eD)):
            saida[k].append(v)
    np.savez_compressed(pasta / saida_npz, **{k: np.array(v) for k, v in saida.items()},
                        corpo=json.dumps(corpo or {}),
                        doc="30 Hz; cintura_yaw = waist_yaw_joint (rad, + = esquerda); punhos = alvo do IK (convenção Unitree, origem na cintura, como na teleoperação); "
                            "q_bracos = G1_29_ArmIK (ordem kLeftShoulderPitch..kRightWristYaw); q_mao_* = Dex3 (ordem do SDK)")
    v = np.array(saida["valido"])
    print(f"🤖 {saida_npz}: {len(grade)} quadros a {hz:.0f} Hz, {v.mean() * 100:.0f}% com as duas mãos rastreadas", flush=True)
    return {k: np.array(v) for k, v in saida.items()}


def calibra_sessao(t_m, bits, E, D, H, altura_m=None):
    """16/11: altura dos olhos (cabeça, Quest mede do chão) e da mesa (punhos mais baixos) -> corpo_humano.calibra."""
    import corpo_humano as CH
    alt_cab = np.array([np.asarray(h, float).reshape(4, 4, order="F")[1, 3] for h in H])
    alt_pun = np.concatenate([E[bits == 3][:, 13], D[bits == 3][:, 13]])     # translação y do punho (col-maior)
    return CH.calibra(alt_cab, alt_pun, altura_m)


def fala(pasta, pgx, t_video0):
    """Whisper com tempo por frase sobre o áudio do vídeo inteiro."""
    with tempfile.NamedTemporaryFile(suffix=".wav") as fh:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(pasta / "video.webm"), "-vn", "-ac", "1",
                        "-ar", "16000", fh.name], check=True)
        r = json.loads(urllib.request.urlopen(urllib.request.Request(f"http://{pgx}:8097/transcreve?ts=1",
                                                                     data=open(fh.name, "rb").read()), timeout=600).read())
    out = []
    for c in r.get("trechos") or []:
        a, b = c["timestamp"]
        out.append({"t0": t_video0 + float(a or 0), "t1": t_video0 + float(b if b is not None else (a or 0) + 2),
                    "texto": c["text"].strip()})
    with open(pasta / "fala_ts.jsonl", "w") as fh:
        for x in out:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"🗣️ fala_ts.jsonl: {len(out)} frases", flush=True)
    return out


def rotulos(pasta, pgx, t_video0, falas, passo_s):
    from comum_v3 import PASSOS
    lista = "; ".join(f"{n} = {pt}" for n, (pt, _) in PASSOS.items())
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(pasta / "video.webm")], capture_output=True, text=True).stdout.strip() or 0)
    (pasta / "quadros").mkdir(exist_ok=True)
    out = []
    for k, s in enumerate(np.arange(0.5, dur, passo_s)):
        jpg = pasta / "quadros" / f"{k:05d}.jpg"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{s:.2f}", "-i", str(pasta / "video.webm"),
                        "-frames:v", "1", "-vf", "scale=640:-1", str(jpg)], check=True)
        t = t_video0 + s
        perto = [f["texto"] for f in falas if f["t0"] - 3 <= t <= f["t1"] + 3]
        remoto = "/tmp/processa_ar_quadro.jpg"
        subprocess.run(["ssh", pgx, f"cat > {remoto}"], input=jpg.read_bytes(), check=True, capture_output=True)

        def er1(q, mx=60):
            return json.loads(urllib.request.urlopen(f"http://{pgx}:8098/pergunta?" + urllib.parse.urlencode(
                {"q": q, "livre": 1, "max": mx, "lora": 0, "img": remoto}), timeout=60).read()).get("cru", "").strip()
        ctx = f"A pessoa disse por perto deste momento: \"{' '.join(perto)}\". " if perto else ""
        desc = er1("Esta imagem é a visão em primeira pessoa de alguém fazendo café com as próprias mãos. " + ctx +
                   "Em UMA frase curta em português começando com \"A pessoa está\", diga o que ela está fazendo agora.")
        num = er1(f"Visão em primeira pessoa de alguém fazendo café. {ctx}Qual destes passos está acontecendo: {lista}? "
                  "Responda só com o número (0 se nenhum).", 6)
        passo = next((int(x) for x in num.replace(",", " ").split() if x.isdigit() and 0 <= int(x) <= 10), 0)
        out.append({"t": t, "s_video": round(float(s), 2), "quadro": jpg.name, "narracao": " ".join(perto),
                    "descricao": desc, "passo": passo})
        print(f"   {s:6.1f}s passo {passo:2d} | {desc}", flush=True)
    with open(pasta / "rotulos.jsonl", "w") as fh:
        for x in out:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"🏷️ rotulos.jsonl: {len(out)} quadros rotulados", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pasta")
    ap.add_argument("--pgx", default="192.168.123.165")
    ap.add_argument("--passo-er1", type=float, default=1.0)
    ap.add_argument("--sem-er1", action="store_true")
    ap.add_argument("--sem-fala", action="store_true")
    ap.add_argument("--sem-robo", action="store_true")
    ap.add_argument("--normaliza-corpo", action="store_true", help="16/11: punho no alcance do G1 (corpo_humano.py)")
    ap.add_argument("--altura-m", type=float, default=None, help="altura da pessoa (sem isto: estimada pela cabeça)")
    a = ap.parse_args()
    pasta = Path(a.pasta).expanduser()
    meta = json.loads((pasta / "meta.json").read_text())
    t_video0 = float((pasta / "video_inicio.txt").read_text()) if (pasta / "video_inicio.txt").exists() else meta["t0"]
    print(f"📂 {pasta.name}: {meta.get('t_fim', 0) - meta['t0']:.0f} s, {meta.get('n_maos')} quadros de mãos", flush=True)
    if not a.sem_robo:
        t_m, bits, E, D = le_maos(pasta)
        t_c, H = le_cabeca(pasta)
        grade = video_30fps(pasta, t_video0) if (pasta / "video.webm").exists() else None
        if len(t_m) and len(t_c):
            corpo = calibra_sessao(t_m, bits, E, D, H, a.altura_m) if a.normaliza_corpo else None
            if corpo:
                print("🧍 corpo: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in corpo.items()), flush=True)
            robo(pasta, t_m, bits, E, D, t_c, H, grade=grade, corpo=corpo)
        else:
            print("⚠️ sem mãos ou sem cabeça gravadas (as mãos precisam estar LIVRES, sem controles)", flush=True)
    falas = []
    if not a.sem_fala and (pasta / "video.webm").exists():
        try:
            falas = fala(pasta, a.pgx, t_video0)
        except Exception as e:  # noqa: BLE001
            print(f"⚠️ Whisper com tempo indisponível ({e}); usando a narração ao vivo", flush=True)
    if not falas and (pasta / "fala.jsonl").exists():
        falas = [dict(json.loads(l), t0=json.loads(l)["t"] - 3, t1=json.loads(l)["t"]) for l in open(pasta / "fala.jsonl")]
    if not a.sem_er1 and (pasta / "video.webm").exists():
        rotulos(pasta, a.pgx, t_video0, falas, a.passo_er1)
    print("✅ pronto", flush=True)


if __name__ == "__main__":
    main()
