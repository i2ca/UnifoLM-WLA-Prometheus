"""Gera o dataset do café sozinho: sorteia, executa, dá nota, grava e separa. Pode parar e religar: continua de onde estava.
    bash gera.sh PASTA COZINHA COTA [opções]        (abre 2 mundos de 3 robôs = 6 simulações, todas na mesma cozinha)
Cada tentativa vira PASTA/{aprovados,reprovados}/<tarefa>/<id>/ com
    video.mp4   cabeça, profundidade e panorâmica empilhadas (640x360 cada), 30 quadros/s
    dados.npz   estado (43 juntas medidas), acao (29 alvos), fase por quadro, pose de cada objeto por quadro
    nota.json   nota de 0 a 100, motivo do erro, medidas, sorteio usado, cozinha, treino ou validação
"""
import argparse
import importlib
import json
import os
import subprocess
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for v in ("OMP", "OPENBLAS", "MKL"):
    os.environ[f"{v}_NUM_THREADS"] = "1"
import numpy  # noqa: F401  ANTES do Isaac: ele muda o OpenBLAS para 16 linhas, que giram à toa e derrubam os quadros/s
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser()
ap.add_argument("--pasta", required=True); ap.add_argument("--cozinha", type=int, default=1); ap.add_argument("--n", type=int, default=3)
ap.add_argument("--mundo", type=int, default=0); ap.add_argument("--mundos", type=int, default=1); ap.add_argument("--cota", type=int, default=300, help="episódios aprovados por tarefa nesta cozinha (todos os mundos somados)")
ap.add_argument("--conta_tudo", action="store_true", help="demonstração: a cota conta tentativas, boas ou ruins")
ap.add_argument("--so", default="", help="só estas correntes: caneca,chaleira,pote"); ap.add_argument("--varia", action="store_true", help="mesa, luz e cor mudam a cada episódio (varia.py)"); ap.add_argument("--dev", action="store_true", help="recarrega tarefas.py quando ele muda e não para na cota")
ap.add_argument("--wla", default="", help="ws://...: TESTE do WLA. O roteiro prepara a cena até a tarefa e o modelo faz a tarefa; --cota = tentativas por tarefa (todos os mundos)")
ap.add_argument("--colados", default="", help="objetos presos na bancada, ex.: coador")
ap.add_argument("--tempo", type=float, default=1.0, help="teste: multiplica o tempo máximo de cada tentativa")
ap.add_argument("--fora", action="store_true", help="câmera de fora no lugar da panorâmica no vídeo (demonstração, não serve de dataset)")
ap.add_argument("--encadeia", action="store_true", help="teste: se o modelo pegar a chaleira, ele mesmo segue e derrama no coador")
ap.add_argument("--tarefas", default="", help="teste: só as tarefas cujo nome contém um destes textos (vírgula)"); ap.add_argument("--semente0", type=int, default=500000, help="teste: posições que nunca saíram no dataset")
AppLauncher.add_app_launcher_args(ap); ap.set_defaults(device="cpu"); a = ap.parse_args()
VIVO, PASTA = Path("/dev/shm/lw_cafe"), Path(a.pasta).expanduser(); VIVO.mkdir(exist_ok=True)
IDS = [a.mundo * a.n + e + 1 for e in range(a.n)]


def publica(nome, dados):
    t = VIVO / f".{nome}.{os.getpid()}"; t.write_bytes(dados); os.replace(t, VIVO / nome)


def estado(**k):
    publica(f"estado_{a.mundo}.json", json.dumps({"nome": f"cozinha {a.cozinha}", "pedidas": IDS, "fora": a.fora, "t": time.time(), **k}).encode())


estado(fase="abrindo o Isaac Sim", cozinhas={})
app = AppLauncher(a).app

import numpy as np
import torch
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationCfg, SimulationContext
import tarefas as T
from cena import CAM_H, CAM_W, CamerasDoRobo, LUGARES, TAMPO, colore_prof, config, jpeg, poe_cozinha, publica_cabeca

# ordem das juntas do dataset real (cafe3_*): 29 mandadas + 14 só medidas
_l = lambda s, x: [f"{s}_{n}_joint" for n in x]
ACAO = _l("left", T._B) + _l("right", T._B) + ["waist_yaw_joint"] + _l("left_hand", ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")) + _l("right_hand", T._M)
_p = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
MEDIDO = ACAO + _l("left", _p) + _l("right", _p) + ["waist_roll_joint", "waist_pitch_joint"]
OBJS = list(T.FIXOS); COLADOS = [x for x in a.colados.split(",") if x]
if a.wla:
    import politica_wla as W
    W.Politica.JUNTAS, W.Politica.INI = T.JUNTAS, {l: T.INI[l] for l in "DE"}; WLA = W.Cliente(a.wla); print("WLA", {k: WLA.meta.get(k) for k in ("default_unnorm_key", "action_chunk_size")}, flush=True)
    if "fazer o café" in a.tarefas: T.CORRENTES["cafe"] = [("fazer o café", lambda E: iter(()), "D")]; T.PRESO["cafe"] = "copo"      # tudo numa cena só (servidor_gemini.py)
    FILA = [(c, k) for _ in range(-(-a.cota // a.mundos)) for c, ts in T.CORRENTES.items() for k, x in enumerate(ts) if not a.tarefas or any(y[1:] == x[0] if y[:1] == "=" else y in x[0] for y in a.tarefas.split(","))]


def quat(R):
    q = np.zeros(4); T.mujoco.mju_mat2Quat(q, R.ravel()); return q


def matriz(q):
    M = np.zeros(9); T.mujoco.mju_quat2Mat(M, np.asarray(q, float)); return M.reshape(3, 3)


class Robo:
    """Um robô: sorteia, segue a corrente de tarefas e grava cada uma."""
    def __init__(self, e):
        self.e, self.n_ep = e, 0; self.fila = ThreadPoolExecutor(1); self.rec = None; self.corrente = None; self.espera = 0; self.info = "preparando"; self.pend = []; self.usadas = {c: 0 for c in T.CORRENTES}

    def nova(self):
        """Escolhe a corrente que mais falta e sorteia as posições. None = cota cumprida."""
        if a.wla:
            self.testa = getattr(self, "testa", None) or (FILA.pop(0) if FILA else None)
            if not self.testa:
                self.corrente = None; self.info = "terminou"; return None
            return self.sorteia(self.testa[0])
        cs = {c: max(max(0, COTA_MIN - feitos(t[0]) - andando(t[0])) for t in ts) for c, ts in T.CORRENTES.items() if not a.so or c in a.so.split(",")}
        cs = {c: v for c, v in cs.items() if v > 0 or a.dev}
        if a.conta_tudo:      # demonstração: cada robô faz cada corrente até a cota dele
            cs = {c: 1 for c in cs if self.usadas[c] < a.cota // (a.n * a.mundos)}
        if not cs:
            self.corrente = None; self.info = "terminou"; return None
        c = min(cs, key=lambda x: (self.usadas[x], x)) if a.dev or a.conta_tudo else max(cs, key=lambda x: (cs[x] * len(T.CORRENTES[x]), x))
        self.usadas[c] += 1; return self.sorteia(c)

    def sorteia(self, c):
        self.semente = a.semente0 * bool(a.wla) + (a.cozinha * 100 + IDS[self.e]) * 1000000 + proxima(self.e)
        self.rng = np.random.default_rng(self.semente); self.L, self.ex, self.robo = T.sorteia(self.rng, c); self.corrente, self.k = c, 0
        self.E = T.Executor(lambda o: POSE(self.e, o), self.rng)
        for k, v in self.ex.items():
            setattr(self.E, k, np.array(v) if isinstance(v, list) else v)
        self.E.medido = lambda: MED(self.e); self.E.ident = IDS[self.e]; self.E.escorrega = 0.0; self.espera = 20; self.info = "assentando"; self.base = (self.robo, c); return self.L

    def comeca(self):
        nome, f, lado = T.CORRENTES[self.corrente][self.k]; self.nome = nome; self.E.comeca(f, lado); self.antes = {o: POSE(self.e, o) for o in OBJS}; self.traco = []; self.rel0 = None
        self.id = f"c{a.cozinha:02d}_s{IDS[self.e]}_{self.semente % 1000000:06d}"; self.info = nome
        self.D = {k: [] for k in ("estado", "acao", "fase", "objetos", "tato_N")}
        self.grava = a.dev or a.conta_tudo or feitos(nome) < COTA_MIN
        if a.wla:      # só a tarefa testada é do modelo (e só ela é gravada)
            self.grava = self.k == self.testa[1] or a.encadeia and self.corrente == "chaleira" and self.k == 1; self.info = ("WLA: " if self.grava else "roteiro: ") + nome
            if self.grava:
                self.P = W.Politica(WLA, self.E, nome, lambda: OBS(self.e), tempo=a.tempo, tato=TATO and (lambda: __import__("tato").kpa(TATO(self.e), self.rng))); self.E.passo = self.passo_wla; self.no_ar = 0
        if self.grava:
            t = PASTA / "andamento" / f"{self.id}_{T.CORRENTES[self.corrente][self.k][0].replace(' ', '_')}"; t.mkdir(parents=True, exist_ok=True); self.tmp = t
            self.rec = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{CAM_W}x{3 * CAM_H}", "-r", "30", "-i", "-", "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21", "-g", "30",
                                         "-pix_fmt", "yuv420p", str(t / "video.mp4")], stdin=subprocess.PIPE)

    def passo_wla(self):
        """Na cadeia, pegar a chaleira termina quando ela fica 1 s no ar, em pé: aí vem a frase de derramar."""
        if a.encadeia and self.nome == "pegar a chaleira":
            p, R = POSE(self.e, "chaleira"); self.no_ar = self.no_ar + 1 if p[2] - self.antes["chaleira"][0][2] > .075 and T.tombo(R) < 25 else 0
            if self.no_ar >= 30: return False
        return self.P.passo()

    def quadro(self, fut, est, alvo):
        """Guarda a observação (antes do passo) e a ação mandada nela."""
        self.D["estado"].append(est); self.D["acao"].append(alvo); self.D["fase"].append(self.E.fase); self.D["tato_N"].append(TATO(self.e)) if TATO else None; P = [POSE(self.e, o) for o in OBJS]; self.D["objetos"].append(np.array([np.r_[p, quat(R)] for p, R in P], np.float32))
        o = T.PRESO[self.corrente]; pw, Rw = self.E.punho_real(); po, Ro = self.E.pose(o)
        if self.E.fase in ("levantar", "tirar do coador") or self.nome.startswith("pegar") and self.rel0 is not None:      # escorregão: quanto o objeto anda dentro da mão depois de fechar
            x = Rw.T @ (po - pw); self.rel0 = x if self.rel0 is None else self.rel0; self.E.escorrega = float(np.linalg.norm(x - self.rel0))
        if self.corrente == "chaleira":
            p, R = POSE(self.e, "chaleira"); b = p + R @ T.BICO; c = POSE(self.e, "coador")[0]; self.traco.append((np.hypot(*(b - c)[:2]), b[2] - TAMPO - T.BORDA, T.tombo(R)))
        if self.rec:
            rec = self.rec; e = self.e

            def poe():
                q, Z = fut.result(); rec.stdin.write(np.concatenate([q["head_stereo_left"][e], colore_prof(Z[e]), q["fora" if a.fora else "head_panoramica"][e]]).tobytes())
            self.pend = [x for x in self.pend if not x.done() or x.result()] + [self.fila.submit(poe)]

    def fim(self):
        if a.wla and not self.grava:      # preparo: sem nota gravada
            ok = T.avalia(self.nome, self.E, self.antes, self.traco)[0] >= T.NOTA_MIN; self.k += 1; return ok
        H = np.array(self.D["objetos"]); quando = {}      # em que fase cada objeto começou a sair do lugar
        for i, o in enumerate(OBJS):
            d = np.linalg.norm(H[:, i, :3] - H[0, i, :3], axis=1); m = np.argmax(d > .004)
            if d[m] > .004:
                quando[o] = f"{self.D['fase'][m]} {m / 30:.1f}s"
        nota, motivo, med = T.nota_cafe(H, OBJS) if self.corrente == "cafe" else T.avalia(self.nome, self.E, self.antes, self.traco); ok = bool(nota >= (100 if self.corrente == "cafe" else T.NOTA_MIN))
        if a.wla:
            self.E.lado = T.CORRENTES[self.corrente][self.k][2]; med["mao_objeto_mm"] = round(float(np.linalg.norm(self.E.punho_real()[0] - self.E.pose(T.PRESO[self.corrente])[0]) * 1000), 1); med["ms_por_consulta"] = round(float(np.median(self.P.ms)))
            if ok and self.nome.split()[0] in ("colocar", "abrir", "fechar") and med["mao_objeto_mm"] < (255 if "chaleira" in self.nome else 200):      # demonstrações: 225 a 414 mm depois de soltar (chaleira 281+)
                nota, ok, motivo = 0., False, "não soltou o objeto"
            if not (a.encadeia and ok and self.nome == "pegar a chaleira"): self.testa = None
        r = dict(id=self.id, tarefa=self.nome, nota=nota, aprovado=ok, motivo=motivo, medidas=med, mexeu_quando=quando, cozinha=a.cozinha, simulacao=IDS[self.e], semente=self.semente, divisao="validacao" if zlib.crc32(self.id.encode()) % 10 == 0 else "treino",
                 quadros=len(self.D["fase"]), erro_ik_mm=round(float(self.E.erro), 1), robo=self.robo, lugares=self.L, extra=self.ex)
        print("NOTA", json.dumps({k: r[k] for k in ("tarefa", "nota", "motivo", "medidas", "mexeu_quando", "id", "quadros", "erro_ik_mm")}, ensure_ascii=False), flush=True)
        if self.rec:
            rec, tmp, D = self.rec, self.tmp, self.D; self.rec = None; fut_dest = PASTA / ("aprovados" if ok else "reprovados") / self.nome.replace(" ", "_") / self.id

            def fecha():
                rec.stdin.close(); cod = rec.wait()
                np.savez_compressed(tmp / "dados.npz", estado=np.array(D["estado"], np.float32), acao=np.array(D["acao"], np.float32), fase=np.array(D["fase"]), objetos=np.array(D["objetos"]), tato_N=np.array(D["tato_N"], np.float32), nomes_estado=MEDIDO, nomes_acao=ACAO, nomes_objetos=OBJS)
                (tmp / "nota.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
                if cod == 0:
                    fut_dest.parent.mkdir(parents=True, exist_ok=True); os.replace(tmp, fut_dest)
                else:
                    print("ERRO video", tmp, cod, flush=True)
            self.pend.append(self.fila.submit(fecha))
            CONTA[(self.nome, ok)] = CONTA.get((self.nome, ok), 0) + 1
        self.k += 1; self.ultima = f"{nota:.0f}" + (f" ({motivo})" if motivo else ""); return ok


CONTA, SEQ, TATO = {}, {}, None
COTA_MIN = -(-a.cota // a.mundos)      # parte deste mundo
for p in PASTA.glob("*provados/*/*/nota.json"):      # religou: conta o que este mundo já fez nesta cozinha
    r = json.loads(p.read_text())
    if r["cozinha"] == a.cozinha and r["simulacao"] in IDS:
        CONTA[(r["tarefa"], r["aprovado"])] = CONTA.get((r["tarefa"], r["aprovado"]), 0) + 1; i = IDS.index(r["simulacao"]); SEQ[i] = max(SEQ.get(i, 0), r["semente"] % 1000000)
if a.wla:      # religou: não repete as tentativas já feitas
    for (t, _), n in CONTA.items():
        for _ in range(n):
            FILA.remove(next(x for x in FILA if T.CORRENTES[x[0]][x[1]][0] == t)) if any(T.CORRENTES[x[0]][x[1]][0] == t for x in FILA) else None
feitos = lambda t: CONTA.get((t, True), 0) + (CONTA.get((t, False), 0) if a.conta_tudo else 0)
ROBOS = []
andando = lambda t: sum(r.corrente is not None and t in [x[0] for x in T.CORRENTES[r.corrente][r.k:]] for r in ROBOS)


def proxima(e):
    SEQ[e] = SEQ.get(e, 0) + 1; return SEQ[e]


def main():
    sim = SimulationContext(SimulationCfg(dt=1 / 120, device=a.device, render_interval=4)); cfg = config(a.n, compensa_peso=True, colados=COLADOS)
    if a.fora:      # mesma câmera de fora da ponte_isaac.py
        import isaaclab.utils.math as UM; from isaaclab.assets import AssetBaseCfg; from isaaclab.sim import PinholeCameraCfg
        olho = torch.tensor([[-.55, 1.15 * LUGARES[a.cozinha][2], 1.60]]); g = UM.quat_from_matrix(UM.create_rotation_matrix_from_view(olho, torch.tensor([[.36, -.05, .98]]), "Z"))[0]
        cfg.fora = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/fora", spawn=PinholeCameraCfg(focal_length=19, clipping_range=(.05, 50)), init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(olho[0].tolist()), rot=tuple(g.tolist())))
    cena = InteractiveScene(cfg); orig = cena.env_origins.cpu().numpy()
    for e in range(a.n):
        estado(fase=f"montando a cozinha {a.cozinha} ({e + 1} de {a.n})", cozinhas={}); poe_cozinha(sim.stage, e, a.cozinha, orig[e])
    estado(fase="preparando a física e as câmeras", cozinhas={}); VARIA = __import__("varia").Varia(sim.stage, a.n, int(time.time())) if a.varia else None; sim.reset(); cams = CamerasDoRobo(a.n, ("fora",) if a.fora else ())
    if T.JEITO2:
        import tato; global TATO; sen = cena["tato"]; sf = lambda l: [np.sign(x) for x in [T.MAO_ALCA[1], T.MAO_ALCA[2], T.MAO_ALCA[5], T.MAO_ALCA[6], T.MAO_ALCA[3], T.MAO_ALCA[4]]] if l == "right" else [-np.sign(x) for x in [T.MAO_ALCA[1], T.MAO_ALCA[2], T.MAO_ALCA[5], T.MAO_ALCA[6], T.MAO_ALCA[3], T.MAO_ALCA[4]]]
        TT = tato.Tato(sen.body_names, T.XML, {l: sf(l) for l in ("left", "right")}); ib = [cena["robot"].body_names.index(x) for x in sen.body_names]; print("TATO", TT.nomes, flush=True)
        TATO = lambda e: TT.le(sen.data.net_forces_w[e].cpu().numpy(), cena["robot"].data.body_quat_w[e, ib].cpu().numpy())
    r = cena["robot"]; q0 = r.data.default_joint_pos.clone(); N = r.joint_names; ia = [N.index(x) for x in ACAO]; im = [N.index(x) for x in MEDIDO]; il = {l: [N.index(x) for x in js] for l, js in T.JUNTAS.items()}; iw = N.index("waist_yaw_joint")
    r.write_joint_state_to_sim(q0, torch.zeros_like(q0)); r.set_joint_position_target(q0); cena.write_data_to_sim()
    ded = [i for i, x in enumerate(N) if "_hand_" in x]      # dedos com a força da Dex3 real, não os 300 Nm do USD
    r.write_joint_effort_limit_to_sim(torch.tensor([[2.4 if "thumb" in N[i] else 1.2 for i in ded]] * a.n), joint_ids=ded); r.write_joint_stiffness_to_sim(20.0, joint_ids=ded); r.write_joint_damping_to_sim(1.0, joint_ids=ded)
    r.write_joint_damping_to_sim(1000.0, joint_ids=[iw])      # cintura do USD: 10000/10000 = 1 s de atraso; assim ~0,1 s
    r.write_joint_damping_to_sim(10.0, joint_ids=[N.index(x) for l in "DE" for x in T.JUNTAS[l][:7]])      # 3 do USD deixa o braço balançando (amortecimento 19%)
    base = np.array([[0., 0., 0.]] * a.n); P = {}
    raiz0 = r.data.default_root_state[:, :7].clone()

    def le_poses():
        for o in OBJS:
            P[o] = (cena[o].data.root_pos_w.cpu().numpy() - orig, cena[o].data.root_quat_w.cpu().numpy())

    def POSE(e, o):
        g = T.Rz(-base[e][2]); p, q = P[o][0][e], P[o][1][e]; return g @ (p - (base[e][0], base[e][1], 0)), g @ matriz(q)

    def recomeca(rs):
        for x in rs:
            if VARIA: print("VARIA", x.semente, json.dumps(VARIA.troca(x.e, x.semente)), flush=True)
            e = x.e; base[e] = x.robo; g = T.Rz(x.robo[2]); i = torch.tensor([e]); q = q0[[e]].clone(); q[0, il["D"]] = torch.tensor(x.E.q["D"], dtype=torch.float32); q[0, il["E"]] = torch.tensor(x.E.q["E"], dtype=torch.float32)
            z = raiz0[[e]].clone(); z[0, :3] = torch.tensor(np.array([x.robo[0], x.robo[1], T.PELVIS]) + orig[e]); z[0, 3:7] = torch.tensor(quat(g)); r.write_root_pose_to_sim(z, env_ids=i); r.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=i)
            for o, (ox, oy, oz, og) in x.L.items():
                p = g @ np.array([ox, oy, TAMPO + oz + (0 if o in COLADOS else .002)]) + (x.robo[0], x.robo[1], 0) + orig[e]
                cena[o].write_root_pose_to_sim(torch.tensor([np.r_[p, quat(g @ T.Rz(np.radians(og)) @ T.GIRO.get(o, np.eye(3)))]], dtype=torch.float32), env_ids=i)
                if o not in COLADOS: cena[o].write_root_velocity_to_sim(torch.zeros(1, 6), env_ids=i)

    def poe_colados(x):
        g = T.Rz(x.robo[2])
        for o in COLADOS:
            ox, oy, oz, og = x.L[o]; p = g @ np.array([ox, oy, TAMPO + oz]) + (x.robo[0], x.robo[1], 0) + orig[x.e]
            cena[o].write_root_pose_to_sim(torch.tensor([np.r_[p, quat(g @ T.Rz(np.radians(og)))]], dtype=torch.float32), env_ids=torch.tensor([x.e]))

    def MED(e):
        q = r.data.joint_pos[e].cpu().numpy().astype(float); return {l: q[il[l][:7]] for l in "DE"}, q[iw]

    def OBS(e):      # o que o robô vê e mede agora: juntas pelo nome, cor e profundidade colorida da cabeça
        q, Z = fut_atual[0].result(); m = r.data.joint_pos[e].cpu().numpy().astype(float); return dict(zip(N, m)), q["head_stereo_left"][e], colore_prof(Z[e])

    fut_atual = [None]; globals().update(POSE=POSE, MED=MED, OBS=OBS)
    sim.step(render=False)      # sem um passo antes, o coador preso ficaria no lugar de fábrica, dentro da caneca
    ROBOS.extend(Robo(e) for e in range(a.n)); sorteados = [x for x in ROBOS if x.nova()]; recomeca(sorteados)
    for _ in range(4):
        sim.step(render=False)
    sim.render(); cena.update(1 / 30); le_poses(); cams_fila, pagina, pend = ThreadPoolExecutor(1), ThreadPoolExecutor(4), []; n, t0, mt = 0, time.time(), os.path.getmtime(T.__file__)
    fut = fut_atual[0] = cams_fila.submit(cams.le, cams.pega()); ritmo = [t0]
    if a.dev:      # confere os dedos do USD contra o modelo da cinemática
        bn = r.body_names; X, Qd = r.data.body_pos_w[0].cpu().numpy(), r.data.body_quat_w[0].cpu().numpy()
        for l in ("left", "right"):
            i = bn.index(f"{l}_wrist_yaw_link"); Rw = matriz(Qd[i]); print("DEDOS", l, {f"{d}": (Rw.T @ (X[bn.index(f"{l}_hand_{d}_link")] - X[i])).round(3).tolist() for d in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")}, flush=True)
    while app.is_running():
        alvo = q0.clone(); med = r.data.joint_pos.cpu().numpy(); novos = []
        for x in ROBOS:
            if x.corrente is None:
                continue
            if x.espera:
                x.espera -= 1
                poe_colados(x)      # objeto preso ignora a primeira mudança de lugar, antes de a física andar
                if not x.espera:
                    x.comeca()
            elif not x.E.passo():
                ok = x.fim()
                if ok and x.k < len(T.CORRENTES[x.corrente]) and not (a.wla and x.testa is None):
                    x.comeca(); x.E.passo()
                else:
                    if a.dev and os.path.getmtime(T.__file__) > mt:
                        try:
                            importlib.reload(T); mt = os.path.getmtime(T.__file__); print("RECARREGUEI tarefas.py", flush=True)
                        except Exception as ex:
                            print("ERRO ao recarregar", ex, flush=True)
                    if x.nova():
                        novos.append(x)
            for l in "DE":
                alvo[x.e, il[l]] = torch.tensor(x.E.q[l], dtype=torch.float32)
            alvo[x.e, iw] = float(x.E.c)
            if x.corrente and not x.espera and x not in novos:
                x.quadro(fut, med[x.e, im].copy(), alvo[x.e, ia].numpy().copy())
        recomeca(novos)
        if all(x.corrente is None for x in ROBOS):
            break
        r.set_joint_position_target(alvo); r.write_data_to_sim()
        for _ in range(4):
            sim.step(render=False)
        sim.render(); cena.update(1 / 30); le_poses(); n += 1; fut = fut_atual[0] = cams_fila.submit(cams.le, cams.pega())
        for x in ROBOS:      # codificador atrasado: espera em vez de encher a RAM
            if len(x.pend) > 30:
                x.pend[-15].result()
        try:
            olhada = (VIVO / "olhando_todas").read_text().split()
        except OSError:
            olhada = []
        for c in (*cams.NOMES, "head_depth"):
            if (n % 60 == 1 or c in olhada and n % 6 == 0) and len(pend) < 30:
                def mostra(c=c, fut=fut):
                    q, Z = fut.result()
                    for e, i in enumerate(IDS):
                        publica(f"{c}_{i}.jpg", jpeg(q[c][e] if c in ("head_panoramica", "fora") else publica_cabeca(colore_prof(Z[e]) if c == "head_depth" else q[c][e])))
                pend.append(pagina.submit(mostra))
        pend = [x for x in pend if not x.done() or x.result()]; ritmo = ritmo[-90:] + [time.time()]
        if n % 15 == 0:
            tot = {t[0]: (feitos(t[0]), CONTA.get((t[0], False), 0)) for ts in T.CORRENTES.values() for t in ts}
            estado(fase="ao vivo", quadro=n, fps=round((len(ritmo) - 1) / (ritmo[-1] - ritmo[0]), 1), contas=tot, cota=COTA_MIN,
                   cozinhas={i: {"fora_do_lugar_mm": {}, "acao": f"{x.info}, última nota {getattr(x, 'ultima', '-')}"} for i, x in zip(IDS, ROBOS)})
        if n % 600 == 0:
            print("RITMO", n, round((len(ritmo) - 1) / (ritmo[-1] - ritmo[0]), 1), "quadros/s", {k[0] + ("" if k[1] else " (ruim)"): v for k, v in CONTA.items()}, flush=True)
    for x in ROBOS:
        x.fila.shutdown()
        for y in x.pend:
            y.result()
    estado(fase=f"cozinha {a.cozinha} pronta", cozinhas={}); print("PRONTO", a.cozinha, a.mundo, flush=True)


try:
    main()
except BaseException as ex:
    import traceback
    traceback.print_exc(); estado(fase=f"parou com erro: {type(ex).__name__}: {str(ex)[:200]}", cozinhas={}); os._exit(1)
os._exit(0)
