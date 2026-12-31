"""12/11/2026 — ROTA RECOLHIDA dos braços + conferência pela profundidade da cabeça (só numpy/cv2).

O painel levava cada junta em linha reta até a pose. Com a mão embaixo/ao lado da mesa, o antebraço subia girando
para a frente e pegava a quina. Aqui:
  1) planeja(): a rota passa por pontos RECOLHIDOS (ombro para trás, cotovelo dobrado, mão junto do corpo) em vez de
     ir direto; há mais de uma candidata ("trás", "peito", "direta");
  2) mapa_alturas(): a profundidade crua da D435i da cabeça (head_d435_depth, mm, alinhada à cor) vira um mapa de
     alturas na frente do robô (referência: pelvis; x frente, y esquerda, z cima);
  3) confere(): cada candidata é simulada pela cinemática (cadeia do URDF g1_body29_hand14) contra o mapa; vale a
     primeira livre. Se nenhuma passa, devolve quantos cm o robô precisa se afastar.
O que a câmera NÃO vê (lados, atrás, abaixo do campo de visão) é tratado como livre — exceto a faixa entre o robô e a
primeira coisa vista, que herda a altura dela (mesa encostada no robô).
"""
import numpy as np

CINTURA = (12, 13, 14)                       # yaw, roll, pitch
BRACO = {"left": list(range(15, 22)), "right": list(range(22, 29))}
# (xyz, rpy, eixo) de cada junta, do pelvis para a ponta — g1_body29_hand14.urdf
_CINT = [((0, 0, 0), (0, 0, 0), (0, 0, 1)), ((-0.0039635, 0, 0.044), (0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 0, 0), (0, 1, 0))]
_ARM = {
    "left": [((0.0039563, 0.10022, 0.24778), (0.27931, 5.4949e-05, -0.00019159), (0, 1, 0)),
             ((0, 0.038, -0.013831), (-0.27925, 0, 0), (1, 0, 0)), ((0, 0.00624, -0.1032), (0, 0, 0), (0, 0, 1)),
             ((0.015783, 0, -0.080518), (0, 0, 0), (0, 1, 0)), ((0.1, 0.00188791, -0.01), (0, 0, 0), (1, 0, 0)),
             ((0.038, 0, 0), (0, 0, 0), (0, 1, 0)), ((0.046, 0, 0), (0, 0, 0), (0, 0, 1))],
    "right": [((0.0039563, -0.10021, 0.24778), (-0.27931, 5.4949e-05, 0.00019159), (0, 1, 0)),
              ((0, -0.038, -0.013831), (0.27925, 0, 0), (1, 0, 0)), ((0, -0.00624, -0.1032), (0, 0, 0), (0, 0, 1)),
              ((0.015783, 0, -0.080518), (0, 0, 0), (0, 1, 0)), ((0.1, -0.00188791, -0.01), (0, 0, 0), (1, 0, 0)),
              ((0.038, 0, 0), (0, 0, 0), (0, 1, 0)), ((0.046, 0, 0), (0, 0, 0), (0, 0, 1))],
}
_D435 = ((0.0576235, 0.01753, 0.42987), (0.0, 0.8307767239493009, 0.0))     # no tronco (depois da cintura)
PONTA = 0.16            # m do punho (wrist_yaw) até a ponta da Dex3 de punho fechado
RAIO = 0.05             # m, grossura do antebraço/mão
MARGEM = 0.03           # m de folga além do raio
CEL = 0.03              # m, célula do mapa
X0, X1, Y1 = 0.0, 1.2, 0.8
TRAS_PITCH = 0.80       # rad, ombro para TRÁS na rota recolhida (a mão passa ~21 cm atrás do quadril)
TRAS_FUNDO = 1.00       # idem, mais fundo (~30 cm atrás): só quando a de 0,80 não passa (mesa a menos de 21 cm)
TRAS = {"tras": TRAS_PITCH, "tras_fundo": TRAS_FUNDO, "tras_fundo2": 1.20}   # a última: mão ~38 cm atrás do quadril
COTOVELO_ALTO = -0.50   # rad: cotovelo dobrado no lugar antes de recuar / depois de avançar (pontas altas)
CEGO_X0 = 0.18          # m: a câmera não vê a mesa a menos de ~22 cm; a faixa cega herda a altura da mesa só a partir
                        # daqui (com a engorda, 15 cm do centro do quadril = ~3 cm da barriga). Mais perto que isso,
                        # supõe-se que a mesa NÃO está: ela estaria encostada no robô.
CHAO = -0.60            # abaixo disso (m do pelvis) é chão: não atrapalha


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def _eixo(e, a):
    c, s = np.cos(a), np.sin(a)
    if e[0]:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if e[1]:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _anda(R, t, junta, a):
    xyz, rpy, e = junta
    t = t + R @ np.array(xyz, float)
    return R @ _rpy(*rpy) @ _eixo(e, a), t


def tronco(q):
    R, t = np.eye(3), np.zeros(3)
    for j, i in zip(_CINT, CINTURA):
        R, t = _anda(R, t, j, q.get(i, 0.0))
    return R, t


def pontos(q, inteiro=False):
    """q: {índice da junta: rad}. Devolve {lado: (N,3)} — pontos ao longo do antebraço e da mão, no pelvis.
    inteiro=True: também do ombro ao cotovelo e a mão ABERTA (para tirar o próprio braço da nuvem da câmera)."""
    Rt, tt = tronco(q)
    r = {}
    for lado in ("left", "right"):
        R, t, org = Rt, tt, []
        for j, i in zip(_ARM[lado], BRACO[lado]):
            R, t = _anda(R, t, j, q.get(i, 0.0))
            org.append(t)
        cot, punho, ponta = org[3], org[6], org[6] + R @ np.array([PONTA, 0, 0])
        u = np.linspace(0, 1, 5)[:, None]
        r[lado] = np.concatenate([cot + u * (punho - cot), punho + u[1:] * (ponta - punho)])
        if inteiro:
            r[lado] = np.concatenate([r[lado], org[0] + u * (cot - org[0]), (punho + R @ np.array([0.22, 0, 0]))[None]])
    return r


def polegares(q):
    """29/12: pontos ao longo dos dois polegares da Dex3 ABERTA, em qualquer giro da base dele (N,3), no pelvis.
    A ponta fica a ~13 cm do eixo da mão: escapava do filtro do próprio braço e virava um obstáculo de 24 cm colado no
    robô ("afaste uns 21 cm") sempre que a mão ficava aberta na frente da câmera."""
    Rt, tt = tronco(q)
    r = []
    for lado, s in (("left", -1.0), ("right", 1.0)):
        R, t = Rt, tt
        for j, i in zip(_ARM[lado], BRACO[lado]):
            R, t = _anda(R, t, j, q.get(i, 0.0))
        for g in np.radians([-60, -30, 0, 30, 60]):
            r += [t + R @ np.array([0.065, s * c * np.cos(g), c * np.sin(g)]) for c in (0.06, 0.09, 0.12)]
    return np.array(r)


def camera(q):
    """Pose da D435i (quadro ÓTICO: z para a frente, x direita, y baixo) no pelvis."""
    Rt, tt = tronco(q)
    # link da câmera: x frente, y esquerda, z cima  ->  p_link = (z_o, -x_o, -y_o)
    R = Rt @ _rpy(*_D435[1]) @ np.array([[0., 0, 1], [-1, 0, 0], [0, -1, 0]])
    return R, tt + Rt @ np.array(_D435[0])


def mapa_alturas(d_mm, K, q):
    """d_mm: uint16 (H,W) em mm, alinhada à cor; K: {fx, fy, cx, cy} dessa imagem; q: juntas AGORA (tira os próprios
    braços da nuvem). Devolve {"H": (nx, ny) altura em m (nan = não visto), "visto_%"}."""
    P = 4
    d = d_mm[::P, ::P].astype(np.float32) / 1000.0
    v, u = np.mgrid[0:d_mm.shape[0]:P, 0:d_mm.shape[1]:P]
    ok = (d > 0.15) & (d < 2.5)
    z = d[ok]
    pc = np.stack([(u[ok] - K["cx"]) / K["fx"] * z, (v[ok] - K["cy"]) / K["fy"] * z, z], 1)
    R, t = camera(q)
    p = pc @ R.T + t
    p = p[p[:, 0] > 0.12]                                # dentro do volume do próprio robô (tronco, coxas): não é obstáculo
    for a in pontos(q, inteiro=True).values():           # os próprios braços (e o que está na mão) saem
        if len(p):
            dist = np.linalg.norm(p[:, None, :] - a[None], axis=2).min(1)
            p = p[dist > 0.13]
    if len(p):                                           # e os polegares abertos (raio curto: não some com o que está perto)
        p = p[np.linalg.norm(p[:, None, :] - polegares(q)[None], axis=2).min(1) > 0.05]
    nx, ny = int((X1 - X0) / CEL), int(2 * Y1 / CEL)
    H = np.full((nx, ny), np.nan, np.float32)
    ix, iy = ((p[:, 0] - X0) / CEL).astype(int), ((p[:, 1] + Y1) / CEL).astype(int)
    m = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (p[:, 2] < 0.7)
    ix, iy, pz = ix[m], iy[m], p[m, 2]
    if len(pz):
        cel = ix * ny + iy
        o = np.lexsort((pz, cel))
        cel, pz = cel[o], pz[o]
        ini = np.flatnonzero(np.r_[True, cel[1:] != cel[:-1]])
        n = np.diff(np.r_[ini, len(cel)])
        alto = pz[ini + np.clip((0.9 * (n - 1)).astype(int), 0, None)]      # percentil 90: ignora pixel voador
        bom = n >= 3
        H.flat[cel[ini][bom]] = alto[bom]
    visto = float(np.isfinite(H).mean() * 100)
    # entre o robô e a primeira coisa vista em cada coluna: herda a altura dela (mesa colada, fora do campo de visão)
    # 12/11: ...mas SÓ até onde a câmera não enxergaria uma superfície dessa altura (raio da borda de baixo da imagem).
    # Antes herdava até o robô mesmo com a mesa a 50 cm ("sem espaço" com o robô bem afastado).
    r = R @ np.array([0.0, (d_mm.shape[0] - 1 - K["cy"]) / K["fy"], 1.0])
    for j in range(ny):
        k = np.flatnonzero(np.isfinite(H[:, j]))
        if len(k) and H[k[0], j] > CHAO:
            h = float(H[k[0], j])
            x_vis = t[0] + (t[2] - h) * r[0] / max(1e-3, -r[2]) if r[2] < 0 else X1
            # só herda se a coisa vista COMEÇA na borda do campo de visão (aí pode continuar para cá, fora da imagem);
            # se há um vão visto e vazio antes dela, ela não chega até o robô
            if k[0] <= int(np.ceil((x_vis - X0) / CEL)) + 2:
                H[int(CEGO_X0 / CEL):k[0], j] = h
    # engorda 1 célula para os lados (máximo dos vizinhos)
    Hp = np.pad(np.nan_to_num(H, nan=-9.0), 1, constant_values=-9.0)
    viz = np.max([Hp[1 + a:1 + a + nx, 1 + b:1 + b + ny] for a in (-1, 0, 1) for b in (-1, 0, 1)], axis=0)
    return {"H": viz, "visto_%": round(visto, 1)}


def _folga(H, a, desloca=0.0):
    """z do ponto − raio − altura do mapa embaixo dele, para os pontos a (N,3). desloca: o mapa andou +x (robô recuou)."""
    nx, ny = H.shape
    # robô recuou d: o que estava em x no mapa aparece em x + d; o ponto x do braço olha o mapa em x + d... ao contrário:
    # o mapa foi medido ANTES de recuar, então o ponto do braço (no robô recuado) cai em x − d do mapa
    ix, iy = np.floor((a[:, 0] - desloca - X0) / CEL).astype(int), ((a[:, 1] + Y1) / CEL).astype(int)
    dentro = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    h = np.full(len(a), -9.0)
    h[dentro] = H[ix[dentro], iy[dentro]]
    h[h < CHAO] = -9.0
    return a[:, 2] - RAIO - h


def _todos(q):
    return np.concatenate(list(pontos(q).values()))


def _dentro_do_corpo(a):
    """Algum ponto do antebraço/mão dentro do tronco ou da coxa?"""
    return bool(np.any((np.abs(a[:, 1]) < 0.11) & (a[:, 0] < 0.13) & (a[:, 0] > -0.15) & (a[:, 2] > -0.35) & (a[:, 2] < 0.45)))


def _amostras(rota, passo=0.04):
    for a, b in zip(rota[:-1], rota[1:]):
        n = max(2, int(max(abs(b[i] - a[i]) for i in b) / passo) + 1)
        for u in np.linspace(0, 1, n):
            yield {i: a[i] + u * (b[i] - a[i]) for i in b}


def _lado(v, lado):
    """[pitch, roll, yaw, cotovelo, 3 punhos] escrito para o braço ESQUERDO -> dict de juntas do lado."""
    s = 1.0 if lado == "left" else -1.0
    return dict(zip(BRACO[lado], [v[0], s * v[1], s * v[2], v[3], s * v[4], v[5], s * v[6]]))


def _baixa(q, lado):
    """O antebraço aponta para baixo (mão abaixo do cotovelo)? É o caso do descanso."""
    a = pontos(q)[lado]
    return a[-1][2] < a[0][2] - 0.08


def candidatas(q0, alvo):
    """Rotas (listas de dicts de juntas, incluindo início e fim) em ordem de preferência."""
    def meio(lado, quem, cot=None):
        e = q0 if quem == "ini" else alvo
        c = e[BRACO[lado][3]] if cot is None else cot
        return _lado([pit[0], 0.22, 0.0, c, 0.0, 0.0, 0.0], lado)

    pit = [TRAS_PITCH]

    def rota(nome):
        pit[0] = TRAS.get(nome, TRAS_PITCH)
        ws = [dict(q0)]
        if nome == "direta":
            return ws + [dict(alvo)]
        etapas = []
        if nome in TRAS:
            # ponta BAIXA (descanso): 1º o ombro vai para TRÁS com o cotovelo como está; 2º dobra o cotovelo lá atrás.
            # ponta ALTA (mão sobre a mesa): 1º dobra o cotovelo NO LUGAR (a mão sobe), só depois o ombro recua —
            # senão a mão desce uns 25 cm sobre a mesa no meio do caminho (12/11, pegava objeto em cima da mesa).
            def alta(e, l):
                v = {i: e[i] for i in BRACO[l]}
                v[BRACO[l][3]] = min(e[BRACO[l][3]], COTOVELO_ALTO)
                return v
            etapas.append({l: (meio(l, "ini") if _baixa(q0, l) else alta(q0, l)) for l in BRACO})
            etapas.append({l: meio(l, "ini", -0.90) for l in BRACO})
            etapas.append({l: (meio(l, "fim") if _baixa(alvo, l) else alta(alvo, l)) for l in BRACO})
        else:   # peito: cotovelo dobrado com o braço na vertical, mão na frente do peito
            etapas.append({l: _lado([0.0, 0.25, 0.0, -0.90, 0.0, 0.0, 0.0], l) for l in BRACO})
        # 12/11: UM BRAÇO DE CADA VEZ (direito, depois esquerdo). Os dois juntos para trás jogavam ~8 kg de braço uns
        # 40 cm para trás de uma vez e o robô perdia o equilíbrio na pose fria; assim o outro braço faz o contrapeso.
        for l in ("right", "left"):
            for et in etapas + [{l: {i: alvo[i] for i in BRACO[l]}}]:
                w = dict(ws[-1])
                w.update(et[l])
                for i in CINTURA:                              # a cintura vai junto com o primeiro trecho
                    w[i] = alvo.get(i, w.get(i, 0.0))
                if max(abs(w[i] - ws[-1][i]) for i in w) > 0.02:
                    ws.append(w)
        ws[-1] = dict(alvo) if len(ws) > 1 else ws[-1]         # o último trecho já termina no alvo
        return ws if len(ws) > 1 else ws + [dict(alvo)]
    return [(n, rota(n)) for n in ("tras", "tras_fundo", "tras_fundo2", "peito", "direta")]


def confere(P, H, desloca=0.0):
    """Pior invasão (m, > 0 = bate) no mapa. P: pontos do braço em cada amostra da rota (lista de (N,3), já pela
    cinemática — calculada UMA vez por rota). Perto do início vale não PIORAR o que já está (mão apoiada)."""
    f0 = _folga(H, P[0], desloca)
    pior = 0.0
    for k, a in enumerate(P):
        # se já começa encostado (mão apoiada), basta não afundar mais — tolera no máximo 3 cm de invasão inicial
        lim = np.clip(f0 - 0.01, -0.03, MARGEM)
        if k == len(P) - 1:
            lim = np.minimum(lim, 0.0)                         # a pose final pode ficar rente (mão na altura da mesa)
        pior = max(pior, float((lim - _folga(H, a, desloca)).max()))
    return pior


def planeja(q0, alvo, mapa=None):
    """Devolve {"ok", "nome", "rota", "motivo", "recuo_cm"}. mapa = saída de mapa_alturas() ou None (sem conferência)."""
    todas = [(n, r, [_todos(q) for q in _amostras(r)]) for n, r in candidatas(q0, alvo)]
    cs = [c for c in todas if not any(_dentro_do_corpo(a) for a in c[2][1:-1])] or todas[-1:]
    perto = max(abs(alvo[i] - q0[i]) for i in alvo) < 0.25       # já está (quase) na pose: nada de dar a volta
    if perto or not any(_baixa(q, l) for q in (q0, alvo) for l in BRACO):   # ou as duas pontas no alto: a direta já é boa
        cs = [c for c in cs if c[0] == "direta"] + [c for c in cs if c[0] != "direta"]
    if mapa is None:
        return {"ok": True, "nome": cs[0][0], "rota": cs[0][1], "motivo": f"rota {cs[0][0]} SEM conferir (sem profundidade)", "recuo_cm": 0}
    H = mapa["H"]
    for n, r, P in cs:
        if confere(P, H) <= 0:
            return {"ok": True, "nome": n, "rota": r, "motivo": f"rota {n} livre (profundidade conferida)", "recuo_cm": 0}
    for k in range(1, 14):                                     # quanto o robô precisa recuar para alguma passar?
        if any(confere(P, H, desloca=k * 0.03) <= 0 for _, _, P in cs):
            return {"ok": False, "nome": None, "rota": None, "recuo_cm": 3 * k,
                    "motivo": f"obstáculo no caminho do braço: afaste o robô uns {3 * k} cm e tente de novo"}
    return {"ok": False, "nome": None, "rota": None, "recuo_cm": None,
            "motivo": "obstáculo no caminho do braço: não achei rota livre nem recuando 40 cm"}


def confere_giro(q0, yaws, mapa=None):
    """12/11: girar SÓ o yaw da cintura (foto panorâmica), braços parados. Devolve (rota, motivo ou None).
    Confere o antebraço/mão contra o mapa de alturas ao longo do giro (só o que a câmera da cabeça vê agora)."""
    rota, q = [dict(q0)], dict(q0)
    for y in yaws:
        q = dict(q)
        q[CINTURA[0]] = float(y)
        rota.append(q)
    if mapa is not None:
        P = [_todos(a) for a in _amostras(rota)]
        pior = confere(P, mapa["H"])
        if pior > 0:
            return None, f"o braço bate em algo ao girar a cintura ({100 * pior:.0f} cm): ponha os braços na pose de descanso ou afaste o robô"
    return rota, None


def le_profundidade(b64):
    import base64
    import cv2
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_UNCHANGED)


if __name__ == "__main__":   # diagnóstico no robô, SEM mover nada: python rota_bracos.py [inicial|gravacao|descanso]
    import json
    import os
    import sys
    import urllib.request
    import zmq
    tipo = sys.argv[1] if len(sys.argv) > 1 else "inicial"
    s_ = zmq.Context().socket(zmq.SUB); s_.setsockopt_string(zmq.SUBSCRIBE, ""); s_.setsockopt(zmq.RCVTIMEO, 3000)
    s_.connect("tcp://127.0.0.1:5555")
    K = d = None
    for _ in range(60):
        m = json.loads(s_.recv_multipart()[0])
        K = ((m.get("servidor") or {}).get("intrinsecos") or {}).get("CabecaRealSenseComoZed") or K
        if "head_d435_depth" in (m.get("images") or {}):
            d = le_profundidade(m["images"]["head_d435_depth"])
        if K and d is not None:
            break
    print("profundidade:", None if d is None else (d.shape, d.dtype, int(np.median(d[d > 0]))), "| K:", K)
    est = json.loads(urllib.request.urlopen("http://127.0.0.1:8095/estado.json", timeout=3).read())
    q0 = {i: float(est["corpo"]["juntas"][i]["q"]) for i in list(CINTURA) + list(range(15, 29))}
    mp = mapa_alturas(d, K, q0)
    H = mp["H"]
    print("visto %:", mp["visto_%"], "| altura (m do pelvis) por faixa de x, na frente (|y| < 0,35):")
    for x in np.arange(0.09, 1.0, 0.09):
        f = H[int(x / CEL):int((x + 0.09) / CEL), int((Y1 - 0.35) / CEL):int((Y1 + 0.35) / CEL)]
        f = f[f > -8]
        print(f"   x {x:.2f}-{x + 0.09:.2f}: " + ("não visto" if not len(f) else f"mediana {np.median(f):+.2f}  máx {f.max():+.2f}"))
    p = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_partida_dex1.json")))
    alvo = dict(zip(range(15, 29), list(p["left_" + tipo]) + list(p["right_" + tipo])))
    alvo.update(dict(zip(CINTURA, p.get("cintura_" + tipo, [0.0] * 3))))
    import time
    t0 = time.time()
    r = planeja(q0, alvo, mp)
    print(f"planejou em {time.time() - t0:.2f} s")
    print("plano para", tipo, ":", {k: v for k, v in r.items() if k != "rota"}, "| pontos:", len(r["rota"] or []))
