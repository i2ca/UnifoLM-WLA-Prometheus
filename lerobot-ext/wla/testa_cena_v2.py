#!/usr/bin/env python
"""26/11: varre o giro máximo do tronco x a altura de levantar, com a caneca sorteada em volta da mão direita:
acerto (caneca em pé a < 4 cm do coador) e fração do tempo com a caneca no quadro da cabeça. Sem vídeo, em paralelo."""
import io, contextlib, itertools, json, os
from multiprocessing import Pool
import numpy as np

EPS = 8


def um(params):
    yaw, alto, semente = params
    import demo_caneca_v2 as D
    D.YAW_MAX, D.ALTO = yaw, alto

    class A:
        vel = 1.2; espera = 1.5; kp_demo = 150.0; fps = 15.0; cabeca_pitch_graus = 10.0; contatos = 0; visivel_min = 0.8
        kp_braco = 40.0; kp_punho = 20.0; vel_mao = 5.0; comp_gravidade = 1.0; punho_dir_girado = 0
    rng = np.random.default_rng(semente)
    with contextlib.redirect_stdout(io.StringIO()):
        log, dist, incl = D.roda_episodio(A, 0, rng, None)
    sobe = max(z for n, e, z in log if n in ("levanta", "segura"))
    ok = sobe > 5 and dist < 0.04 and incl < 15
    return {"yaw": yaw, "alto": alto, "semente": semente, "ok": ok, "vis": round(A.ultima_visibilidade, 2),
            "dist": round(dist * 100, 1), "incl": round(incl)}


def main():
    grade = [(y, h, s) for y, h in itertools.product([0.5, 0.8, 1.1, 1.5], [0.10, 0.13, 0.16]) for s in range(100, 100 + EPS)]
    res = []
    with Pool(10) as pool:
        for r in pool.imap_unordered(um, grade):
            res.append(r)
    json.dump(res, open(os.path.expanduser("~/testa_cena.json"), "w"))
    print("yaw  alto  acertos  vis_média  acertos_com_vis>=80%")
    for y, h in itertools.product([0.5, 0.8, 1.1, 1.5], [0.10, 0.13, 0.16]):
        rs = [r for r in res if r["yaw"] == y and r["alto"] == h]
        print(f"{y:.1f}  {h:.2f}  {sum(r['ok'] for r in rs)}/{len(rs)}      {np.mean([r['vis'] for r in rs]):.2f}"
              f"       {sum(r['ok'] and r['vis'] >= 0.8 for r in rs)}/{len(rs)}", flush=True)


if __name__ == "__main__":
    main()
