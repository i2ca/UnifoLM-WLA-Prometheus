#!/usr/bin/env python
"""O ER-1 sabe dizer se a luz da chaleira está ACESA? (05/11) — confere nas fotos do captura_luz.py.

Para cada foto de <pasta>/acesa e <pasta>/apagada (no máximo --n de cada, espalhadas no tempo), pergunta ao ER-1
(er1_pergunta.py, &img=) com o RECORTE da chaleira (<pasta>/recorte.json) e, com --inteira, também na imagem inteira.
Mostra o acerto por classe e grava <pasta>/validacao_<hora>.csv. --lora 0 = o ER-1 de fábrica; --lora 1 = com o
adaptador carregado no servidor.

    python valida_luz_er1.py [--pasta ~/luz_chaleira] [--n 40] [--inteira] [--lora 0]
"""
import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

PERGUNTA = "Is the small red power light of the electric kettle turned on?"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pasta", default=str(Path.home() / "luz_chaleira"))
    ap.add_argument("--er1", default="http://127.0.0.1:8098")
    ap.add_argument("--n", type=int, default=40, help="fotos por classe (espalhadas)")
    ap.add_argument("--inteira", action="store_true", help="pergunta também na imagem inteira, sem recorte")
    ap.add_argument("--lora", default="0")
    ap.add_argument("--pergunta", default=PERGUNTA)
    a = ap.parse_args()
    pasta = Path(a.pasta).expanduser()
    rec = json.loads((pasta / "recorte.json").read_text()) if (pasta / "recorte.json").exists() else None
    modos = ([("recorte", rec)] if rec else []) + ([("inteira", None)] if a.inteira or not rec else [])
    linhas, placar = [], {}
    for classe, certo in (("acesa", True), ("apagada", False)):
        fotos = sorted((pasta / classe).glob("*.jpg"))
        if len(fotos) > a.n:
            fotos = [fotos[round(i * (len(fotos) - 1) / (a.n - 1))] for i in range(a.n)]
        for f in fotos:
            for nome, r in modos:
                q = {"q": a.pergunta, "img": str(f), "lora": a.lora}
                if r:
                    q["recorte"] = ",".join(str(v) for v in r)
                try:
                    with urllib.request.urlopen(f"{a.er1}/pergunta?" + urllib.parse.urlencode(q), timeout=60) as resp:
                        j = json.loads(resp.read())
                except Exception as e:  # noqa: BLE001
                    j = {"erro": str(e)}
                sim = j.get("sim")
                ok = (sim is certo) if sim is not None else False
                p = placar.setdefault((nome, classe), [0, 0])
                p[0] += ok
                p[1] += 1
                linhas.append({"foto": f.name, "classe": classe, "modo": nome, "resposta": j.get("resposta", j.get("erro")),
                               "acertou": ok, "ms": j.get("ms")})
                print(f"{classe:8s} {nome:8s} {f.name} -> {j.get('resposta', j.get('erro'))} {'✓' if ok else '✗'}",
                      flush=True)
    print("\n== acerto")
    for nome, _ in modos:
        a1, n1 = placar.get((nome, "acesa"), [0, 0])
        a2, n2 = placar.get((nome, "apagada"), [0, 0])
        tot = (a1 + a2) / max(1, n1 + n2)
        print(f"   {nome:8s}: acesa {a1}/{n1} · apagada {a2}/{n2} · total {100 * tot:.0f}%")
    saida = pasta / f"validacao_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(saida, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]) if linhas else ["foto"])
        w.writeheader()
        w.writerows(linhas)
    print(f"   detalhes em {saida}")


if __name__ == "__main__":
    main()
