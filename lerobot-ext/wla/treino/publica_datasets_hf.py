#!/usr/bin/env python
"""Publica os datasets do Prometheus (G1 + Dex3) no Hugging Face, cada um com README (dataset card) (09/11/2026).

17/12: na organização LCAD-UFES, PÚBLICOS (--privado para fechar), cards em português, + cafe2/cafe3.
Para cada tarefa sobem DOIS repositórios de dataset:
  <usuario>/prometheus-g1-dex3-<tarefa>       o BRUTO, como a teleoperação VR gravou (LeRobot v3, juntas + Dex3)
  <usuario>/prometheus-g1-dex3-<tarefa>-wla   o CONVERTIDO para o UnifoLM-WLA (converte_dataset_dex3_wla.py:
                                              pose da mão, fig6d, pressão por almofada, profundidade da cabeça)

    hf auth login                                      # uma vez, token com escrita
    python publica_datasets_hf.py --so-cards           # só gera os READMEs em --cards (para revisar)
    python publica_datasets_hf.py                      # gera e sobe tudo (pula repositório já completo)
    python publica_datasets_hf.py --so-tabela          # imprime a tabela de links (DATASETS.md do git)
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

BRUTO = Path("/data/mrwlker/datasets_prometheus")
CONV = Path("/home/mrwlker/unifolm_data")
GIT = "https://github.com/i2ca/UnifoLM-WLA-Prometheus"

# pasta bruta, slug, versão convertida (pasta em CONV), título, descrição da cena, notas
TAREFAS = [
    # pasta bruta, slug, versão convertida (pasta em CONV), título, descrição da cena, notas
    ("maca_x_preto_2026-09-30", "apple-on-black-x", "Prometheus_G1_Dex3_Cafe/G1_Dex3_Maca_X_Preto",
     "Maçã no X preto",
     "O robô pega uma maçã na mesa e a coloca sobre um X preto marcado na mesa.",
     "Primeiro dataset do projeto (30/09/2026). Dedos da Dex3 gravados como zero no estado."),
    ("copo_branco_2026-10-01", "pick-white-mug-v1", "Prometheus_G1_Dex3_Cafe/G1_Dex3_Copo_Branco",
     "Pegar a caneca branca (v1)",
     "O robô pega a caneca branca na mesa com a mão direita, em pé.",
     "Gravado em 01/10/2026; 3 dos 50 episódios originais foram removidos."),
    ("copo_no_coador_2026-10-01", "mug-under-strainer-v1", "Prometheus_G1_Dex3_Cafe/G1_Dex3_Copo_No_Coador",
     "Caneca embaixo do coador (v1)",
     "O robô leva a caneca branca e a coloca embaixo do coador de café.",
     "Gravado em 01/10/2026, mesa antiga. Frase com \"strainer\"."),
    ("pegar_caneca_mesa_nova", "pick-white-mug-v2", "Prometheus_G1_Dex3_V7/G1_Dex3_Pegar_Caneca_Mesa_Nova",
     "Pegar a caneca branca (v2, mesa nova)",
     "Mesma tarefa da v1, na mesa nova do café, com mais variação de posição da caneca.",
     "Dedos da Dex3 medidos corretamente (as gravações anteriores tinham zeros no estado)."),
    ("pegar_maca_mesa_nova", "pick-apple", "Prometheus_G1_Dex3_V7/G1_Dex3_Pegar_Maca_Mesa_Nova",
     "Pegar a maçã (mesa nova)",
     "O robô pega uma maçã na mesa nova do café.",
     "Dedos medidos corretamente."),
    ("cafe_caneca_no_coador", "mug-under-strainer-v2", "Prometheus_G1_Dex3_V7/G1_Dex3_Cafe_Caneca_No_Coador",
     "Caneca embaixo do coador (v2, mesa nova)",
     "Mesma tarefa da v1, na mesa nova do café.",
     "Dedos medidos corretamente. Frase com \"strainer\"."),
    ("cafe_pegar_copo_pressao_13pos", "pick-white-mug-tactile", "Prometheus_G1_Dex3_V9/G1_Dex3_Pegar_Copo_Tato",
     "Pegar a caneca branca com tato (13 posições)",
     "O robô pega a caneca branca em 13 posições sorteadas na área de trabalho, 2 a 5 pegas por posição. "
     "Grava o tato completo da Dex3 (9 almofadas x 12 sensores por mão).",
     "Locomoção desligada durante a gravação (o joystick do operador não move o robô)."),
    ("cafe_ligar_chaleira_v3_sem_tomada_25ep", "kettle-switch-tactile",
     "Prometheus_G1_Dex3_V9/G1_Dex3_Ligar_Chaleira",
     "Ligar a chaleira elétrica (apertar o botão), com tato",
     "O robô aperta o botão da chaleira elétrica com uma pinça polegar-dedo da mão direita. A chaleira está "
     "DESLIGADA da tomada (segurança): o movimento é real, mas a luz não acende.",
     "Episódios 8 e 18 dos 27 originais removidos (pinça ruim)."),
    ("cafe2_01_pegar_caneca", "cafe2-pick-white-mug", "Prometheus_G1_Dex3_Cafe2/G1_Dex3_Cafe2_01_Pegar_Caneca",
     "Café 2 — pegar a caneca branca",
     "O robô pega a caneca branca na mesa listrada do café com a mão direita, em pé, e levanta.",
     "Gravado em nov/2026 com tato completo (108 por mão) e dedos medidos; base do v13/v14/v15."),
    ("cafe2_02_caneca_no_coador", "cafe2-mug-under-dripper", "Prometheus_G1_Dex3_Cafe2/G1_Dex3_Cafe2_02_Caneca_Coador",
     "Café 2 — caneca embaixo do coador",
     "O robô começa com a caneca na mão e a coloca embaixo do coador de café (suporte do pour-over).",
     "Frase com \"dripper\" (não \"strainer\", que é a dos datasets antigos). Um episódio descartado (49)."),
    ("cafe2_03_caneca_no_x", "cafe2-mug-on-x", "Prometheus_G1_Dex3_Cafe2/G1_Dex3_Cafe2_03_Caneca_X",
     "Café 2 — caneca no X",
     "O robô começa com a caneca na mão e a coloca sobre um X marcado na mesa.",
     "Mesa listrada do café (nov/2026)."),
    ("cafe3_01_pegar_caneca", "cafe3-pick-white-mug", "Prometheus_G1_Dex3_Cafe3/G1_Dex3_Cafe3_01_Pegar_Caneca",
     "Café 3 — pegar a caneca branca (mesa com pano branco)",
     "Mesma tarefa do Café 2, na mesa atual coberta com pano branco; caneca em posições variadas.",
     "Gravado em 01-02/12/2026; entrou no treino do v15 (peso 2x)."),
    ("cafe3_02_caneca_no_coador", "cafe3-mug-under-dripper", "Prometheus_G1_Dex3_Cafe3/G1_Dex3_Cafe3_02_Caneca_Coador",
     "Café 3 — caneca embaixo do coador (mesa com pano branco)",
     "Mesma tarefa do Café 2, na mesa com pano branco.",
     "O coador ficou no mesmo lugar em todos os episódios (±1 cm): o modelo tende a decorar a posição."),
]

TERCEIROS = [  # usados no co-treino do v8 (converte_terceiros_wla.py)
    ("alexandrosnt/g1_ee_dex3_green_cube_blue_box", 124, 54117),
    ("bae-air-lab/G1_Dex3_PickVeggis_605ep", 605, 261724),
    ("Breno-de-Angelo/unitree-g1-dex3-1-pick-kettle-v3", 30, 10900),
    ("Breno-de-Angelo/unitree-g1-dex3-1-pick-kettle-white-table", 83, 20322),
    ("lewislf/G1_Dex3_pick_white_cup_right8_1squeeze", 238, 52952),
    ("memory-vla/unitree_g1_dex3_press_knob", 42, 8219),
    ("rahul-ai-01/unitree_g1_upper_body_pick_and_place_data", 830, 494750),
]

ROBO = """- **Robô:** humanoide Unitree G1 (29 graus de liberdade) com duas mãos Unitree **Dex3-1** de três dedos (7 juntas
  cada, 9 almofadas de tato x 12 sensores por mão), em pé (o controlador de corpo inteiro mantém o equilíbrio).
- **Teleoperação:** óculos de realidade virtual + controles (baseado no `xr_teleoperate` da Unitree): IK do braço a
  partir da pose dos controles, mão inteira no botão de pegar, pinça polegar-dedo no gatilho.
- **Câmeras (30 fps, 640x480):** par estéreo da cabeça (ZED, esquerda/direita) e uma D435 em cada punho."""

ORG = "LCAD-UFES"
CONTATO = "Miguel Luis Vitoria Pereira (LCAD/UFES)"


def info(pasta):
    i = json.loads((pasta / "meta/info.json").read_text())
    tarefas = []
    tp = pasta / "meta/tasks.parquet"
    if tp.exists():
        import pandas as pd
        df = pd.read_parquet(tp)
        tarefas = list(df["task"]) if "task" in df.columns else list(df.index)
    tam = int(subprocess.run(["du", "-sbL", str(pasta)], capture_output=True, text=True).stdout.split()[0])
    return i, tarefas, tam


def yaml_card(titulo, tags):
    t = "\n".join(f"- {x}" for x in tags)
    return f"""---
license: cc-by-4.0
task_categories:
- robotics
language:
- en
- pt
tags:
{t}
pretty_name: "Prometheus G1 Dex3 - {titulo}"
size_categories:
- 1K<n<100K
configs:
- config_name: default
  data_files: data/*/*.parquet
---
"""


def tabela_feats(i):
    linhas = ["| coluna | forma | tipo |", "|---|---|---|"]
    for k, v in i["features"].items():
        linhas.append(f"| `{k}` | {v.get('shape')} | {v.get('dtype')} |")
    return "\n".join(linhas)


def _resumo(i, tarefas, tam, nota):
    dur = i["total_frames"] / i["fps"] / 60
    return f"""| | |
|---|---|
| Frase da tarefa (vai para o modelo) | {"; ".join(f"`{x}`" for x in tarefas)} |
| Episódios | {i['total_episodes']} |
| Quadros | {i['total_frames']} ({dur:.1f} min a {i['fps']} fps) |
| Tamanho | {tam / 1e6:.0f} MB |
| Formato | LeRobot {i.get('codebase_version')} |
| Observações | {nota} |"""


def card_bruto(usuario, t):
    pasta, slug, conv, titulo, desc, nota = t
    i, tarefas, tam = info(BRUTO / pasta)
    press = i["features"].get("observation.left_hand_pressure", {}).get("shape", [0])[0]
    nota_press = ("tato completo: 9 almofadas x 12 sensores = 108 valores brutos por mão (30000 = sem sensor)"
                  if press == 108 else
                  "só os 33 primeiros valores de tato por mão (um erro da gravação cortou o vetor; não serve como tato)")
    tags = ["LeRobot", "unitree-g1", "humanoid", "dex3", "dexterous-manipulation", "teleoperation"] + \
           (["tactile"] if press == 108 else [])
    return yaml_card(titulo, tags) + f"""
# Prometheus G1 Dex3 — {titulo} (bruto)

**{desc}**

Gravação **bruta** da teleoperação VR do humanoide **Prometheus** (Unitree G1 + Dex3) do LCAD/UFES, exatamente como
saiu do gravador (formato LeRobot). Para treinar o UnifoLM-WLA use a versão convertida:
[`{usuario}/prometheus-g1-dex3-{slug}-wla`](https://huggingface.co/datasets/{usuario}/prometheus-g1-dex3-{slug}-wla).

> 🇺🇸 Raw VR-teleoperation recording of the Prometheus humanoid (Unitree G1 + Dex3 hands), LeRobot format.

{_resumo(i, tarefas, tam, nota)}

## Como baixar e abrir
```bash
huggingface-cli download {usuario}/prometheus-g1-dex3-{slug} --repo-type dataset --local-dir prometheus-g1-dex3-{slug}
```
```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("{usuario}/prometheus-g1-dex3-{slug}")
print(ds.num_episodes, ds[0].keys())
```
Para ver os episódios: `viz_episodios.py` (Rerun) ou `tracelr` do repositório (wiki "Ver os episódios").

## Montagem
{ROBO}

## O que tem em cada quadro
- `action` (33): juntas **comandadas** — 7 por braço, yaw da cintura, 7 por mão Dex3 (ordem do SDK; na mão direita:
  polegar 0-2, indicador 0-1, médio 0-1) e o comando da base `vx, vy, vyaw, altura`.
- `observation.state` (43): juntas **medidas** — braços, yaw da cintura, as duas mãos, as duas pernas (6 cada), roll/pitch da cintura.
- `observation.{{left,right}}_hand_pressure` ({press}): {nota_press}.
- Imagens: `head_stereo_left/right`, `wrist_left/right`. Os nomes das juntas estão em `meta/info.json`.

<details><summary>Todas as colunas</summary>

{tabela_feats(i)}

</details>

## Projeto
Código (teleoperação, conversão, treino do WLA com estes dados) e wiki: {GIT} (privado; peça acesso ao Miguel).
Contato: {CONTATO}.
"""


def card_conv(usuario, t):
    pasta, slug, conv, titulo, desc, nota = t
    i, tarefas, tam = info(CONV / conv)
    f = i["features"]
    tem_press = "observation.state.left_pressure" in f
    tem_prof = "observation.images.head_depth" in f
    extras = []
    if tem_press:
        extras.append("- `observation.state.{left,right}_pressure` (9): **tato**, um valor por almofada da Dex3 = soma dos "
                      "12 sensores acima do repouso, em kPa (repouso = percentil 5 de cada sensor no episódio, mão aberta).")
    if tem_prof:
        extras.append("- `observation.images.head_depth`: **profundidade da vista da cabeça** em vídeo colorido (TURBO de "
                      "1/Z entre 0,3 e 1,2 m; preto = sem medida), calculada offline do par estéreo da ZED "
                      "(Depth Anything V2 na escala do estéreo calibrado).")
    tags = ["LeRobot", "unitree-g1", "humanoid", "dex3", "dexterous-manipulation", "teleoperation",
            "unifolm-wla", "vla"] + (["tactile"] if tem_press else []) + (["depth"] if tem_prof else [])
    return yaml_card(titulo + " (formato UnifoLM-WLA)", tags) + f"""
# Prometheus G1 Dex3 — {titulo} (formato UnifoLM-WLA)

**{desc}**

A gravação bruta [`{usuario}/prometheus-g1-dex3-{slug}`](https://huggingface.co/datasets/{usuario}/prometheus-g1-dex3-{slug})
convertida para o formato de dados do **[UnifoLM-WLA-1.0](https://github.com/unitreerobotics/unifolm-wla)** (o modelo
visão-linguagem-ação da Unitree) pelo `converte_dataset_dex3_wla.py`. A mão Dex3 continua como **dedos** (`fig6d`), não
vira garra. Os nomes das colunas seguem os da Unitree, então a normalização deles vale direto.
**É este que entra no treino.**

> 🇺🇸 The raw recording converted to the UnifoLM-WLA data format (hand pose, Dex3 fingers as fig6d{", tactile per pad" if tem_press else ""}{", head depth" if tem_prof else ""}).

{_resumo(i, tarefas, tam, nota)}

## Como baixar
```bash
huggingface-cli download {usuario}/prometheus-g1-dex3-{slug}-wla --repo-type dataset \\
    --local-dir ~/unifolm_data/<grupo>/<nome>      # a pasta que o yaml de dados do treino aponta
```
Os yamls de dados e as receitas de treino estão em `lerobot-ext/wla/treino/` do repositório (ex.: `dados_prometheus_v15.yaml`).

## Montagem
{ROBO}

## O que tem em cada quadro
- `*.{{left,right}}_ee_pose_gripper_base` (6): pose da mão no referencial da pelvis, xyz + rpy ('xyz'), pela cinemática
  direta das juntas **medidas** do braço (no estado e na ação; a ação é a pose medida em t+k).
- `*.{{left,right}}_fig6d` (6): dedos da Dex3 normalizados de 0 (aberto) a 1 (limite de fechar), na ordem
  `[polegar1, polegar2, indicador0, indicador1, médio0, médio1]` (a rotação do polegar, polegar0, fica de fora).
- `*.waist_*_joint` (3): yaw, roll e pitch da cintura. `action.base_command` (4): `vx, vy, vyaw, altura`.
- `*.{{left,right}}_leg` (6): pernas medidas (o equilíbrio é do controlador de corpo inteiro).
{chr(10).join(extras)}
- Imagens: `head_stereo_left/right`, `wrist_left/right`{", `head_depth`" if tem_prof else ""}.

<details><summary>Todas as colunas</summary>

{tabela_feats(i)}

</details>

## Usado para treinar
Fine-tuning do UnifoLM-WLA-1.0 no G1 do Prometheus (LoRA nas camadas de linguagem do VLM + DiT de ação inteiro
{"; com tato, as 18 pressões entram no estado do robô (60 -> 78 dimensões)" if tem_press else ""}). Modelo atual:
[`{usuario}/prometheus-wla-v15`](https://huggingface.co/{usuario}/prometheus-wla-v15). Detalhes no repositório: {GIT}.
Contato: {CONTATO}. Cite também o UnifoLM-WLA-1.0 (Unitree, 2026).
"""


def tabela_git(usuario):
    L = ["# Datasets do Prometheus (G1 + Dex3)", "",
         f"Todos no Hugging Face, na organização **{usuario}** (datasets públicos, CC BY 4.0; os modelos são privados). **Bruto** = como a teleoperação VR "
         "gravou (LeRobot); **WLA** = convertido para o UnifoLM-WLA (`lerobot-ext/wla/treino/converte_dataset_dex3_wla.py`: "
         "pose da mão, dedos fig6d, pressão por almofada, profundidade da cabeça). O treino usa o WLA.",
         "", "## Nossos", "",
         "| Tarefa | Eps | Quadros | Tato | Profundidade | Bruto | WLA |", "|---|---|---|---|---|---|---|"]
    for t in TAREFAS:
        pasta, slug, conv, titulo = t[:4]
        i, _, _ = info(BRUTO / pasta)
        fc = json.loads((CONV / conv / "meta/info.json").read_text())["features"]
        L.append(f"| {titulo} | {i['total_episodes']} | {i['total_frames']} | "
                 f"{'✓' if 'observation.state.left_pressure' in fc else '–'} | "
                 f"{'✓' if 'observation.images.head_depth' in fc else '–'} | "
                 f"[bruto](https://huggingface.co/datasets/{usuario}/prometheus-g1-dex3-{slug}) | "
                 f"[wla](https://huggingface.co/datasets/{usuario}/prometheus-g1-dex3-{slug}-wla) |")
    L += ["", "## De terceiros (co-treino do v8, `converte_terceiros_wla.py`)", "",
          "| Dataset | Eps | Quadros |", "|---|---|---|"]
    for r, e, q in TERCEIROS:
        L.append(f"| [{r}](https://huggingface.co/datasets/{r}) | {e} | {q} |")
    L += ["", "## Modelos", "",
          f"- [{usuario}/prometheus-wla-v15](https://huggingface.co/{usuario}/prometheus-wla-v15): WLA afinado (atual).",
          f"- [{usuario}/prometheus-er1-lora-v3](https://huggingface.co/{usuario}/prometheus-er1-lora-v3): adaptador do ER-1.",
          "- Base: [UnifoLM-WLA-1.0-Base](https://huggingface.co/unitreerobotics/UnifoLM-WLA-1.0-Base) e "
          "[UnifoLM-ER-1](https://huggingface.co/unitreerobotics/UnifoLM-ER-1) (Unitree, públicos).", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--usuario", default=ORG, help="dono dos repositórios (padrão: a organização LCAD-UFES)")
    ap.add_argument("--privado", action="store_true", help="cria privados (padrão: PÚBLICOS; os modelos é que ficam privados)")
    ap.add_argument("--cards", default="/data/mrwlker/hf_cards")
    ap.add_argument("--so-cards", action="store_true")
    ap.add_argument("--so-tabela", action="store_true")
    ap.add_argument("--so", default="", help="só as tarefas cujo slug contém este texto")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    api = HfApi()
    usuario = a.usuario
    if a.so_tabela:
        print(tabela_git(usuario))
        return
    for t in TAREFAS:
        pasta, slug, conv = t[:3]
        if a.so and a.so not in slug:
            continue
        for repo, origem, card in ((f"{usuario}/prometheus-g1-dex3-{slug}", BRUTO / pasta, card_bruto(usuario, t)),
                                   (f"{usuario}/prometheus-g1-dex3-{slug}-wla", CONV / conv, card_conv(usuario, t))):
            d = Path(a.cards) / repo.split("/")[1]
            d.mkdir(parents=True, exist_ok=True)
            (d / "README.md").write_text(card)
            print(f"📝 {d}/README.md", flush=True)
            if a.so_cards:
                continue
            api.create_repo(repo, repo_type="dataset", private=a.privado, exist_ok=True)
            # links simbólicos (V7/V9 apontam para os vídeos/dados de antes): o upload segue o link
            api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=str(origem),
                                    ignore_patterns=["README.md", "*.bak*", ".cache/**"])
            api.upload_file(path_or_fileobj=str(d / "README.md"), path_in_repo="README.md", repo_id=repo,
                            repo_type="dataset", commit_message="dataset card")
            print(f"✅ https://huggingface.co/datasets/{repo}", flush=True)
    (Path(a.cards) / "DATASETS.md").write_text(tabela_git(usuario))
    print(f"tabela do git: {a.cards}/DATASETS.md", flush=True)


if __name__ == "__main__":
    main()
