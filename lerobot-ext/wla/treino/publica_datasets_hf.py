#!/usr/bin/env python
"""Publica os datasets do Prometheus (G1 + Dex3) no Hugging Face, cada um com README (dataset card) (09/11/2026).

Para cada tarefa sobem DOIS repositórios públicos de dataset:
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
    ("maca_x_preto_2026-09-30", "apple-on-black-x", "Prometheus_G1_Dex3_Cafe/G1_Dex3_Maca_X_Preto",
     "Apple onto the black X",
     "The robot picks up an apple from the table and places it on a black X marked on the table.",
     "First dataset of the project (30 Sep 2026)."),
    ("copo_branco_2026-10-01", "pick-white-mug-v1", "Prometheus_G1_Dex3_Cafe/G1_Dex3_Copo_Branco",
     "Pick up the white mug (v1)",
     "The robot picks up a white mug from the table with the right hand, upright.",
     "Recorded 1 Oct 2026; 3 of the original 50 episodes were removed."),
    ("copo_no_coador_2026-10-01", "mug-under-strainer-v1", "Prometheus_G1_Dex3_Cafe/G1_Dex3_Copo_No_Coador",
     "Place the white mug under the coffee strainer (v1)",
     "The robot carries the white mug and places it under a coffee strainer (pour-over coffee setup).",
     "Recorded 1 Oct 2026."),
    ("pegar_caneca_mesa_nova", "pick-white-mug-v2", "Prometheus_G1_Dex3_V7/G1_Dex3_Pegar_Caneca_Mesa_Nova",
     "Pick up the white mug (v2, new table)",
     "Same task as v1 on the new coffee table, with more varied mug positions.",
     "Finger joints measured correctly (earlier recordings stored the Dex3 joints as zeros in the state)."),
    ("pegar_maca_mesa_nova", "pick-apple", "Prometheus_G1_Dex3_V7/G1_Dex3_Pegar_Maca_Mesa_Nova",
     "Pick up the apple (new table)",
     "The robot picks up an apple from the new coffee table.",
     "Finger joints measured correctly."),
    ("cafe_caneca_no_coador", "mug-under-strainer-v2", "Prometheus_G1_Dex3_V7/G1_Dex3_Cafe_Caneca_No_Coador",
     "Place the white mug under the coffee strainer (v2, new table)",
     "Same task as v1 on the new coffee table.",
     "Finger joints measured correctly."),
    ("cafe_pegar_copo_pressao_13pos", "pick-white-mug-tactile", "Prometheus_G1_Dex3_V9/G1_Dex3_Pegar_Copo_Tato",
     "Pick up the white mug, with tactile sensing (13 positions)",
     "The robot picks up the white mug placed at 13 random positions around the training area, about 2-5 "
     "grasps per position. Records the full Dex3 tactile array (9 pads x 12 taxels per hand).",
     "Locomotion disabled during recording (the operator's joystick cannot move the robot)."),
    ("cafe_ligar_chaleira_v3_sem_tomada_25ep", "kettle-switch-tactile",
     "Prometheus_G1_Dex3_V9/G1_Dex3_Ligar_Chaleira",
     "Turn on the electric kettle (press the switch), with tactile sensing",
     "The robot presses the power switch of an electric kettle with a thumb-finger pinch of the right hand. "
     "The kettle is UNPLUGGED (for safety): the motion is real, but the power lamp does not light up.",
     "Episodes 8 and 18 of the original 27 were removed (bad pinch). Thumb-finger pinch on the right trigger; "
     "the right-hand pinch of this recording did not align the finger tips well (fixed after the recording)."),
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

ROBO = """- **Robot:** Unitree G1 humanoid (29 DoF) with two Unitree **Dex3-1** three-finger hands (7 DoF each,
  9 tactile pads x 12 taxels per hand), standing (whole-body controller keeps balance; legs recorded as measured).
- **Teleoperation:** XR headset + hand controllers (based on Unitree's `xr_teleoperate`): arm IK from the
  controller poses, whole-hand grip on the grip button, thumb-finger pinch on the trigger.
- **Cameras (30 fps, 640x480):** head stereo pair (ZED, left/right) and one camera on each wrist."""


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
tags:
{t}
pretty_name: "Prometheus G1 Dex3 - {titulo}"
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files: data/*/*.parquet
---
"""


def tabela_feats(i):
    linhas = ["| feature | shape | dtype |", "|---|---|---|"]
    for k, v in i["features"].items():
        linhas.append(f"| `{k}` | {v.get('shape')} | {v.get('dtype')} |")
    return "\n".join(linhas)


def card_bruto(usuario, t):
    pasta, slug, conv, titulo, desc, nota = t
    i, tarefas, tam = info(BRUTO / pasta)
    press = i["features"]["observation.left_hand_pressure"]["shape"][0]
    nota_press = ("full tactile array: 9 pads x 12 taxels = 108 raw values per hand (30000 = no sensor)"
                  if press == 108 else
                  "only the first 33 raw tactile values per hand (a recording bug truncated the array; "
                  "not usable as touch)")
    dur = i["total_frames"] / i["fps"] / 60
    codec = (i["features"]["observation.images.head_stereo_left"].get("info") or {}).get("video.codec", "h264")
    return yaml_card(titulo, ["LeRobot", "unitree-g1", "humanoid", "dex3", "dexterous-manipulation",
                              "teleoperation", "tactile"] if press == 108 else
                     ["LeRobot", "unitree-g1", "humanoid", "dex3", "dexterous-manipulation", "teleoperation"]) + f"""
# Prometheus G1 Dex3 — {titulo} (raw)

{desc}

Raw teleoperation recording of the **Prometheus** humanoid (LCAD / UFES, Brazil), exactly as captured by the
VR teleoperation (LeRobot v3 format). A version converted to the UnifoLM-WLA data format is in
[`{usuario}/prometheus-g1-dex3-{slug}-wla`](https://huggingface.co/datasets/{usuario}/prometheus-g1-dex3-{slug}-wla).

> 🇧🇷 Gravação bruta da teleoperação VR do G1 "Prometheus" (LCAD/UFES). Tarefa: *{tarefas[0] if tarefas else titulo}*

| | |
|---|---|
| Task (language instruction) | {"; ".join(f"*{x}*" for x in tarefas)} |
| Episodes | {i['total_episodes']} |
| Frames | {i['total_frames']} ({dur:.1f} min at {i['fps']} fps) |
| Size | {tam / 1e6:.0f} MB |
| Format | LeRobot {i.get('codebase_version')}, videos {codec} |
| Notes | {nota} |

## Setup
{ROBO}

## Features
- `action` (33): commanded joint positions — 7 per arm, waist yaw, 7 per Dex3 hand (SDK order: right hand is
  thumb 0-2, index 0-1, middle 0-1), and the base command `vx, vy, vyaw, height`.
- `observation.state` (43): measured joints — arms, waist yaw, both hands, both legs (6 each), waist roll/pitch.
- `observation.{{left,right}}_hand_pressure` ({press}): {nota_press}.
- Images: `head_stereo_left/right`, `wrist_left/right`. Joint names are in `meta/info.json`.

{tabela_feats(i)}

## Load
```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("{usuario}/prometheus-g1-dex3-{slug}")
```

## Project
Code (teleoperation, conversion, training of UnifoLM-WLA with these data): {GIT}

## Citation
```bibtex
@misc{{prometheus-g1-dex3-{slug},
  author = {{Miguel and LCAD/UFES}},
  title  = {{Prometheus G1 Dex3: {titulo}}},
  year   = {{2026}},
  howpublished = {{\\url{{https://huggingface.co/datasets/{usuario}/prometheus-g1-dex3-{slug}}}}}
}}
```
"""


def card_conv(usuario, t):
    pasta, slug, conv, titulo, desc, nota = t
    i, tarefas, tam = info(CONV / conv)
    f = i["features"]
    tem_press = "observation.state.left_pressure" in f
    tem_prof = "observation.images.head_depth" in f
    extras = []
    if tem_press:
        extras.append("- `observation.state.{left,right}_pressure` (9): **tactile**, one value per Dex3 pad = sum "
                      "over its 12 taxels of the pressure above rest, in kPa (rest = 5th percentile of each taxel "
                      "in the episode, hand open).")
    if tem_prof:
        extras.append("- `observation.images.head_depth`: **depth of the head view**, colour-mapped video (TURBO "
                      "of 1/Z over 0.3-1.2 m, black = no measurement), computed offline from the ZED stereo pair "
                      "(Depth Anything V2 dense depth scaled by the calibrated stereo).")
    tags = ["LeRobot", "unitree-g1", "humanoid", "dex3", "dexterous-manipulation", "teleoperation",
            "unifolm-wla", "vla"] + (["tactile"] if tem_press else []) + (["depth"] if tem_prof else [])
    dur = i["total_frames"] / i["fps"] / 60
    return yaml_card(titulo + " (UnifoLM-WLA format)", tags) + f"""
# Prometheus G1 Dex3 — {titulo} (UnifoLM-WLA format)

{desc}

The raw recording [`{usuario}/prometheus-g1-dex3-{slug}`](https://huggingface.co/datasets/{usuario}/prometheus-g1-dex3-{slug})
converted to the data format of **[UnifoLM-WLA-1.0](https://github.com/unitreerobotics/unifolm-wla)** (Unitree's
vision-language-action model) by `converte_dataset_dex3_wla.py` ({GIT}). The Dex3 hand is kept as fingers
(`fig6d`), not reduced to a gripper. Column names follow Unitree's so their normalisation applies directly.

> 🇧🇷 A gravação bruta convertida para o formato do UnifoLM-WLA (pose da mão, dedos fig6d{", pressão por almofada" if tem_press else ""}{", profundidade da cabeça" if tem_prof else ""}).

| | |
|---|---|
| Task (language instruction) | {"; ".join(f"*{x}*" for x in tarefas)} |
| Episodes | {i['total_episodes']} |
| Frames | {i['total_frames']} ({dur:.1f} min at {i['fps']} fps) |
| Size | {tam / 1e6:.0f} MB |
| Notes | {nota} |

## Setup
{ROBO}

## Features
- `*.{{left,right}}_ee_pose_gripper_base` (6): hand pose in the pelvis frame, xyz + rpy ('xyz'), from forward
  kinematics of the **measured** arm joints (state and action; the action is the measured pose at t+k).
- `*.{{left,right}}_fig6d` (6): Dex3 fingers normalised to 0 (open) .. 1 (closing limit), order
  `[thumb1, thumb2, index0, index1, middle0, middle1]` (thumb rotation thumb0 is not part of fig6d).
- `*.waist_*_joint` (3): waist yaw, roll, pitch. `action.base_command` (4): `vx, vy, vyaw, height`.
- `*.{{left,right}}_leg` (6): measured legs (balance is handled by the whole-body controller).
{chr(10).join(extras)}
- Images: `head_stereo_left/right`, `wrist_left/right`{", `head_depth`" if tem_prof else ""}.

{tabela_feats(i)}

## Used to train
Fine-tuning of UnifoLM-WLA-1.0 on the Prometheus G1 (LoRA on the VLM language layers + full action DiT
{"; v9: the 18 tactile values are added to the robot state (60 -> 78 dims)" if tem_press else ""}). Details,
configs and validation in {GIT}.

## Citation
```bibtex
@misc{{prometheus-g1-dex3-{slug}-wla,
  author = {{Miguel and LCAD/UFES}},
  title  = {{Prometheus G1 Dex3: {titulo} (UnifoLM-WLA format)}},
  year   = {{2026}},
  howpublished = {{\\url{{https://huggingface.co/datasets/{usuario}/prometheus-g1-dex3-{slug}-wla}}}}
}}
```
Please also cite UnifoLM-WLA-1.0 (Unitree, 2026).
"""


def tabela_git(usuario):
    L = ["# Datasets do Prometheus (G1 + Dex3)", "",
         "Todos públicos no Hugging Face, cada um com README (dataset card). **Bruto** = como a teleoperação VR "
         "gravou (LeRobot v3); **WLA** = convertido para o UnifoLM-WLA (`lerobot-ext/wla/treino/"
         "converte_dataset_dex3_wla.py`: pose da mão, dedos fig6d, pressão por almofada, profundidade da cabeça).",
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
    L += ["", "## Modelo base", "",
          "- [UnifoLM-WLA-1.0-Base](https://huggingface.co/unitreerobotics/UnifoLM-WLA-1.0-Base) e os datasets "
          "da Unitree com que ele foi pré-treinado: [coleção UnifoLM-WLA-1.0](https://huggingface.co/collections/"
          "unitreerobotics/unifolm-wla-10).", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--usuario", default=None, help="padrão: o do hf auth whoami")
    ap.add_argument("--cards", default="/data/mrwlker/hf_cards")
    ap.add_argument("--so-cards", action="store_true")
    ap.add_argument("--so-tabela", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    api = HfApi()
    try:
        usuario = a.usuario or api.whoami()["name"]
    except Exception:   # sem login: só dá para gerar os cards (com um nome provisório)
        if not (a.so_cards or a.so_tabela):
            raise SystemExit("sem login no Hugging Face: rode  hf auth login  (token com escrita)")
        usuario = "USUARIO"
    if a.so_tabela:
        print(tabela_git(usuario))
        return
    for t in TAREFAS:
        pasta, slug, conv = t[:3]
        for repo, origem, card in ((f"{usuario}/prometheus-g1-dex3-{slug}", BRUTO / pasta, card_bruto(usuario, t)),
                                   (f"{usuario}/prometheus-g1-dex3-{slug}-wla", CONV / conv, card_conv(usuario, t))):
            d = Path(a.cards) / repo.split("/")[1]
            d.mkdir(parents=True, exist_ok=True)
            (d / "README.md").write_text(card)
            print(f"📝 {d}/README.md", flush=True)
            if a.so_cards:
                continue
            api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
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
