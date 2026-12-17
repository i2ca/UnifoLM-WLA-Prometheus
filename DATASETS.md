# Datasets do Prometheus (G1 + Dex3)

Todos no Hugging Face, na organização **LCAD-UFES** (datasets públicos, CC BY 4.0; os modelos são privados). **Bruto** = como a teleoperação VR gravou (LeRobot); **WLA** = convertido para o UnifoLM-WLA (`lerobot-ext/wla/treino/converte_dataset_dex3_wla.py`: pose da mão, dedos fig6d, pressão por almofada, profundidade da cabeça). O treino usa o WLA.

## Nossos

| Tarefa | Eps | Quadros | Tato | Profundidade | Bruto | WLA |
|---|---|---|---|---|---|---|
| Maçã no X preto | 50 | 27569 | – | – | [bruto](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-apple-on-black-x) | [wla](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-apple-on-black-x-wla) |
| Pegar a caneca branca (v1) | 47 | 9533 | – | – | [bruto](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-pick-white-mug-v1) | [wla](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-pick-white-mug-v1-wla) |
| Caneca embaixo do coador (v1) | 50 | 15531 | – | – | [bruto](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-mug-under-strainer-v1) | [wla](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-mug-under-strainer-v1-wla) |
| Pegar a caneca branca (v2, mesa nova) | 55 | 21355 | – | ✓ | [bruto](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-pick-white-mug-v2) | [wla](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-pick-white-mug-v2-wla) |
| Pegar a maçã (mesa nova) | 52 | 25008 | – | ✓ | [bruto](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-pick-apple) | [wla](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-pick-apple-wla) |
| Caneca embaixo do coador (v2, mesa nova) | 30 | 15796 | – | ✓ | [bruto](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-mug-under-strainer-v2) | [wla](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-mug-under-strainer-v2-wla) |
| Pegar a caneca branca com tato (13 posições) | 32 | 13934 | ✓ | ✓ | [bruto](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-pick-white-mug-tactile) | [wla](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-pick-white-mug-tactile-wla) |
| Ligar a chaleira elétrica (apertar o botão), com tato | 25 | 11034 | ✓ | ✓ | [bruto](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-kettle-switch-tactile) | [wla](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-kettle-switch-tactile-wla) |
| Café 2 — pegar a caneca branca | 50 | 18453 | ✓ | ✓ | [bruto](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-cafe2-pick-white-mug) | [wla](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-cafe2-pick-white-mug-wla) |
| Café 2 — caneca embaixo do coador | 49 | 16384 | ✓ | ✓ | [bruto](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-cafe2-mug-under-dripper) | [wla](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-cafe2-mug-under-dripper-wla) |
| Café 2 — caneca no X | 50 | 11812 | ✓ | ✓ | [bruto](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-cafe2-mug-on-x) | [wla](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-cafe2-mug-on-x-wla) |
| Café 3 — pegar a caneca branca (mesa com pano branco) | 25 | 4069 | ✓ | ✓ | [bruto](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-cafe3-pick-white-mug) | [wla](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-cafe3-pick-white-mug-wla) |
| Café 3 — caneca embaixo do coador (mesa com pano branco) | 25 | 6752 | ✓ | ✓ | [bruto](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-cafe3-mug-under-dripper) | [wla](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-cafe3-mug-under-dripper-wla) |

## De terceiros (co-treino do v8, `converte_terceiros_wla.py`)

| Dataset | Eps | Quadros |
|---|---|---|
| [alexandrosnt/g1_ee_dex3_green_cube_blue_box](https://huggingface.co/datasets/alexandrosnt/g1_ee_dex3_green_cube_blue_box) | 124 | 54117 |
| [bae-air-lab/G1_Dex3_PickVeggis_605ep](https://huggingface.co/datasets/bae-air-lab/G1_Dex3_PickVeggis_605ep) | 605 | 261724 |
| [Breno-de-Angelo/unitree-g1-dex3-1-pick-kettle-v3](https://huggingface.co/datasets/Breno-de-Angelo/unitree-g1-dex3-1-pick-kettle-v3) | 30 | 10900 |
| [Breno-de-Angelo/unitree-g1-dex3-1-pick-kettle-white-table](https://huggingface.co/datasets/Breno-de-Angelo/unitree-g1-dex3-1-pick-kettle-white-table) | 83 | 20322 |
| [lewislf/G1_Dex3_pick_white_cup_right8_1squeeze](https://huggingface.co/datasets/lewislf/G1_Dex3_pick_white_cup_right8_1squeeze) | 238 | 52952 |
| [memory-vla/unitree_g1_dex3_press_knob](https://huggingface.co/datasets/memory-vla/unitree_g1_dex3_press_knob) | 42 | 8219 |
| [rahul-ai-01/unitree_g1_upper_body_pick_and_place_data](https://huggingface.co/datasets/rahul-ai-01/unitree_g1_upper_body_pick_and_place_data) | 830 | 494750 |

## Modelos

- [LCAD-UFES/prometheus-wla-v15](https://huggingface.co/LCAD-UFES/prometheus-wla-v15): WLA afinado (atual).
- [LCAD-UFES/prometheus-er1-lora-v3](https://huggingface.co/LCAD-UFES/prometheus-er1-lora-v3): adaptador do ER-1.
- Base: [UnifoLM-WLA-1.0-Base](https://huggingface.co/unitreerobotics/UnifoLM-WLA-1.0-Base) e [UnifoLM-ER-1](https://huggingface.co/unitreerobotics/UnifoLM-ER-1) (Unitree, públicos).
