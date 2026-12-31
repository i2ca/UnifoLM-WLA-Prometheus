"""READMEs e repositórios PRIVADOS do dataset simulado do café na LCAD-UFES (rodar onde houver login do HF).
    python publica_sim_hf.py            cria os 4 repositórios e manda os READMEs
Dados: envia_hf.sh na Athena (hf upload das pastas WLA e dos .tar do bruto)."""
from huggingface_hub import HfApi
ORG, BASE = "LCAD-UFES", "prometheus-g1-dex3-sim-cafe"
T = [("abrir_a_tampa_do_pote_de_café", "Open the lid of the coffee jar.", (111951, 112447, 113218), 18), ("fechar_a_tampa_do_pote_de_café", "Close the lid of the coffee jar.", (122980, 123485, 124517), 15),
     ("pegar_a_caneca", "Pick up the white mug.", (74982, 75759, 75345), 9), ("colocar_a_caneca_no_coador", "Place the white mug under the coffee dripper.", (101234, 102066, 101492), 6),
     ("pegar_a_caneca_do_coador", "Pick up the white mug from under the coffee dripper.", (83345, 84086, 83544), 10), ("colocar_a_caneca_na_bancada", "Place the white mug on the counter.", (82426, 83102, 82591), 1),
     ("pegar_a_chaleira", "Pick up the electric kettle by its handle.", (72595, 72409, 72175), 5), ("derramar_a_chaleira_no_coador", "Pour the kettle into the coffee dripper.", (95904, 95848, 95648), 44),
     ("colocar_a_chaleira_na_base", "Place the kettle on its base.", (98758, 98712, 98509), 0)]
VAL = (255, 244, 288)


def topo(titulo, extra, n):
    return f"""---
license: cc-by-nc-4.0
task_categories:
- robotics
language:
- en
- pt
tags:
- unitree-g1
- humanoid
- dex3
- dexterous-manipulation
- simulation
- isaac-sim
{extra}pretty_name: "{titulo}"
size_categories:
- {n}
---

# {titulo}
"""


ORIGEM = """
## Como foi feito
- **Simulação, não é o robô real:** NVIDIA Isaac Sim / Isaac Lab, com cozinhas do LW-BenchHub (Lightwheel).
- **Robô:** Unitree G1 com duas mãos Dex3-1.
- **Quem faz o movimento é um roteiro programado** (cinemática inversa por etapas). Não é teleoperação nem IA.
- A posição do robô e dos objetos é sorteada a cada episódio. Uma nota automática aprova ou reprova; aqui só há aprovados.
- **Câmera:** a da cabeça, com as intrínsecas medidas no robô real, a 30 quadros/s.

## Limitações
- **Sem tato** e **sem câmeras de punho**.
- A bancada fica cerca de 13,5 cm mais alta em relação ao robô do que a mesa real do laboratório.
- Ao pegar a chaleira, a mão quase não aparece na câmera da cabeça.
- Os movimentos têm pausas curtas entre as etapas.
- O coador muda pouco de lugar (cerca de 1,5 cm para cada lado) e não é preso à bancada. A chaleira também varia pouco (1,5 cm).
"""
FIM = """
## Licença
CC BY-NC 4.0 (uso não comercial). A licença das cozinhas da Lightwheel usadas nas imagens não é declarada no SDK; a versão
publicada por eles no GitHub é CC BY-NC 4.0, e por isso adotamos a mesma. Nenhum arquivo 3D das cozinhas está incluído.

Contato: Miguel Luis Vitoria Pereira (LCAD/UFES).
"""


def wla(k):
    tot = sum(t[2][k - 1] for t in T); r = f"{ORG}/{BASE}-kitchen{k}-wla"
    tab = "\n".join(f"| `Sim_Cafe_{n}` | {f} | 300 | {q[k - 1]} |" for n, f, q, _ in T)
    return r, topo(f"Prometheus G1 Dex3 - Café simulado, cozinha {k} (formato UnifoLM-WLA)", "- LeRobot\n- unifolm-wla\n- vla\n- depth\n", "100K<n<1M") + f"""
**2.700 episódios de 9 tarefas de preparo de café**, {tot:,} quadros ({tot / 30 / 3600:.1f} h), prontos para treinar o
[UnifoLM-WLA](https://github.com/unitreerobotics/unifolm-wla).

> 🇺🇸 2,700 simulated episodes (Isaac Sim, scripted policy) of 9 coffee-making tasks with a Unitree G1 and Dex3 hands, in UnifoLM-WLA format.

Cada pasta é um dataset LeRobot v3.0 separado:

| Pasta | Frase da tarefa | Episódios | Quadros |
|---|---|---|---|
{tab}

`split.json` separa treino e validação ({VAL[k - 1]} episódios de validação nesta cozinha).

## Como baixar
```bash
hf download {r} --repo-type dataset --local-dir Prometheus_Sim_Cafe_C{k}
```

## O que tem em cada quadro
- `observation.images.head_stereo_left`: câmera da cabeça, 640x480 (imagem de 640x360 com 60 px pretos em cima e embaixo).
- `observation.images.head_depth`: profundidade da mesma câmera, em vídeo colorido (TURBO de 1/Z entre 0,3 e 1,2 m; preto = sem medida).
- `*.{{left,right}}_ee_pose_gripper_base` (6): pose da mão em relação à pelve (xyz + rotação), das juntas **medidas**, também na ação.
- `*.{{left,right}}_fig6d` (6): dedos, de 0 (aberto) a 1 (fechado). No estado é o medido; na ação é o **comando**.
- `*.waist_*_joint` (3), `*.{{left,right}}_leg` (6) e `action.base_command` (4): cintura, pernas e comando da base (parada).
{ORIGEM}
Os dados brutos estão em `{ORG}/{BASE}`.
{FIM}""".replace(f"{tot:,}", f"{tot:,}".replace(",", "."))


def bruto():
    tab = "\n".join(f"| `{n}` | {f} | 900 | {rep} |" for n, f, _, rep in T)
    return f"{ORG}/{BASE}", topo("Prometheus G1 Dex3 - Café simulado (bruto, cozinhas 1 a 3)", "", "1K<n<10K") + f"""
**8.100 episódios de 9 tarefas de preparo de café em 3 cozinhas simuladas** (300 por tarefa em cada cozinha), como
saíram do gerador.

> 🇺🇸 Raw output of our Isaac Sim generator: 8,100 scripted coffee-making episodes in 3 kitchens (Unitree G1, Dex3 hands).

| Tarefa | Frase | Aprovados (aqui) | Reprovados (fora) |
|---|---|---|---|
{tab}

## Arquivos
Um `.tar` por cozinha e tarefa: `cozinha_K/TAREFA.tar`. Dentro, uma pasta por episódio:
- `video.mp4`: 640x1080 a 30 quadros/s, três imagens de 640x360 empilhadas: cabeça, profundidade e panorâmica.
- `dados.npz`: `estado` (T x 43 juntas medidas), `acao` (T x 29 juntas comandadas), `fase` (etapa do roteiro), `objetos`
  (T x 9 objetos x 7: posição e quatérnio) e os nomes (`nomes_estado`, `nomes_acao`, `nomes_objetos`).
- `nota.json`: nota, medidas, semente, posições sorteadas e se é treino ou validação (`divisao`).

```bash
hf download {ORG}/{BASE} --repo-type dataset --local-dir sim_cafe
tar -xf sim_cafe/cozinha_1/pegar_a_caneca.tar
```
Para treinar o UnifoLM-WLA, use as versões convertidas: `{ORG}/{BASE}-kitchen1-wla`, `-kitchen2-wla` e `-kitchen3-wla`.
{ORIGEM}{FIM}"""


if __name__ == "__main__":
    api = HfApi()
    for r, card in [bruto(), wla(1), wla(2), wla(3)]:
        api.create_repo(r, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=r, repo_type="dataset", commit_message="README")
        print(r, "privado:", api.dataset_info(r).private)
