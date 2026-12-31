# Simulação do café no Isaac Sim (G1 + Dex3)

O nosso G1 com as mãos Dex3 fazendo café em cozinhas do LW-BenchHub, no Isaac Sim 5.0. Serve para:

1. **Gravar dataset sozinho**: um roteiro executa 9 tarefas, dá nota de 0 a 100 e separa aprovados de reprovados.
2. **Testar o WLA** na simulação, com a mesma nota.
3. **Comandar a simulação como se fosse o robô real**, pelas mesmas portas de rede.

| Parte | Situação em 29/12/2026 |
|---|---|
| Gravação do dataset (cozinhas 1, 2 e 3) | funcionando: mais de 6.800 episódios aprovados |
| Cozinhas ao vivo na página web (até 10) | funcionando: 28 a 30 fps na RTX 4090 |
| Conversão para o formato do WLA | funcionando e conferida contra os vídeos originais |
| Teste do WLA (`--wla`) | escrito, **ainda não rodado no Isaac** |
| Ponte igual à do robô (`ponte.sh`) | escrita, **ainda não testada** |
| `instala.sh` | reúne os passos usados na nossa máquina; **ainda não testado do zero** |

As tarefas: pegar a caneca, colocar no coador, pegar do coador, colocar na bancada, pegar a chaleira, derramar no
coador, colocar a chaleira na base, abrir o pote de café e fechar o pote.

## O que precisa

- Ubuntu 22.04 ou 24.04 e placa NVIDIA RTX. Usamos RTX 4090 (24 GB), driver 575.64, 32 GB de RAM e Ubuntu 24.04.
- 6 simulações juntas usam cerca de 11 GB da placa e 13 GB de RAM.
- Uns 30 GB de disco para a instalação, mais uns 2,5 GB a cada 1.000 episódios gravados.
- `git`, `curl`, `screen` e `ffmpeg` com `h264_nvenc` (`ffmpeg -encoders | grep nvenc`).
- Não precisa de sudo.

## Instalar

```bash
git clone --recursive https://github.com/i2ca/UnifoLM-WLA-Prometheus
```
```bash
bash UnifoLM-WLA-Prometheus/lw_cafe/instala.sh
```

O script instala o conda (se faltar), o LW-BenchHub com Isaac Sim 5.0 e Isaac Lab, o modelo do G1 + Dex3 da Unitree e as
10 cozinhas. Pode rodar de novo: ele pula o que já existe.

Os scripts ligam `OMNI_KIT_ACCEPT_EULA=YES`: ao usá-los, você aceita a licença do Isaac Sim.

| Variável | Para quê |
|---|---|
| `LW_CONDA` | pasta do conda, se não for `~/miniforge3` |
| `LW_PROXY` | `http://host:porta`, se a máquina só sai para a internet por proxy |

## Rodar

Todos os comandos são de dentro de `lw_cafe/`.

**Página ao vivo** (deixe aberta em outro terminal; abre em http://127.0.0.1:8611):

```bash
bash pagina.sh
```

Para ver de outro computador, use `bash pagina.sh 0.0.0.0`. A página é só leitura, mas não tem senha: use em rede confiável.

**Teste rápido**, em que cada um dos 6 robôs faz cada sequência de tarefas uma vez, na cozinha 1:

```bash
bash gera.sh ~/teste_cafe 1 6 --conta_tudo
```

**Gravar o dataset**, 300 episódios aprovados por tarefa em cada uma das cozinhas 1, 2 e 3:

```bash
screen -dmS dataset bash -c 'bash grava_tudo.sh ~/dataset_cafe 300 1 2 3 > ~/dataset_cafe.log 2>&1'
```

Pode parar e rodar de novo: continua de onde parou, e religa sozinho se um simulador cair ou travar.

**Só ver as cozinhas** com movimentos gravados (3, 6, 9 ou 10 ao mesmo tempo):

```bash
bash abre.sh 6
```

### O que sai da gravação

```
PASTA/{aprovados,reprovados}/<tarefa>/<id>/
  video.mp4   cabeça, profundidade e panorâmica empilhadas (640x360 cada, 30 quadros/s)
  dados.npz   43 juntas medidas, 29 alvos, fase e pose de cada objeto em cada quadro
  nota.json   nota, motivo do erro, medidas, posições sorteadas, cozinha, treino ou validação
```

## Comandar como o robô real (ainda não testado)

```bash
bash ponte.sh 1 caneca
```

Os argumentos são a cozinha e a sequência: `caneca`, `chaleira` ou `pote`. A ponte abre as portas do init do robô:

| Porta | O quê |
|---|---|
| 5555 | câmera da cabeça e profundidade |
| 6000 / 6001 | comando / estado do corpo (só cintura e braços obedecem) |
| 6003 / 6002 | comando / estado dos dedos |
| 6004 | modo do robô |
| 6006 / 6007 | pânico e rearme / estado do pânico |
| 6010 | só da simulação: sortear posições e dar nota |

O executor do robô aponta para ela com a pose inicial da simulação. Ele precisa do [servidor do WLA](../docs/wiki/Servidor-e-Execucao.md):

```bash
python ../lerobot-ext/wla/roda_wla_real.py --robo 127.0.0.1 --servidor ws://127.0.0.1:8601 --pose sim_cafe --cintura-reta --dedos-estado medido --voz nenhuma --narra ''
```

Comandos da simulação (rode no ambiente `lw_benchhub`):

```bash
python manda.py sorteia chaleira
```
```bash
python manda.py marca
```
```bash
python manda.py nota "pegar a chaleira"
```
```bash
python manda.py panico
```
```bash
python manda.py rearma
```

`marca` guarda o começo da tarefa; a `nota` compara com esse instante. Por padrão a ponte só aceita conexões da própria
máquina. `bash ponte.sh 1 caneca --host 0.0.0.0` abre para a rede, sem senha.

**Diferenças do robô real:** o robô não anda, não há câmeras de punho nem pressão nas mãos, o peso do braço já vem
compensado e o aperto dos dedos é aproximado.

## Testar o WLA (ainda não rodado no Isaac)

O roteiro prepara a cena até a tarefa e o modelo assume. A cota é o número de tentativas por tarefa:

```bash
bash gera.sh ~/teste_wla 1 20 --wla ws://127.0.0.1:8601
```

O WLA não comanda o giro do polegar. Nas duas tarefas do pote, esse giro é uma regra fixa em `politica_wla.py`.

## Converter e treinar

Os arquivos estão em `treino/`. `converte_sim_wla.py` gera um dataset LeRobot v3.0 por tarefa, e `confere_conv.py` compara
quadros sorteados com os originais. Eles e o treino (`treina_sim.py`, `monta_config.py`, `treina_c1.sh`) têm caminhos da nossa
máquina de treino: ajuste antes de usar.

## Arquivos

| Arquivo | O quê |
|---|---|
| `gera_dataset.py`, `tarefas.py` | gravação; sorteio, movimento e nota das 9 tarefas |
| `cena.py`, `lugares.py`, `cameras_prometheus.py`, `robo_unitree.py` | cena, lugar do robô em cada cozinha, câmeras e robô |
| `ponte_isaac.py`, `manda.py` | portas do robô real e comandos da simulação |
| `politica_wla.py` | o WLA no lugar do roteiro |
| `pagina.py`, `cozinhas.html`, `cozinhas_web.py` | página ao vivo e cozinhas com movimentos gravados |
| `objetos_usd/` | caneca, coador, chaleira, potes e colher medidos dos nossos |

## De terceiros

As cozinhas (Lightwheel), o Isaac Sim (NVIDIA) e o modelo do G1 (Unitree) **não** estão neste repositório: o instalador
baixa de cada fonte, e valem as licenças deles. `robo_unitree.py` foi adaptado do `unitree_sim_isaaclab` da Unitree.

## Claude no robô real

O Claude conversa com a pessoa e controla o G1 por ferramentas (ver, medir, mover a mão, mexer os dedos). Não há treino:
ele olha as câmeras, mede em 3D e decide. O WLA não participa.

| Arquivo | O que faz |
|---|---|
| `painel_claude.py`, `painel_claude.html` | tela de conversa; abre o Claude Code e retoma sozinho se a resposta travar |
| `servidor_gemini.py` | ferramentas e servidor de ações (mesmo protocolo do WLA, porta 8601) |
| `servidor_textos.py` | instruções e lista de ferramentas |
| `alcance.py` | escolhe o giro do tronco e confere se o braço bate no corpo |
| `cameras_ao_vivo.py` | câmeras do robô ao vivo na tela |
| `cafe_claude_real.sh` / `cafe_claude.sh` | abre tudo para o robô real / para a simulação |

No notebook (com `claude auth login` já feito):

```bash
bash cafe_claude_real.sh
```

Ele mostra o comando que deve ser rodado na PGX. **O robô se move**: fique com o botão de pânico na mão. Só a junta 20
(pulso esquerdo, com defeito) fica fora do controle. Não há parada por temperatura: acompanhe os ombros no painel.

Situação em 30/12/2026, no robô real: caneca no coador, e pegar, inclinar (vazia) e devolver a chaleira já funcionaram, com
ajuda da pessoa em alguns momentos. Abrir o pote de café ainda não foi confirmado. Faltam no git: `suporte.usda` e
`scoop_punho.usda` (suporte da colher; `faz_suporte.py` os gera).

Em inglês (conversa, voz e tela), já no Opus:

```bash
IDIOMA=en MODELO=claude-opus-5-6 bash cafe_claude_real.sh
```

A voz em inglês baixa na PGX no primeiro uso.
