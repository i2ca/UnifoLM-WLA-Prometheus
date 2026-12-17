# Protocolo: pegar a caneca — v9 x v13a3 (25/11/2026)

Objetivo: placar com o MESMO teste para os modelos, em vez de impressão. 10 tentativas por modelo.

## Montagem (igual em todas as tentativas)
- Mesa antiga, mesma luz, robô com os pés nas marcas de fita no chão, cintura reta.
- Executor sempre pelo `sobe_cabine_wla.sh` (pose de gravação); a tarefa vem da cabine ("pegar a caneca").
- Caneca branca vazia, ALÇA PARA A DIREITA do robô (sempre igual).
- 5 posições marcadas com fita na mesa (centro da caneca), medidas a partir da posição "C":
  - **C**: na frente da mão direita, onde ele costuma pegar
  - **E**: 10 cm à esquerda de C (para o lado do corpo)
  - **D**: 10 cm à direita de C
  - **P**: 8 cm mais perto do robô
  - **L**: 8 cm mais longe
- Ordem das tentativas (a mesma para todos os modelos): C, E, D, P, L, C, E, D, P, L.

## Modelos
| id | modelo | servidor (na PGX, pasta lerobot-ext/wla) |
|---|---|---|
| A | v9 (o que pegava na mesa antiga) | `RUN=prometheus_v9 bash sobe_wla_servidor_dex3.sh <passo>` (ver o passo em `ls ~/DEV/unifolm-wla/playground/Checkpoints/prometheus_v9/checkpoints`; se reclamar da normalização, ele lista as chaves: usar a do v9) |
| B | v13a3@15000, sem orquestrador | `RUN=prometheus_v13a3 UNNORM=Prometheus_Cafe2 SERVIDOR_EXTRA="--tato-sens-s 0 --atencao 0" bash sobe_wla_servidor_dex3.sh 15000` |
| C (opcional) | v13a3@15000 + ER-1 v4 | servidor B + executor com `--orquestra v4` |

Executor: o de SEMPRE (põe `--dedos-estado medido`, `--juntas-travadas 20`, braço esquerdo parado e a pose de
gravação). A e B:
```
TERMINOU=1 FALA=0 bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/sobe_cabine_wla.sh
```
C (com o ER-1 v4 dando as ordens): o mesmo, com `--orquestra v4` no fim.

## Cada tentativa
1. Robô na pose de gravação, mão aberta, caneca na marca. Ninguém encosta na caneca nem na mão.
2. Na cabine: "pegar a caneca". Cronômetro a partir daí. **Limite: 60 s.**
3. Parar (⏸ na cabine) quando: levantou e segurou 3 s, OU passou 60 s, OU derrubou a caneca, OU pânico.
4. Anotar no `placar_caneca.csv` (1 = sim, 0 = não).

## O que anotar
- `chegou`: os dedos ficaram em volta da caneca (a caneca entre o polegar e os outros dedos).
- `fechou_na_caneca`: fechou com a caneca dentro (garra ~3,8; no vazio fica ~1,9).
- `levantou`: tirou a caneca da mesa ≥ 5 cm e segurou 3 s. **= SUCESSO.**
- `fechou_no_vazio`, `derrubou`, `panico`: aconteceu em algum momento.
- `tempo_s`: até levantar (vazio se não levantou).
- `obs`: o que ele fez de errado, curto ("parou 10 cm à direita", "mão inclinada", "fechou cedo").

## Como ler o resultado
- Com 10 tentativas, diferença de **3 ou mais sucessos** entre dois modelos é real; 1–2 é empate.
- Se nenhum passa de ~3/10 em `chegou`, o problema é a aproximação (dados/pose), não o fechar.
- A pasta da execução fica em `~/wla_real_runs/` (última criada): ela me deixa refazer o replay offline.
