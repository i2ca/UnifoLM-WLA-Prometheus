#!/bin/bash
# V13 na Athena (14/11/2026): WLA do BASE DA UNITREE com os 11 datasets Dex3 e as ordens do ER-1.
#   screen -dmS v13_prep bash -c 'bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino/treina_v13_athena.sh > ~/v13_prep.log 2>&1'
# Etapas: espera a rotulagem do ER-1 (screens rotula_*) -> split (cafe2 = o mesmo do v12; os outros 5 eps sorteados)
# -> cache da validação -> v13a (GPU 0, ordens do ER-1) e v13n (GPU 1, frase neutra, sem contraste).
set -e
REPO=$HOME/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino
WLA=${UNIFOLM_WLA:-$HOME/DEV/unifolm-wla-lora}
PY=${PY:-$HOME/miniconda3/envs/unifolm-wla/bin/python}
DESC=/data/mrwlker/wla_v13
PASSOS=${PASSOS:-15000}
bash "$REPO/instala_treino.sh" "$WLA"
ln -sf "$REPO/prometheus_v13.yaml" "$WLA/unifolm_wla/config/training/prometheus_v13.yaml"
ln -sf "$REPO/dados_prometheus_v13.yaml" "$WLA/unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_v13.yaml"
mkdir -p "$DESC"

echo "== 1/4 espera a rotulagem do ER-1 $(date +%T)"
while screen -ls | grep -q "\.rotula_[0-9]"; do sleep 60; done
echo "   $(cat /data/mrwlker/wla_er1/rotulos/*.jsonl | wc -l) ordens"

echo "== 2/4 split $(date +%T)"
"$PY" - <<PYEOF
import json, os, random
desc = "$DESC/split.json"
if os.path.exists(desc):
    print("   já existe")
else:
    cafe2 = json.load(open("/data/mrwlker/wla_cafe2/split.json"))
    U = os.path.expanduser("~/unifolm_data")
    s = {}
    for pasta in ("Prometheus_G1_Dex3_Cafe2", "Prometheus_G1_Dex3_V9", "Prometheus_G1_Dex3_V7", "Prometheus_G1_Dex3_Medido_Dataset"):
        for n in sorted(os.listdir(f"{U}/{pasta}")):
            if n == pasta or not os.path.exists(f"{U}/{pasta}/{n}/meta/info.json"):
                continue   # (a V9 tem um link para ela mesma dentro)
            if n in cafe2:
                s[n] = cafe2[n]
                continue
            eps = json.load(open(f"{U}/{pasta}/{n}/meta/info.json"))["total_episodes"]
            val = sorted(random.Random(12).sample(range(eps), 5))
            s[n] = {"val": val, "excluidos": [], "treino": [e for e in range(eps) if e not in val]}
    json.dump(s, open(desc, "w"), indent=1)
    print("   validação:", {k: v["val"] for k, v in s.items()})
PYEOF

echo "== 3/4 cache da validação $(date +%T)"
cd "$WLA"
test -f "$DESC/val_v13.pt" || WLA_TATO=1 CUDA_VISIBLE_DEVICES="" "$PY" "$REPO/wla_v2.py" ./unifolm_wla/config/training/prometheus_v13.yaml

echo "== 4/4 treinos $(date +%T)"
COMUM="WLA_TATO=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=${WANDB_MODE:-disabled} NPROC=1 LOTE=4 ACUMULA=4 LEITORES=12 PASSOS=$PASSOS CONFIG=./unifolm_wla/config/training/prometheus_v13.yaml DADOS=./unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_v13.yaml"
ARGS="--trainer.v2.split $DESC/split.json --trainer.teste_curto 0"
# só GPUs 0 e 1 para o treino (14/11)
screen -ls | grep -q "\.treino_v13a" || screen -dmS treino_v13a bash -c "cd $WLA && env $COMUM GPU=0 RUN_ID=prometheus_v13a TREINO_PY=$REPO/treina_wla_v13.py bash treina_lora_prometheus_dex3.sh $ARGS > ~/treino_v13a.log 2>&1"
sleep 30
screen -ls | grep -q "\.treino_v13n" || screen -dmS treino_v13n bash -c "cd $WLA && env $COMUM WLA_NEUTRA=1 GPU=1 RUN_ID=prometheus_v13n TREINO_PY=$REPO/treina_wla_v13.py bash treina_lora_prometheus_dex3.sh $ARGS --trainer.v2.lingua_contraste.prob 0 > ~/treino_v13n.log 2>&1"
screen -ls | grep treino_v13
echo "FIM prep $(date +%T) — logs: ~/treino_v13a.log ~/treino_v13n.log"
