#!/bin/bash
# CAFE2 / v12 na Athena (13/11/2026) — o TESTE BARATO do controle: o mesmo treino com e sem a frase do passo.
#   screen -dmS cafe2_prep bash -c 'bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino/treina_cafe2_athena.sh > ~/cafe2_prep.log 2>&1'
# Etapas (cada uma pula o que já está pronto): converte (converte_dataset_dex3_wla.py; a head_depth já vem gravada,
# colorida, não precisa do profundidade_v7) -> split (5 eps de validação por dataset) -> cache da validação ->
# DUAS screens, uma GPU cada: v12a (GPU 0, com a frase) e v12n (GPU 1, frase neutra, sem contraste de frase).
set -e
REPO=$HOME/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino
WLA=${UNIFOLM_WLA:-$HOME/DEV/unifolm-wla-lora}
PY=${PY:-$HOME/miniconda3/envs/unifolm-wla/bin/python}
BRUTO=/data/mrwlker/datasets_prometheus
DEST=/data/mrwlker/unifolm_data/Prometheus_G1_Dex3_Cafe2
DESC=/data/mrwlker/wla_cafe2
PASSOS=${PASSOS:-4000}
NOMES="G1_Dex3_Cafe2_01_Pegar_Caneca G1_Dex3_Cafe2_02_Caneca_Coador G1_Dex3_Cafe2_03_Caneca_X"
declare -A ORIGEM=([G1_Dex3_Cafe2_01_Pegar_Caneca]=cafe2_01_pegar_caneca
                   [G1_Dex3_Cafe2_02_Caneca_Coador]=cafe2_02_caneca_no_coador
                   [G1_Dex3_Cafe2_03_Caneca_X]=cafe2_03_caneca_no_x)
bash "$REPO/instala_treino.sh" "$WLA"
ln -sf "$REPO/prometheus_cafe2.yaml" "$WLA/unifolm_wla/config/training/prometheus_cafe2.yaml"
ln -sf "$REPO/dados_prometheus_cafe2.yaml" "$WLA/unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_cafe2.yaml"
# (a ~/unifolm_data da Athena JÁ é um link para /data/mrwlker/unifolm_data: não precisa de outro link)
mkdir -p "$DEST" "$DESC"

echo "== 1/4 converte $(date +%T)"
for n in $NOMES; do
    if [ -f "$DEST/$n/meta/info.json" ] && grep -q left_pressure "$DEST/$n/meta/info.json"; then echo "   $n: já convertido"; continue; fi
    rm -rf "$DEST/$n"
    "$PY" "$REPO/converte_dataset_dex3_wla.py" "$BRUTO/${ORIGEM[$n]}" "$DEST/$n"
    test -f "$DEST/$n/videos/observation.images.head_depth/chunk-000/file-000.mp4" || { echo "sem head_depth em $n"; exit 1; }
done

echo "== 2/4 split $(date +%T)"
"$PY" - <<PYEOF
import json, os, random
desc = "$DESC/split.json"
if os.path.exists(desc):
    print("   já existe:", {k: v["val"] for k, v in json.load(open(desc)).items()})
else:
    s = {}
    for n in "$NOMES".split():
        eps = json.load(open(f"$DEST/{n}/meta/info.json"))["total_episodes"]
        val = sorted(random.Random(12).sample(range(eps), 5))
        s[n] = {"val": val, "excluidos": [], "treino": [e for e in range(eps) if e not in val]}
    json.dump(s, open(desc, "w"), indent=1)
    print("   validação:", {k: v["val"] for k, v in s.items()})
PYEOF

echo "== 3/4 cache da validação $(date +%T)"
cd "$WLA"
test -f "$DESC/val_cafe2.pt" || WLA_TATO=1 CUDA_VISIBLE_DEVICES="" "$PY" "$REPO/wla_v2.py" ./unifolm_wla/config/training/prometheus_cafe2.yaml

echo "== 4/4 treinos $(date +%T)"
COMUM="WLA_TATO=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=${WANDB_MODE:-disabled} NPROC=1 LOTE=4 ACUMULA=4 LEITORES=12 PASSOS=$PASSOS CONFIG=./unifolm_wla/config/training/prometheus_cafe2.yaml DADOS=./unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_cafe2.yaml"
ARGS="--trainer.v2.split $DESC/split.json --trainer.teste_curto 0"
# 13/11: só GPUs 0 e 1 (a 2 é de outros). v12a na que estiver LIVRE agora; o v12n espera a outra liberar (outro usuário
# pode estar nela) — se o v12a acabar antes, o v12n usa a GPU dele.
livre() { [ "$(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; }
GA=1; GN=0
livre 0 && ! livre 1 && { GA=0; GN=1; }
echo "   v12a na GPU $GA; v12n espera a GPU $GN (ou a $GA quando o v12a acabar)"
screen -ls | grep -q "\.treino_v12a" || screen -dmS treino_v12a bash -c "cd $WLA && env $COMUM GPU=$GA RUN_ID=prometheus_v12a TREINO_PY=treina_wla_v9.py bash treina_lora_prometheus_dex3.sh $ARGS > ~/treino_v12a.log 2>&1"
sleep 60
screen -ls | grep -q "\.treino_v12n" || screen -dmS treino_v12n bash -c "cd $WLA; G=''; while [ -z \"\$G\" ]; do
  u=\$(nvidia-smi -i $GN --query-gpu=memory.used --format=csv,noheader,nounits); [ \"\$u\" -lt 2000 ] && G=$GN
  [ -z \"\$G\" ] && ! screen -ls | grep -q '\.treino_v12a' && G=$GA
  [ -z \"\$G\" ] && { echo \"\$(date +%T) esperando GPU (GPU $GN com \$u MiB)\"; sleep 60; }
done; echo \"v12n na GPU \$G\"; env $COMUM GPU=\$G RUN_ID=prometheus_v12n TREINO_PY=$REPO/treina_wla_v12n.py bash treina_lora_prometheus_dex3.sh $ARGS --trainer.v2.lingua_contraste.prob 0 > ~/treino_v12n.log 2>&1"
screen -ls | grep treino_v12
echo "FIM prep $(date +%T) — logs: ~/treino_v12a.log ~/treino_v12n.log"
