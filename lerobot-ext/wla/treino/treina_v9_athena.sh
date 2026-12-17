#!/bin/bash
# TREINO V9 na Athena (04/11): o TATO da Dex3 no estado (tato_v9.py), com os dois datasets com pressão — rode DENTRO
# de uma screen:
#   screen -S treino_v9
#   bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino/treina_v9_athena.sh              # prepara + TESTE de 200 passos
#   CURTO=0 bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino/treina_v9_athena.sh      # treino longo
# Cada etapa pula o que já está pronto: converte (converte_dataset_dex3_wla.py) -> profundidade da ZED
# (profundidade_v7.py) -> split (3 eps de validação por dataset) -> cache da validação (wla_v2.py) -> treino.
set -e
REPO=$HOME/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino
WLA=${UNIFOLM_WLA:-$HOME/DEV/unifolm-wla-lora}
PY=${PY:-$HOME/miniconda3/envs/unifolm-wla/bin/python}
BRUTO=/data/mrwlker/datasets_prometheus
BASE=/home/mrwlker/unifolm_data/Prometheus_G1_Dex3_Tato   # convertidos (sem profundidade)
V9=/data/mrwlker/unifolm_data/Prometheus_G1_Dex3_V9       # + head_depth
DESC=/data/mrwlker/wla_v9/descricao
RUN_ID=${RUN_ID:-prometheus_v9}
CURTO=${CURTO:-200}
NOMES="G1_Dex3_Pegar_Copo_Tato G1_Dex3_Ligar_Chaleira"
declare -A ORIGEM=([G1_Dex3_Pegar_Copo_Tato]=cafe_pegar_copo_pressao_13pos
                   [G1_Dex3_Ligar_Chaleira]=cafe_ligar_chaleira_v3_sem_tomada_25ep)
bash "$REPO/instala_treino.sh" "$WLA"
mkdir -p "$BASE" "$DESC" /data/mrwlker/wla_v9

echo "== 1/5 converte"
for n in $NOMES; do
    if [ -f "$BASE/$n/meta/info.json" ] && grep -q left_pressure "$BASE/$n/meta/info.json"; then echo "   $n: já convertido"; continue; fi
    rm -rf "$BASE/$n"
    "$PY" "$REPO/converte_dataset_dex3_wla.py" "$BRUTO/${ORIGEM[$n]}" "$BASE/$n"
done

echo "== 2/5 profundidade (GPU ${GPU_PROF:-0})"
falta=""
for n in $NOMES; do
    test -f "$V9/$n/videos/observation.images.head_depth/chunk-000/file-000.mp4" || falta="$falta $n"
done
if [ -n "$falta" ]; then
    (cd "$WLA" && CUDA_VISIBLE_DEVICES=${GPU_PROF:-0} "$PY" "$REPO/profundidade_v7.py" --base "$BASE" --destino "$V9" \
        --tmp /data/mrwlker/wla_v9/profundidade_tmp --datasets $falta --cpus ${CPUS_PROF:-24})
else
    echo "   já feita"
fi
ln -sfn "$V9" /home/mrwlker/unifolm_data/Prometheus_G1_Dex3_V9

echo "== 3/5 split"
"$PY" - <<PYEOF
import json, os, random
desc = "$DESC/split.json"
if os.path.exists(desc):
    print("   já existe:", {k: v["val"] for k, v in json.load(open(desc)).items()})
else:
    s = {}
    for n in "$NOMES".split():
        eps = json.load(open(f"$V9/{n}/meta/info.json"))["total_episodes"]
        val = sorted(random.Random(9).sample(range(eps), 3))
        s[n] = {"val": val, "excluidos": [], "treino": [e for e in range(eps) if e not in val]}
    json.dump(s, open(desc, "w"), indent=1)
    print("   validação:", {k: v["val"] for k, v in s.items()})
PYEOF

echo "== 4/5 cache da validação"
cd "$WLA"
test -f /data/mrwlker/wla_v9/val_v9.pt || WLA_TATO=1 CUDA_VISIBLE_DEVICES="" "$PY" "$REPO/wla_v2.py" ./unifolm_wla/config/training/prometheus_v9.yaml

echo "== 5/5 treino (GPU ${GPU:-0,1})"
export WLA_TATO=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=${WANDB_MODE:-online} WANDB_LOG_MODEL=false WANDB_DISABLE_CODE=true WANDB_DISABLE_GIT=true
GPU=${GPU:-0,1} NPROC=${NPROC:-2} LOTE=${LOTE:-4} ACUMULA=${ACUMULA:-2} LEITORES=${LEITORES:-16} PASSOS=${PASSOS:-8000} \
RUN_ID=$RUN_ID TREINO_PY=treina_wla_v9.py CONFIG=./unifolm_wla/config/training/prometheus_v9.yaml \
DADOS=./unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_v9.yaml \
    bash treina_lora_prometheus_dex3.sh --trainer.v2.split "$DESC/split.json" --trainer.teste_curto "$CURTO" "$@"
