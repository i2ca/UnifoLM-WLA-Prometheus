#!/bin/bash
# 28/12/2026 v16: v15@2500 + CAFE3_03 PEGAR A CHALEIRA pela alça (30 eps, 09/12; ep 3 fecha-abre-fecha -> excluído).
# Mesma receita do v14/v15 (frase do passo com variações, contraste de frase), dados do v15 + chaleira (na mesma pasta
# Prometheus_G1_Dex3_Cafe3). lr do v14, aquecimento 100, 2500 passos x lote 4 x acum 4 x 1 GPU, checkpoint a cada 500
# (v15 mediu ~11,7 s/passo -> ~8 h). GPUs 0 e 2 da Athena estavam com outros usuários (mbpereira, arthur): só a 1.
#   screen -dmS wla_v16 bash -c 'bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino/treina_v16_athena.sh > ~/treino_v16.log 2>&1; exec bash'
set -e
REPO=$HOME/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino
WLA=$HOME/DEV/unifolm-wla-lora
PY=$HOME/miniconda3/envs/unifolm-wla/bin/python
BRUTO=/data/mrwlker/datasets_prometheus
DEST=/data/mrwlker/unifolm_data/Prometheus_G1_Dex3_Cafe3
DESC=/data/mrwlker/wla_v16
N3=G1_Dex3_Cafe3_03_Pegar_Chaleira
echo "começa $(date +%T)"
ln -sf "$REPO/prometheus_v16.yaml" "$WLA/unifolm_wla/config/training/prometheus_v16.yaml"
ln -sf "$REPO/dados_prometheus_v16.yaml" "$WLA/unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_v16.yaml"
mkdir -p "$DEST" "$DESC"

echo "== 1/3 converte $N3 $(date +%T)"
if [ -f "$DEST/$N3/meta/info.json" ] && grep -q left_pressure "$DEST/$N3/meta/info.json"; then echo "   já convertido"; else
    rm -rf "$DEST/$N3"
    "$PY" "$REPO/converte_dataset_dex3_wla.py" "$BRUTO/cafe3_03_pegar_chaleira" "$DEST/$N3"
    test -f "$DEST/$N3/videos/observation.images.head_depth/chunk-000/file-000.mp4" || { echo "sem head_depth"; exit 1; }
fi

echo "== 2/3 split (o do v15 + 4 eps de validação da chaleira; ep 3 excluído) $(date +%T)"
"$PY" - <<PYEOF
import json, os, random
desc = "$DESC/split.json"
if os.path.exists(desc):
    print("   já existe")
else:
    s = json.load(open("/data/mrwlker/wla_v15/split.json"))
    n = "$N3"
    eps = json.load(open(f"$DEST/{n}/meta/info.json"))["total_episodes"]
    exc = [3]
    val = sorted(random.Random(16).sample([e for e in range(eps) if e not in exc], 4))
    s[n] = {"val": val, "excluidos": exc, "treino": [e for e in range(eps) if e not in val + exc]}
    print("  ", n, eps, "eps, validação", val, "excluídos", exc)
    json.dump(s, open(desc, "w"), indent=1)
PYEOF

G=${G:-1}
echo "== 3/3 treino na GPU $G $(date +%T)"
cd "$WLA" && env WLA_TATO=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
  GPU=$G NPROC=1 LOTE=4 ACUMULA=4 LEITORES=12 PASSOS=${PASSOS:-2500} \
  CONFIG=./unifolm_wla/config/training/prometheus_v16.yaml \
  DADOS=./unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_v16.yaml \
  RUN_ID=prometheus_v16 TREINO_PY=$REPO/treina_wla_v13.py \
  bash treina_lora_prometheus_dex3.sh --trainer.v2.split $DESC/split.json --trainer.teste_curto 0 \
    --trainer.partir_de playground/Checkpoints/prometheus_v15/checkpoints/steps_2500_model.safetensors \
    --trainer.partir_de_com_lora true --trainer.num_warmup_steps 100
echo "FIM $(date +%T)"
