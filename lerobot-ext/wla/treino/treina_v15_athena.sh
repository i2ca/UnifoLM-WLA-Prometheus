#!/bin/bash
# 02/12/2026 v15: v14@6000 + CAFE3 (mesa nova com pano branco). No robô o v14 pegava a caneca mas no "colocar no
# coador" parava em y −16 cm: aprendeu o coador do Cafe2 (y −19) e na mesa nova ele está em y −10.
# Mesma receita do v14 (frase do passo com variações, contraste de frase), partindo do v14@6000, dados do v13 + Cafe3
# (entrada própria, repete 2x por época). lr do v14, aquecimento 100, 2500 passos x lote 4 x acum 4 x 1 GPU,
# checkpoint a cada 500 (~11,9 s/passo -> ~8 h).
#   screen -dmS treino_v15 bash -c 'bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino/treina_v15_athena.sh > ~/treino_v15.log 2>&1'
# GPU: G=1 pede a GPU 1; se estiver ocupada (outro usuário) usa a 0.
set -e
REPO=$HOME/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino
WLA=$HOME/DEV/unifolm-wla-lora
PY=$HOME/miniconda3/envs/unifolm-wla/bin/python
BRUTO=/data/mrwlker/datasets_prometheus
DEST=/data/mrwlker/unifolm_data/Prometheus_G1_Dex3_Cafe3
DESC=/data/mrwlker/wla_v15
declare -A ORIGEM=([G1_Dex3_Cafe3_01_Pegar_Caneca]=cafe3_01_pegar_caneca
                   [G1_Dex3_Cafe3_02_Caneca_Coador]=cafe3_02_caneca_no_coador)
echo "começa $(date +%T)"
ln -sf "$REPO/prometheus_v15.yaml" "$WLA/unifolm_wla/config/training/prometheus_v15.yaml"
ln -sf "$REPO/dados_prometheus_v15.yaml" "$WLA/unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_v15.yaml"
mkdir -p "$DEST" "$DESC"

echo "== 1/3 converte $(date +%T)"
for n in "${!ORIGEM[@]}"; do
    if [ -f "$DEST/$n/meta/info.json" ] && grep -q left_pressure "$DEST/$n/meta/info.json"; then echo "   $n: já convertido"; continue; fi
    rm -rf "$DEST/$n"
    "$PY" "$REPO/converte_dataset_dex3_wla.py" "$BRUTO/${ORIGEM[$n]}" "$DEST/$n"
    test -f "$DEST/$n/videos/observation.images.head_depth/chunk-000/file-000.mp4" || { echo "sem head_depth em $n"; exit 1; }
done

echo "== 2/3 split (o do v13 + 4 eps de validação por pasta do Cafe3) $(date +%T)"
"$PY" - <<PYEOF
import json, os, random
desc = "$DESC/split.json"
if os.path.exists(desc):
    print("   já existe")
else:
    s = json.load(open("/data/mrwlker/wla_v13/split.json"))
    for n in ["G1_Dex3_Cafe3_01_Pegar_Caneca", "G1_Dex3_Cafe3_02_Caneca_Coador"]:
        eps = json.load(open(f"$DEST/{n}/meta/info.json"))["total_episodes"]
        val = sorted(random.Random(15).sample(range(eps), 4))
        s[n] = {"val": val, "excluidos": [], "treino": [e for e in range(eps) if e not in val]}
        print("  ", n, "validação", val)
    json.dump(s, open(desc, "w"), indent=1)
PYEOF

G=${G:-1}
livre() { [ "$(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; }
livre $G || { echo "GPU $G ocupada, vou na 0"; G=0; }
echo "== 3/3 treino na GPU $G $(date +%T)"
cd "$WLA" && env WLA_TATO=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
  GPU=$G NPROC=1 LOTE=4 ACUMULA=4 LEITORES=12 PASSOS=${PASSOS:-2500} \
  CONFIG=./unifolm_wla/config/training/prometheus_v15.yaml \
  DADOS=./unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_v15.yaml \
  RUN_ID=prometheus_v15 TREINO_PY=$REPO/treina_wla_v13.py \
  bash treina_lora_prometheus_dex3.sh --trainer.v2.split $DESC/split.json --trainer.teste_curto 0 \
    --trainer.partir_de playground/Checkpoints/prometheus_v14/checkpoints/steps_6000_model.safetensors \
    --trainer.partir_de_com_lora true --trainer.num_warmup_steps 100
echo "FIM $(date +%T)"
