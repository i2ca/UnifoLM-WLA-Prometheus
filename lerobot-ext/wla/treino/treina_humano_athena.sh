#!/bin/bash
# v12h na Athena (13/11/2026): o WLA aprende com a DEMONSTRAÇÃO HUMANA do óculos? GPU 2, curto (1500 passos).
#   screen -dmS humano_prep bash -c 'bash ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino/treina_humano_athena.sh > ~/humano_prep.log 2>&1'
set -e
REPO=$HOME/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/treino
WLA=${UNIFOLM_WLA:-$HOME/DEV/unifolm-wla-lora}
PY=${PY:-$HOME/miniconda3/envs/unifolm-wla/bin/python}
BRUTO=/data/mrwlker/datasets_prometheus/humano_ar_v1
DEST=/data/mrwlker/unifolm_data/Prometheus_G1_Dex3_Humano
DESC=/data/mrwlker/wla_humano
N=G1_Dex3_Humano_AR
bash "$REPO/instala_treino.sh" "$WLA" >/dev/null
ln -sf "$REPO/prometheus_humano.yaml" "$WLA/unifolm_wla/config/training/prometheus_humano.yaml"
ln -sf "$REPO/dados_prometheus_humano.yaml" "$WLA/unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_humano.yaml"
mkdir -p "$DEST" "$DESC"
echo "== converte $(date +%T)"
rm -rf "$DEST/$N"; "$PY" "$REPO/converte_dataset_dex3_wla.py" "$BRUTO" "$DEST/$N"
echo "== split (validação = episódios da gravação de 30 s, 181014) $(date +%T)"
rm -f "$DESC/split.json" "$DESC/val_humano.pt"
"$PY" - <<PYEOF
import json
o = json.load(open("$BRUTO/meta/origem_humana.json"))["episodios"]
val = [i for i, e in enumerate(o) if e[0].endswith("181014")]
json.dump({"$N": {"val": val, "excluidos": [], "treino": [i for i in range(len(o)) if i not in val]}}, open("$DESC/split.json", "w"))
print("   treino", len(o) - len(val), "episódios | validação", val)
PYEOF
echo "== cache da validação $(date +%T)"
cd "$WLA"
WLA_TATO=1 CUDA_VISIBLE_DEVICES="" "$PY" "$REPO/wla_v2.py" ./unifolm_wla/config/training/prometheus_humano.yaml
echo "== treino v12h GPU 2 $(date +%T)"
env WLA_TATO=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled NPROC=1 LOTE=4 ACUMULA=4 LEITORES=8 \
  PASSOS=1500 CONFIG=./unifolm_wla/config/training/prometheus_humano.yaml \
  DADOS=./unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_humano.yaml GPU=2 RUN_ID=prometheus_v12h \
  TREINO_PY=treina_wla_v9.py bash treina_lora_prometheus_dex3.sh --trainer.v2.split "$DESC/split.json" --trainer.teste_curto 0
echo "FIM $(date +%T)"
