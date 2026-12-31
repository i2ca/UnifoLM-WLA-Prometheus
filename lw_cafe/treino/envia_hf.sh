# envia o dataset simulado do café para a LCAD-UFES (repositórios privados já criados). Pode parar e religar.
H=~/miniconda3/envs/unifolm-wla/bin/hf; B=LCAD-UFES/prometheus-g1-dex3-sim-cafe; D=/data/mrwlker
until [ -s ~/.cache/huggingface/token ]; do sleep 5; done; echo "$(date +%T) login ok"
envia(){ for i in 1 2 3 4; do nice $H upload "$@" --repo-type dataset && { echo "$(date +%T) OK $1"; return; }; echo "tentativa $i falhou: $1"; sleep 15; done; echo "FALHA $1"; }
for k in 1 2 3; do envia $B-kitchen$k-wla $D/cafe_sim_v1/split_c$k.json split.json; envia $B-kitchen$k-wla $D/unifolm_data/Prometheus_Sim_Cafe_C$k . ; done
envia $B $D/cafe_sim_v1/bruto_hf . ; echo "FIM $(date +%T)"
