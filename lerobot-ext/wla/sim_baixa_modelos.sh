#!/bin/bash
# 17/12/2026 — baixa os modelos para o clone do unifolm-wla (UNIFOLM_WLA, padrão ~/DEV/unifolm-wla):
#   WLA base (Unitree, público) + WLA v15@2500 do Prometheus (privado) e, com ER1=1, o ER-1 base + adaptador v3.
# Os repositórios Mrwlker/* são PRIVADOS: antes, `huggingface-cli login` com o token de leitura que o Miguel passar.
set -e
W="${UNIFOLM_WLA:-$HOME/DEV/unifolm-wla}"; cd "$W"
HF="${HF_CLI:-huggingface-cli}"
$HF download unitreerobotics/UnifoLM-WLA-1.0-Base --local-dir playground/Pretrained_models/UnifoLM-WLA-1.0-Base
$HF download Mrwlker/prometheus-wla-v15 --local-dir playground/Checkpoints/prometheus_v15
if [ "${ER1:-0}" = "1" ]; then
  $HF download unitreerobotics/UnifoLM-ER-1 --local-dir playground/Pretrained_models/UnifoLM-ER-1
  $HF download Mrwlker/prometheus-er1-lora-v3 --local-dir playground/Checkpoints/er1_lora_v3/adaptador_ep2
fi
du -sh playground/Pretrained_models/* playground/Checkpoints/*
