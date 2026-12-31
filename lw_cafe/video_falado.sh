#!/bin/bash
# [FINAL="última fala"] video_falado.sh SAIDA.mp4 INICIO_s FIM_s [VELOCIDADE] ["PEDIDO"]: vídeo do último teste do cafe_claude.sh com legenda e VOZ. Roda no notebook: monta na lcad232, voz do Kokoro na Athena (o som não acelera; fala que não cabe espera a anterior acabar).
set -e; cd "$(dirname "$0")"; O=$(realpath -m "$1"); I=$2; F=$3; X=${4:-2}; P=${5:-Bom dia! Faça um café completo para mim, por favor.}; S=mrwlker@10.9.8.232; A=mrwlker@10.9.8.252; D=$(mktemp -d); export D I F X P
scp -q $S:lw_cafe_teste/teste_chat/ultimo/falas.json $D/ 2>/dev/null
python3 - <<'Y'
import json,os
D,I,F,X,P=os.environ["D"],float(os.environ["I"]),float(os.environ["F"]),float(os.environ["X"]),os.environ["P"]
L=[{"t":I,"texto":P,"v":"pm_alex"}]+[{**f,"v":"pm_alex"} for f in json.load(open(D+"/falas.json")) if I<=f["t"]<=F+2]
if os.environ.get("FINAL"): L.append({"t":F-3,"texto":os.environ["FINAL"],"v":"pm_alex"})      # a última fala é texto do chat, não vem no falas.json
json.dump(L,open(D+"/l.json","w"),ensure_ascii=False); open(D+"/falas.txt","w").write("\n".join(f["v"]+"|"+" ".join(f["texto"].split()) for f in L)+"\n"); print(len(L),"falas")
Y
R=voz_cafe/$(date +%m%d-%H%M%S); ssh $A "mkdir -p $R" 2>/dev/null; scp -q vozes_kokoro.py $D/falas.txt $A:$R/ 2>/dev/null
ssh $A "cd $R && HF_HUB_CACHE=/data/huggingface-models/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 ~/miniconda3/envs/dublagem/bin/python vozes_kokoro.py . pm_alex >voz.log 2>&1 || { tail -3 voz.log; exit 1; }"; scp -q "$A:$R/voz_*.wav" $D/ 2>/dev/null
ffmpeg -v error -y -i $D/voz_00.wav -af "asetrate=24000*1.25,atempo=0.8,aresample=24000" -c:a pcm_s16le -bitexact $D/p.wav && mv $D/p.wav $D/voz_00.wav      # a pessoa: mesma voz, mais aguda (só a pm_alex está salva na Athena)
python3 - <<'Y'
import json,os,wave,array
D,I,X=os.environ["D"],float(os.environ["I"]),float(os.environ["X"]); L=json.load(open(D+"/l.json")); fim=0; B=array.array("h")
for n,f in enumerate(L):
    w=wave.open(f"{D}/voz_{n:02d}.wav"); a=array.array("h",w.readframes(w.getnframes())); t=max((f["t"]-I)/X,fim); k=int(t*24000); B.extend([0]*(k-len(B))); B.extend(a); fim=t+len(a)/24000+.3; f["t"]=I+t*X      # legenda junto com a voz
w=wave.open(D+"/som.wav","wb"); w.setparams((1,2,24000,0,"NONE","")); w.writeframes(B.tobytes()); json.dump(L,open(D+"/f.json","w"),ensure_ascii=False); print("som",round(fim,1),"s")
Y
scp -q monta_chat.sh $D/f.json $S:lw_cafe_teste/teste_chat/ 2>/dev/null; ssh $S "cd lw_cafe_teste/teste_chat && V=\$(find -L ultimo -name video.mp4 -not -path '*andamento*' -printf '%T@ %p\\n' | sort -n | tail -1 | cut -d' ' -f2-) && FIM=$F bash monta_chat.sh \"\$V\" f.json mudo.mp4 $I $X" 2>/dev/null; scp -q $S:lw_cafe_teste/teste_chat/mudo.mp4 $D/ 2>/dev/null
ffmpeg -v error -y -i $D/mudo.mp4 -i $D/som.wav -filter_complex "[0:v]tpad=stop_mode=clone:stop_duration=4[v];[1:a]loudnorm=I=-16:TP=-1.5,apad[a]" -map "[v]" -map "[a]" -shortest -c:v libx264 -crf 22 -preset veryfast -pix_fmt yuv420p -c:a aac -b:a 128k -movflags +faststart "$O"; echo "PRONTO $O  (partes em $D)"
