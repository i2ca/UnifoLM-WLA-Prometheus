#!/bin/bash
# monta_chat.sh VIDEO FALAS.json SAIDA.mp4 [INICIO_s] [VELOCIDADE]: câmera de fora grande, cabeça e profundidade ao lado, falas do Claude em legenda (roda na lcad232)
V=$1; F=$2; O=$3; I=${4:-0}; X=${5:-2}; L=$(mktemp --suffix=.srt)
python3 - "$F" $I $X > $L <<'P'
import json,sys
F=json.load(open(sys.argv[1])); i,x=float(sys.argv[2]),float(sys.argv[3]); h=lambda t:"%02d:%02d:%02d,%03d"%(t//3600,t//60%60,t%60,t*1000%1000)
F=[(max(0,(f["t"]-i)/x),f["texto"]) for f in F if f["t"]>=i-1]
for n,(t,s) in enumerate(F): print(n+1,h(t)+" --> "+h(min(t+5,F[n+1][0]-.05 if n+1<len(F) else t+5)),s,"",sep="\n")
P
ffmpeg -v error -y -ss $I ${FIM:+-to $FIM} -i "$V" -filter_complex "[0:v]setpts=PTS/$X,split=3[a][b][c];[a]crop=640:360:0:720,scale=960:540:flags=lanczos[fora];[b]crop=640:360:0:0,scale=480:270[cab];[c]crop=640:360:0:360,scale=480:270[pr];[cab][pr]vstack[d];[fora][d]hstack,pad=1440:630:0:0:0x16181b,drawtext=text='${X}x':x=16:y=14:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=6,subtitles=$L:original_size=1440x630:force_style='FontSize=30,MarginV=26,Outline=0,Shadow=0,PlayResX=1440,PlayResY=630'" -r 30 -c:v libx264 -crf 21 -preset veryfast -pix_fmt yuv420p -movflags +faststart "$O"; rm -f $L
