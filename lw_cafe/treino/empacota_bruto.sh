cd /data/mrwlker/cafe_sim_v1/bruto/aprovados; O=/data/mrwlker/cafe_sim_v1/bruto_hf
for t in */; do t=${t%/}; for k in 1 2 3; do mkdir -p $O/cozinha_$k; f=$O/cozinha_$k/$t.tar; [ -e "$f" ] || { nice tar -cf "$f.parcial" --exclude=".*" "$t"/c0${k}_* && mv "$f.parcial" "$f"; }; done; done; echo EMPACOTOU
