# demonstração do jeito 2 (tato, altura da mesa real, tronco) nas cozinhas 4 e 5: bash demo45.sh PASTA COTA [args]
cd ~/lw_cafe_teste; source ~/miniforge3/etc/profile.d/conda.sh; conda activate lw_benchhub; P=$1; C=$2; shift 2
export LW_JEITO=2 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 https_proxy=http://127.0.0.1:8898 http_proxy=http://127.0.0.1:8898 no_proxy=127.0.0.1,localhost OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $P; rm -f /dev/shm/lw_cafe/estado_*.json; k=0
for c in 4 5; do timeout 1500 python gera_dataset.py --headless --enable_cameras --kit_args=--/persistent/physics/numThreads=2 --pasta ~/lw_cafe_teste/$P --cozinha $c --mundo $k --mundos 1 --cota $C --conta_tudo --colados coador "$@" > $P/log$c.txt 2>&1 & k=$((k+1)); sleep 12; done; wait; echo "FIM45" >> $P/log5.txt
