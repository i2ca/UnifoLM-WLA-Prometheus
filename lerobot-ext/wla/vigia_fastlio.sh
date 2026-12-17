#!/bin/bash
# 09/11: VIGIA do FAST-LIO. Quando o robô reinicia, o relógio e o fluxo do lidar recomeçam e o FAST-LIO fica parado
# (o mapa da sala para de integrar). Se o lidar chega (5558) mas o mapa da sala diz "FAST-LIO parado" por 15 s,
# reinicia a screen "fastlio". Roda na screen "vigia_lio".  Log: ~/vigia_fastlio.log
ROBO=${ROBO:-192.168.123.164}
parado=0
while true; do
    lio=$(curl -s -m 2 localhost:8605/sala_pose.json | python3 -c "import json,sys;print(json.load(sys.stdin).get('lio_vivo'))" 2>/dev/null)
    if [ "$lio" = "False" ]; then
        lidar=$(timeout 4 ~/nvblox_teste/env/bin/python -c "
import zmq
s=zmq.Context().socket(zmq.SUB);s.setsockopt_string(zmq.SUBSCRIBE,'');s.setsockopt(zmq.RCVTIMEO,2500);s.connect('tcp://$ROBO:5558')
try: s.recv_multipart(); print('ok')
except zmq.Again: print('mudo')" 2>/dev/null)
        if [ "$lidar" = "ok" ]; then parado=$((parado + 5)); else parado=0; fi
    else
        parado=0
    fi
    if [ $parado -ge 15 ]; then
        echo "$(date +%T) FAST-LIO parado com o lidar chegando: reiniciando" | tee -a ~/vigia_fastlio.log
        screen -S fastlio -X quit; sleep 2
        screen -dmS fastlio bash -c "source /opt/ros/noetic/setup.bash; source ~/slam_lio/devel/setup.bash; export ROS_IP=192.168.123.165 ROS_MASTER_URI=http://192.168.123.165:11311 PATH=\$HOME/.local/bin:\$PATH; roslaunch g1_lio_ponte fast_lio_g1.launch 2>&1 | tee ~/fastlio_run.log"
        parado=-30   # dá tempo de subir
    fi
    sleep 5
done
