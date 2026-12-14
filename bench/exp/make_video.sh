#!/usr/bin/env bash
# 한 설정을 영상용으로 다시 돌리고(실시간 30fps, overlay 저장) 결과 mp4를 만든다. 사용: bash exp/make_video.sh <설정 이름>
# 측정 배치와 동시에 돌리면 측정이 오염되므로 보드가 비었을 때만 쓴다. 결과: results/exp_video/<이름>/…, results/exp_video/<이름>.mp4
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
N=$1
systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- \
  choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 \
  $PY exp/expbench.py $($PY exp/matrix.py cmd $N) --name video_$N --out results/exp_video --dump-overlay --reps 1 2>&1 | grep -vE "deprecated|^$"
D=$(ls -dt results/exp_video/video_$N/rep* | head -1)
$PY exp/render.py $D results/exp_video/$N.mp4
