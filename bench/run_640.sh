#!/usr/bin/env bash
# yolom 입력 크기 640 (LENet 없음, 나머지 yolo_lenet 설정 동일) 영상 전체 측정. 1280/960 결과와 같은 조건으로 비교용.
# 사용: nohup bash run_640.sh > results/run_640.log 2>&1 &
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
YM="/home/jetson/cho/BarBeR_Models/Saved Models/yolom_640_0.pt"
run() {
  echo; echo "######## $(date +%H:%M:%S) $*"
  systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- \
    choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$@"
}
run $PY realtime_decode.py "$YM" --pipeline lenet --no-lenet --imgsz 640 --fps 0 --tag rt-nolenet-m640-free
run $PY realtime_decode.py "$YM" --pipeline lenet --no-lenet --imgsz 640 --fps 30 --tag rt-nolenet-m640-30fps
echo; echo "######## $(date +%H:%M:%S) 전체 완료"
