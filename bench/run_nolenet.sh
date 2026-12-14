#!/usr/bin/env bash
# yolo_lenet 파이프라인에서 LENet(복원 + 그 뒤 재해독)만 뺀 구성 측정. 나머지(yolom@1280 FP32, 크롭 여백 20px, 7변형 해독)는 그대로.
# run_lenet.sh와 같은 안전장치(메모리 상한 + OOM 시 이 프로세스 우선 종료). 실험마다 tj 52°C 이하로 식힌 뒤 시작.
# 사용: nohup bash run_nolenet.sh > results/run_nolenet.log 2>&1 &
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
YM="/home/jetson/cho/BarBeR_Models/Saved Models/yolom_640_0.pt"
run() {
  echo; echo "######## $(date +%H:%M:%S) $*"
  systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- \
    choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$@"
}
run $PY realtime_decode.py "$YM" --pipeline lenet --no-lenet --imgsz 1280 --fps 30 --tag rt-nolenet-m1280-30fps
run $PY realtime_decode.py "$YM" --pipeline lenet --no-lenet --imgsz 1280 --fps 0 --tag rt-nolenet-m1280-free
echo; echo "######## $(date +%H:%M:%S) 전체 완료"
