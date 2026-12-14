#!/usr/bin/env bash
# yolom 입력 크기 960 vs 1280 (LENet 없음, 나머지 yolo_lenet 설정 동일) 영상 전체 비교용 측정.
# 1280 기준값은 rt-nolenet-m1280-free(전 프레임) / rt-nolenet-m1280-30fps(30fps 흉내) 폴더에 이미 있음.
# 과전류 이벤트를 줄이려고 입력을 줄였을 때 읽는 코드 수가 유지되는지 확인하는 용도. 같은 안전장치(메모리 상한 + OOM 시 먼저 종료).
# 사용: nohup bash run_960.sh > results/run_960.log 2>&1 &
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
YM="/home/jetson/cho/BarBeR_Models/Saved Models/yolom_640_0.pt"
run() {
  echo; echo "######## $(date +%H:%M:%S) $*"
  systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- \
    choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$@"
}
run $PY realtime_decode.py "$YM" --pipeline lenet --no-lenet --imgsz 960 --fps 0 --tag rt-nolenet-m960-free
run $PY realtime_decode.py "$YM" --pipeline lenet --no-lenet --imgsz 960 --fps 30 --tag rt-nolenet-m960-30fps
echo; echo "######## $(date +%H:%M:%S) 전체 완료"
