#!/usr/bin/env bash
# yolo_lenet 파이프라인 vs 현재 앱(서가 OCR 제거 후) 비교 배치. 같은 영상을 30fps 실시간 흉내 / 전 프레임(제한 없음) 두 방식으로 측정.
# 8GB 공유 메모리 보드라서 모든 실행에 (1) 메모리 상한 (2) OOM 시 이 프로세스를 먼저 죽이도록 oom_score_adj=1000 을 건다.
# (2026-12-02 20:36 yolom@1280+LENet 실행 중 VS Code 서버가 OOM으로 죽어 세션이 끊긴 적이 있음)
# 실험마다 tj 52°C 이하로 식힌 뒤 시작. 측정 중에는 보드에서 다른 작업을 하지 말 것.
# 사용: nohup bash run_lenet.sh > results/run_lenet.log 2>&1 &
cd /home/jetson/cho/bench
L=/home/jetson/cho/bench/venv-lab
PY=$L/bin/python
YM="/home/jetson/cho/BarBeR_Models/Saved Models/yolom_640_0.pt"
PROD=/home/jetson/cho/barcode-reader/models/barcode-yolov8s.pt
run() {
  echo; echo "######## $(date +%H:%M:%S) $*"
  systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- \
    choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$@"
}

# --- 30fps 실시간 흉내 (영상 전체 145초) ---
run $PY realtime_decode.py "$YM" --pipeline lenet --imgsz 1280 --fps 30 --tag rt-lenet-m1280-30fps
run $PY realtime_decode.py $PROD --imgsz 960 --fps 30 --tag rt-prod-yolov8s960-30fps-noocr
# --- 제한 없음: 모든 프레임 처리 (읽는 능력 비교, 코드 목록 codes.json 저장) ---
run $PY realtime_decode.py engines/yolon_480_2.engine --imgsz 480 --fps 0 --tag rt-trt-n480-free-noocr
run $PY realtime_decode.py $PROD --imgsz 960 --fps 0 --tag rt-prod-yolov8s960-free-noocr
run $PY realtime_decode.py "$YM" --pipeline lenet --imgsz 1280 --fps 0 --tag rt-lenet-m1280-free
echo; echo "######## $(date +%H:%M:%S) 전체 완료"
