#!/usr/bin/env bash
# 디코딩 포함 실시간 측정 배치: 영상을 30fps로 흘려보내며 운영 코드(YOLO + ZXing + 서가 OCR)를 그대로 돌린다.
# 마지막에 '제한 없음'(전 프레임) 모드를 한 번 돌려, 30fps 고정 때 건너뛴 프레임이 읽기 성과에 주는 영향을 비교한다.
# 실험마다 tj 52°C 이하로 식힌 뒤 시작. 측정 중에는 보드에서 다른 작업을 하지 말 것.
# 사용: bash run_decode.sh   (요약: results/rt-*/summary.txt, 로그: results/run_decode.log)
cd /home/jetson/cho/bench
L=/home/jetson/cho/bench/venv-lab
PY=$L/bin/python
export YOLO_AUTOINSTALL=False
run() { echo; echo "######## $(date +%H:%M:%S) $*"; "$@"; }

run $PY realtime_decode.py engines/yolon_480_2.engine --imgsz 480 --fps 30 --tag rt-trt-n480-30fps
run $PY realtime_decode.py /home/jetson/cho/barcode-reader/models/barcode-yolov8s.pt --imgsz 960 --fps 30 --tag rt-prod-yolov8s960-30fps
run $PY realtime_decode.py engines/yolon_480_2.pt --imgsz 480 --fps 30 --tag rt-pt-n480-30fps
LD_LIBRARY_PATH=$L/lib/python3.12/site-packages/nvidia/cu13/lib \
  run $PY realtime_decode.py engines/yolon_480_2.fp16.onnx --imgsz 480 --fps 30 --tag rt-ort-n480-30fps
run $PY realtime_decode.py engines/yolon_480_2_executorch_model --imgsz 480 --fps 30 --device cpu --tag rt-et-xnnpack-n480-30fps
# 제한 없음(전 프레임, 건너뜀 없음) — 같은 TensorRT 모델
run $PY realtime_decode.py engines/yolon_480_2.engine --imgsz 480 --fps 0 --tag rt-trt-n480-free
echo; echo "######## $(date +%H:%M:%S) 전체 완료"
