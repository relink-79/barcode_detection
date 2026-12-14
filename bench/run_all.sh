#!/bin/bash
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
# 구성별 지속 부하 측정을 순차 실행한다 (각 실험 전에 sustained.py가 tj를 식힌 뒤 시작).
# 측정 중에는 이 보드에서 다른 작업을 하지 말 것 (온도·전력이 오염된다).
set -u
cd "$(dirname "$0")"
MAIN=/home/jetson/cho/barcode-reader/.venv/bin/python
LAB=$PWD/venv-lab/bin/python
LABLIB=$PWD/venv-lab/lib/python3.12/site-packages/nvidia/cu13/lib
B="/home/jetson/cho/BarBeR_Models/Saved Models"
D=${DURATION:-300}
mkdir -p results

run() {  # run <tag> <python> <sustained.py 인자...>
  tag=$1; py=$2; shift 2
  echo "=== $tag  $(date +%T)"
  "$py" sustained.py "$@" --duration "$D" --tag "$tag" > "results/$tag.log" 2>&1
  grep -E "^(모델|tj|전력|처음|  |GPU 상한|쓰로틀링|속도 저하|결과 폴더)|Traceback|Error" "results/$tag.log" | grep -v WARNING
}

run pt-fp16-n480        "$MAIN" engines/yolon_480_2.pt                       --imgsz 480
run trt-fp16-n480       "$MAIN" engines/yolon_480_2.engine                   --imgsz 480
LD_LIBRARY_PATH=$LABLIB \
run ort-cuda-fp16-n480  "$LAB"  engines/yolon_480_2.fp16.onnx                --imgsz 480
run et-xnnpack-n480     "$LAB"  engines/yolon_480_2_executorch_model         --imgsz 480 --device cpu
run pt-fp16-m640-heavy  "$MAIN" "$B/yolom_640_2.pt"                          --imgsz 640
echo "=== 전체 완료 $(date +%T)"
