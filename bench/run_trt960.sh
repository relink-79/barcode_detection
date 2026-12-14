#!/usr/bin/env bash
# yolom(LENet 없음, 나머지 yolo_lenet 설정 동일)을 TensorRT 엔진(입력 960)으로 돌린 측정. FP16과 FP32 둘 다 만든다:
# FP16은 TensorRT에서 보통 쓰는 설정, FP32는 PyTorch FP32@960 결과(rt-nolenet-m960-*)와 "엔진만" 다르게 비교하기 위한 대조군.
# 엔진 변환과 측정 모두 같은 안전장치(메모리 상한 + OOM 시 이 프로세스 먼저 종료). 사용: nohup bash run_trt960.sh > results/run_trt960.log 2>&1 &
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
run() {
  echo; echo "######## $(date +%H:%M:%S) $*"
  systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- \
    choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$@"
}
for prec in fp16 fp32; do
  [ -f engines/yolom_960_$prec.engine ] || run $PY export_yolom_trt.py --prec $prec 2>&1 | grep -vE "deprecated|^$"
done
for prec in fp16 fp32; do
  E=engines/yolom_960_$prec.engine
  [ -f $E ] || { echo "엔진 없음, 건너뜀: $E"; continue; }
  run $PY realtime_decode.py $E --pipeline lenet --no-lenet --imgsz 960 --fps 0  --tag rt-trt-m960-$prec-free
  run $PY realtime_decode.py $E --pipeline lenet --no-lenet --imgsz 960 --fps 30 --tag rt-trt-m960-$prec-30fps
done
echo; echo "######## $(date +%H:%M:%S) 전체 완료"
