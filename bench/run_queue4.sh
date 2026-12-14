#!/usr/bin/env bash
# 대기열 4: RT-DETR TensorRT 엔진 재시도 (ultralytics 경로는 960 에서 두 번 메모리 부족으로 종료됨: rc=137).
# PyTorch/ultralytics 프로세스 없이 trtexec 로 기존 ONNX 에서 직접 빌드하고(메모리 절약), 최적화 수준을 낮추고 workspace 를 줄인다.
# 960 이 실패하면 640 으로 한 번 더. 측정은 mem_probe.py (ultralytics 가 열 수 있게 wrap_trt_meta.py 로 머리를 붙임).
# run_queue5.sh(조합 실험 nd7)가 끝난 뒤에 시작한다. 사용: nohup bash run_queue4.sh > results/run_queue4.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
B="/home/jetson/cho/BarBeR_Models/Saved Models"
LOG=results/engines
TRTEXEC=/usr/src/tensorrt/bin/trtexec
log() { echo; echo "######## $(date +%H:%M:%S) $*"; }
run() { systemd-run --user --scope --quiet -p MemoryMax=${CAP:-5500M} -p MemorySwapMax=0 -- choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$@"; }

build() {  # $1=imgsz  → engines/rtdetr_640_0_$1_fp16.engine (ultralytics 머리 포함)
  local SZ=$1 RAW=engines/rtdetr_640_0_$1_trtexec.raw.engine OUT=engines/rtdetr_640_0_$1_fp16.engine
  [ -e $OUT ] && return 0
  [ -e engines/rtdetr_640_0_$SZ.onnx ] || run $PY export_formats.py "$B/rtdetr_640_0.pt" --imgsz $SZ --fmt onnx > $LOG/export-onnx-rtdetr-$SZ.log 2>&1
  log "trtexec 빌드 RT-DETR @$SZ (최적화 수준 1, workspace 512MiB, 메모리 상한 ${CAP:-5500M})"
  run $TRTEXEC --onnx=engines/rtdetr_640_0_$SZ.onnx --fp16 --builderOptimizationLevel=1 --memPoolSize=workspace:512 \
      --skipInference --saveEngine=$RAW > $LOG/trtexec-rtdetr-$SZ.log 2>&1
  echo "trtexec rc=$?  엔진: $([ -e $RAW ] && echo 있음 || echo 없음)"
  [ -e $RAW ] || return 1
  run $PY wrap_trt_meta.py $RAW "$B/rtdetr_640_0.pt" --imgsz $SZ --out $OUT 2>&1 | grep -E "생성|Error"
}

log "run_queue5.sh 종료 대기"
while pgrep -f "run_queue5.sh" > /dev/null; do sleep 30; done

for SZ in 960 640; do
  if build $SZ; then
    log "RT-DETR TensorRT 측정 @$SZ"
    run $PY mem_probe.py engines/rtdetr_640_0_${SZ}_fp16.engine --imgsz $SZ --frames 100 --tag eng --backend trt > $LOG/probe-trt-rtdetr-trtexec-$SZ.log 2>&1
    grep -E "^(모델 |모델 때문|전체 증가|속도|→)|Error" $LOG/probe-trt-rtdetr-trtexec-$SZ.log | cut -c1-180
    break
  fi
done
log "대기열 4 완료"
