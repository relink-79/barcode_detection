#!/usr/bin/env bash
# 대기열 9: 다른 세션(SlotMap)의 run_queue_slot.sh 가 02:52 에 보드를 쓰기 시작했다(실시간 30fps 측정 수 시간) → 그것이 끝날 때까지 기다린 뒤 시작한다.
#   (같은 보드에서 겹쳐 돌면 서로의 측정이 오염된다. nd7 재측정이 대기열 7 과 겹쳐 오염된 것도 같은 문제였다.)
# 할 일:
#  ① 깨끗한 반복만 남기려고 분리한 설정을 마저 채운다: nd8 row2(1회), nd8 rm10(2회), nd7 row2·tile_w4(3회씩; 대기열 7 과 겹쳐 전부 오염)
#  ② nd9(혼합 + 값싼 조정의 조합 5개, 3회씩)
#  ③ 요약 3개 재생성(nd7→B2, nd8→B3, nd9→B4)
#  ④ RT-DETR TensorRT 재시도: 대기열 4 는 trtexec 가 KTM assertion 으로 빈 엔진(0MB)을 만들었는데 '성공'으로 처리하고 640 을 시도하지 않았다.
#     → 빈 엔진 삭제, (960,O3) → (640,O1) → (640,O3) 순으로 시도, 엔진 크기 검사 후 첫 성공에서 측정하고 멈춘다.
# ET-CUDA 는 4가지 설정(상한 5.5G/6.2G, 컴파일 병렬 1) 모두 cgroup OOM 으로 종료 → 이 보드에서 변환 불가로 결론, 재시도하지 않는다.
# 사용: nohup bash run_queue9.sh > results/run_queue9.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
B="/home/jetson/cho/BarBeR_Models/Saved Models"
LOG=results/engines
TRTEXEC=/usr/src/tensorrt/bin/trtexec
REF="direct_tile2 trt_fp16 nd2_up2 nd6_roi_ck15x3_ms2 nd6_tile_up2_c128_w3 nd6_tile_rawup2_c128_w3 nd6_roi_multi_rs640_w2"
log() { echo; echo "######## $(date +%H:%M:%S) $*"; }
run() { systemd-run --user --scope --quiet -p MemoryMax=${CAP:-5500M} -p MemorySwapMax=0 -- choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$@"; }
busy() {  # 다른 세션/대기열의 보드 작업이 있으면 0
  pgrep -f '^(/usr/bin/)?bash run_queue_slot\.sh' > /dev/null && return 0
  pgrep -f '^/usr/src/tensorrt/bin/trtexec' > /dev/null && return 0
  pgrep -f '^[^ ]*venv-lab/bin/python[0-9.]* .*(expbench|mem_probe|export_formats|dump_cache|replay_policies|slotlive|check_slotmap)\.py' > /dev/null && return 0
  return 1
}
wait_idle() { local n=0; while [ $n -lt 3 ]; do if busy; then n=0; sleep 30; else n=$((n+1)); sleep 20; fi; done; }
summ() { ( cd results/exp && $PY -I ../../exp/recall.py $REF $(ls -d $1* | sort) | tee ../$2 ); }

log "보드가 빌 때까지 대기 (다른 세션의 run_queue_slot.sh 등)"
wait_idle

log "① 분리했던 설정 채우기 (nd8 row2 1회, rm10 2회 / nd7 row2·tile_w4 3회)"
bash exp/run_exp.sh "nd8_hyb_row2_roiup2_skip_w3 nd8_hyb_tile_roiup2_rm10_skip_w3 nd7_row2_rawup2_w3 nd7_tile_rawup2_c128_w4" --reps 3

log "② nd9 (조합 5개, 3회씩)"
wait_idle
bash exp/run_exp.sh "nd9" --reps 3

log "③ 요약 재생성"
summ nd7 nd_stageB2_summary.txt
summ nd8 nd_stageB3_summary.txt
summ nd9 nd_stageB4_summary.txt

log "④ RT-DETR TensorRT 재시도 (빈 엔진 삭제 후 960/O3 → 640/O1 → 640/O3)"
wait_idle
rm -f engines/rtdetr_640_0_960_fp16.engine engines/rtdetr_640_0_960_trtexec.raw.engine
for TRY in "960 3" "640 1" "640 3"; do
  set -- $TRY; SZ=$1; OPT=$2
  RAW=engines/rtdetr_640_0_${SZ}_trtexec.raw.engine; OUT=engines/rtdetr_640_0_${SZ}_fp16.engine
  rm -f $RAW $OUT
  [ -e engines/rtdetr_640_0_$SZ.onnx ] || run $PY export_formats.py "$B/rtdetr_640_0.pt" --imgsz $SZ --fmt onnx > $LOG/export-onnx-rtdetr-$SZ.log 2>&1
  log "trtexec 빌드 RT-DETR @$SZ (최적화 수준 $OPT, workspace 512MiB, 상한 ${CAP:-5500M})"
  run $TRTEXEC --onnx=engines/rtdetr_640_0_$SZ.onnx --fp16 --builderOptimizationLevel=$OPT --memPoolSize=workspace:512 \
      --skipInference --saveEngine=$RAW > $LOG/trtexec-rtdetr-$SZ-O$OPT.log 2>&1
  echo "trtexec rc=$?  엔진 크기: $(stat -c %s $RAW 2>/dev/null || echo 없음) bytes"
  [ -s $RAW ] && [ "$(stat -c %s $RAW)" -gt 1000000 ] || { grep -E "\[E\]" $LOG/trtexec-rtdetr-$SZ-O$OPT.log | head -3 | cut -c1-200; rm -f $RAW; continue; }
  run $PY wrap_trt_meta.py $RAW "$B/rtdetr_640_0.pt" --imgsz $SZ --out $OUT 2>&1 | grep -E "생성|Error"
  log "RT-DETR TensorRT 측정 @$SZ (O$OPT)"
  run $PY mem_probe.py $OUT --imgsz $SZ --frames 100 --tag eng --backend trt > $LOG/probe-trt-rtdetr-trtexec-$SZ-O$OPT.log 2>&1
  grep -E "^(모델 |모델 때문|전체 증가|속도|→)|Error" $LOG/probe-trt-rtdetr-trtexec-$SZ-O$OPT.log | cut -c1-180
  break
done
log "대기열 9 완료"
