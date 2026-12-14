#!/usr/bin/env bash
# 대기열 2: ExecuTorch CUDA 변환·측정 재시도 (nd1~nd5 는 이미 끝남).
# 1차 시도 실패 원인 ① CUDA_HOME 미설정 → venv-lab 안의 CUDA 13 툴킷을 가리켜 해결.
#                   ② noautotune 으로 내보내면 convolution 이 ATen 폴백(aoti_torch_cuda_convolution)으로 빠지는데 ExecuTorch 1.6.0 에 그 커널이 없음
#                      → autotune 을 켠 채(기본) 변환한다 (메모리·시간 더 듦: 메모리 상한 5.5GB, 단계당 90분 제한).
# 960 입력이 실패하면 640 입력으로 한 번 더 시도한다.  사용: nohup bash run_queue2.sh > results/run_queue2.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
B="/home/jetson/cho/BarBeR_Models/Saved Models"
LOG=results/engines
CU=$PWD/venv-lab/lib/python3.12/site-packages/nvidia/cu13
log() { echo; echo "######## $(date +%H:%M:%S) $*"; }
run() {  # CAP: 메모리 상한 (기본 4500M), LIM: 시간 제한(초, 기본 무제한)
  systemd-run --user --scope --quiet -p MemoryMax=${CAP:-4500M} -p MemorySwapMax=0 -- \
    choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 CUDA_HOME=$CU TRITON_LIBDEVICE_PATH=$CU/nvvm/libdevice/libdevice.10.bc \
    LD_LIBRARY_PATH=$CU/lib:$CU/lib64 PATH=$CU/bin:$PATH timeout ${LIM:-86400} "$@"
}

for SZ in 960 640; do
  for m in yolom_640_0 rtdetr_640_0; do
    C=engines/${m}_${SZ}_et_cuda
    if [ ! -d $C ]; then
      log "ET-CUDA 변환 $m @$SZ (autotune 켬)"
      CAP=5500M LIM=5400 run $PY export_formats.py "$B/$m.pt" --imgsz $SZ --fmt et-cuda > $LOG/export-etcuda3-${m}-$SZ.log 2>&1
      echo "rc=$?  $(grep -E 'Error|error|Killed|생성:' $LOG/export-etcuda3-${m}-$SZ.log | tail -n 2 | cut -c1-200)"
    fi
    if [ -d $C ]; then
      log "ET-CUDA 측정 $m @$SZ"
      run $PY mem_probe.py $C --imgsz $SZ --frames 100 --tag eng --backend et-cuda > $LOG/probe-etcuda3-${m}-$SZ.log 2>&1
      grep -E "^(모델 |모델 때문|전체 증가|속도|→)|Error" $LOG/probe-etcuda3-${m}-$SZ.log | cut -c1-180
    fi
  done
  # 960 에서 둘 다 성공했으면 640 은 건너뛴다
  [ -d engines/yolom_640_0_960_et_cuda ] && [ -d engines/rtdetr_640_0_960_et_cuda ] && break
done
log "대기열 2 완료"
