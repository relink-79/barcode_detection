#!/usr/bin/env bash
# 대기열 6: ExecuTorch CUDA 변환·측정 마지막 시도 (run_queue4.sh 가 끝난 뒤).
# 앞선 실패: ① CUDA_HOME 미설정(해결) ② noautotune → convolution 의 ATen 폴백 커널이 없음(해결: autotune 켬)
#           ③ autotune 컴파일 중 cgroup 메모리 상한 5.5GB 초과로 OOM 종료(변환 시작 후 약 3분)
# 이번에는 Inductor 컴파일 병렬도를 1 로 낮추고(TORCHINDUCTOR_COMPILE_THREADS=1) 상한을 6.2GB 로 올린다. 그래도 실패하면 이 보드에서는 불가능한 것으로 기록.
# 사용: nohup bash run_queue6.sh > results/run_queue6.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
B="/home/jetson/cho/BarBeR_Models/Saved Models"
LOG=results/engines
CU=$PWD/venv-lab/lib/python3.12/site-packages/nvidia/cu13
log() { echo; echo "######## $(date +%H:%M:%S) $*"; }
run() {  # CAP: 메모리 상한 (기본 4500M), LIM: 시간 제한(초)
  systemd-run --user --scope --quiet -p MemoryMax=${CAP:-4500M} -p MemorySwapMax=0 -- \
    choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 CUDA_HOME=$CU TRITON_LIBDEVICE_PATH=$CU/nvvm/libdevice/libdevice.10.bc \
    TORCHINDUCTOR_COMPILE_THREADS=1 LD_LIBRARY_PATH=$CU/lib:$CU/lib64 PATH=$CU/bin:$PATH timeout ${LIM:-86400} "$@"
}

log "run_queue4.sh 종료 대기"
while pgrep -f "run_queue4.sh" > /dev/null; do sleep 30; done

for SZ in 960 640; do
  for m in yolom_640_0 rtdetr_640_0; do
    C=engines/${m}_${SZ}_et_cuda
    if [ ! -d $C ]; then
      log "ET-CUDA 변환 $m @$SZ (autotune 켬, 컴파일 병렬 1, 상한 6.2GB)"
      CAP=6200M LIM=5400 run $PY export_formats.py "$B/$m.pt" --imgsz $SZ --fmt et-cuda > $LOG/export-etcuda4-${m}-$SZ.log 2>&1
      echo "rc=$?  $(grep -E 'Error|error|Killed|생성:' $LOG/export-etcuda4-${m}-$SZ.log | tail -n 2 | cut -c1-200)"
    fi
    if [ -d $C ]; then
      log "ET-CUDA 측정 $m @$SZ"
      run $PY mem_probe.py $C --imgsz $SZ --frames 100 --tag eng --backend et-cuda > $LOG/probe-etcuda4-${m}-$SZ.log 2>&1
      grep -E "^(모델 |모델 때문|전체 증가|속도|→)|Error" $LOG/probe-etcuda4-${m}-$SZ.log | cut -c1-180
    fi
  done
  # 960 에서 둘 다 성공했으면 640 은 건너뛴다
  [ -d engines/yolom_640_0_960_et_cuda ] && [ -d engines/rtdetr_640_0_960_et_cuda ] && break
done
log "대기열 6 완료"
