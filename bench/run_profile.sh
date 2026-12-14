#!/usr/bin/env bash
# 병목 측정 배치. 타이밍 측정(run_trt960.sh)과 섞이지 않도록 인자로 받은 PID가 끝난 뒤 시작한다.
# 1) profile_bottleneck.py: TensorRT FP16 엔진(960) / 비교용 PyTorch FP32(960)  2) trtexec: 엔진만 따로(GPU 순수 추론 시간, 레이어별)
# 사용: nohup bash run_profile.sh <기다릴 PID> > results/run_profile.log 2>&1 &
cd /home/jetson/cho/bench
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 5; done
PY=/home/jetson/cho/bench/venv-lab/bin/python
run() {
  echo; echo "######## $(date +%H:%M:%S) $*"
  systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- \
    choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$@"
}
for e in fp16 fp32; do
  [ -f engines/yolom_960_$e.engine ] && run $PY profile_bottleneck.py engines/yolom_960_$e.engine --imgsz 960 --tag trt-$e 2>&1 | grep -vE "deprecated"
done
run $PY profile_bottleneck.py engines/yolom_640_0.pt --imgsz 960 --tag pt-fp32 2>&1 | grep -vE "deprecated"

# trtexec는 ultralytics가 엔진 앞에 붙인 메타데이터(4바이트 길이 + JSON)를 떼어낸 순수 엔진만 읽는다
mkdir -p engines/raw results/trtexec
for e in fp16 fp32; do
  [ -f engines/yolom_960_$e.engine ] || continue
  $PY - <<EOF
import pathlib
b = pathlib.Path('engines/yolom_960_$e.engine').read_bytes()
n = int.from_bytes(b[:4], 'little', signed=True)
pathlib.Path('engines/raw/yolom_960_$e.plan').write_bytes(b[4 + n:])
EOF
  echo; echo "######## $(date +%H:%M:%S) trtexec $e"
  systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- choom -n 1000 -- \
    trtexec --loadEngine=engines/raw/yolom_960_$e.plan --warmUp=1000 --duration=15 --iterations=200 --useSpinWait \
            --dumpProfile --separateProfileRun --exportProfile=results/trtexec/yolom_960_$e.profile.json > results/trtexec/yolom_960_$e.log 2>&1
  grep -E "Throughput|Latency:|Enqueue Time|H2D Latency|GPU Compute Time|D2H Latency|Total Host Walltime" results/trtexec/yolom_960_$e.log | cut -c1-200
done
echo; echo "######## $(date +%H:%M:%S) 전체 완료"
