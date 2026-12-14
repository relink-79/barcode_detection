#!/usr/bin/env bash
# 과전류(OC) 분리 측정. 다른 측정과 섞이지 않도록 인자로 받은 PID(진행 중인 배치)가 끝난 뒤 시작한다.
# 같은 안전장치(메모리 상한 + OOM 시 이 프로세스 우선 종료). 사용: nohup bash run_ocprobe.sh <기다릴 PID> > results/run_ocprobe.log 2>&1 &
cd /home/jetson/cho/bench
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 5; done
echo "######## $(date +%H:%M:%S) 시작"
systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- \
  choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 \
  /home/jetson/cho/bench/venv-lab/bin/python oc_probe.py --secs 20
echo "######## $(date +%H:%M:%S) 완료"
