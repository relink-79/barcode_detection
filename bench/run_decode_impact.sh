#!/usr/bin/env bash
# YOLO 설정 변경(FP16/입력 크기)이 디코딩을 해치는지 확인. 인자로 받은 PID(과전류 probe)가 끝난 뒤 시작. 같은 안전장치 사용.
cd /home/jetson/cho/bench
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 5; done
echo "######## $(date +%H:%M:%S) 시작"
systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- \
  choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 \
  /home/jetson/cho/bench/venv-lab/bin/python decode_impact.py --frames 200
echo "######## $(date +%H:%M:%S) 완료"
