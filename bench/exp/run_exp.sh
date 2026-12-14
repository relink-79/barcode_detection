#!/usr/bin/env bash
# 실험 그룹을 순서대로 실행한다(각 설정 3회 반복, 사이에 냉각). 같은 안전장치: 메모리 상한 + OOM 시 이 프로세스 먼저 종료.
# 사용: nohup bash exp/run_exp.sh "<설정 이름들 또는 그룹: exp0 exp1 ...>" [--reps 3] > results/exp_run.log 2>&1 &
#   이미 결과가 3회분 있는 설정은 건너뛴다(이어 하기).
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
REPS=3
NAMES=""
for a in $1; do
  case "$a" in exp[0-9]|nd[0-9]) NAMES="$NAMES $($PY exp/matrix.py list $a)";; *) NAMES="$NAMES $a";; esac
done
[ "$2" = "--reps" ] && REPS=$3
for n in $NAMES; do
  have=$(ls -d results/exp/$n/rep*/summary.json 2>/dev/null | wc -l)
  [ "$have" -ge "$REPS" ] && { echo "건너뜀(이미 ${have}회): $n"; continue; }
  echo; echo "######## $(date +%H:%M:%S) $n (남은 반복 $((REPS-have)))"
  systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- \
    choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 \
    $PY exp/expbench.py $($PY exp/matrix.py cmd $n) --reps $((REPS-have)) 2>&1 | grep -vE "deprecated|^$"
done
echo; echo "######## $(date +%H:%M:%S) 완료"
