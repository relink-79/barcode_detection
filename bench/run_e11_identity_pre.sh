#!/usr/bin/env bash
# E11 11a identity 만 단계 0 통과 전에 먼저 돌린다. 계획서 plans/E11_nd9_speedup_20261215.md 9-3 절(계획 세션 승인, 2026-12-16 03:35)의 조건 그대로:
#   1) identity 만. e11_m / e11_m_live / 11b 는 단계 0 통과 뒤에(run_queue_e11a.sh).
#   2) MemoryMax=2000M, MemorySwapMax=0, choom 1000. 상한에 걸려 죽으면 올리지 않고 "미완료"로 보고만 한다(동일성 실패 아님).
#   3) nice -n 19.
#   4) 가용 메모리 < 800 MB 이면 스스로 멈춘다(15초 간격 감시).
#   5) identity.md 에 "단계 0 미통과 상태에서 돌림. dec 값은 측정이 아니며 어디에도 쓰지 않는다" 한 줄(E11_IDENT_NOTE).
#   6) Q1 통과 시 run_queue_e11a.sh 는 identity 를 건너뛴다(nd.py sha256 이 같을 때만). Q1 미통과면 계획서 3절대로 멈추고 보고.
# 사용: nohup bash run_e11_identity_pre.sh > results/run_e11_identity_pre.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
mkdir -p results/e11
export E11_IDENT_NOTE="단계 0 미통과 상태에서 돌림. dec 값은 측정이 아니며 어디에도 쓰지 않는다 (계획서 9-3절). 깨끗한 오프라인 dec 는 11b 의 R0 에서 얻는다."
rm -f results/e11/identity.md results/e11/identity_pre.stopped   # 이전 파일이 남아 통과로 오인되지 않게
echo "######## $(date '+%F %T') 11a identity 시작(단계 0 전, 계획서 9-3절). MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB, load $(cut -d' ' -f1 /proc/loadavg)"

systemd-run --user --scope --quiet -p MemoryMax=2000M -p MemorySwapMax=0 -- \
  nice -n 19 choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$PY" -u exp/e11_offline.py identity &
PID=$!
echo "identity PID $PID"

# 가용 메모리 감시: 800 MB 아래면 그 PID 만 멈춘다(사용자 프로세스는 건드리지 않는다)
(
  while kill -0 "$PID" 2>/dev/null; do
    A=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$A" -lt 800 ]; then
      echo "######## $(date '+%F %T') MemAvailable ${A} MB < 800 MB: identity(PID $PID)를 멈춘다. 결과: 미완료(동일성 실패 아님)"
      kill -TERM "$PID"; sleep 10; kill -KILL "$PID" 2>/dev/null
      echo STOPPED_BY_MEM > results/e11/identity_pre.stopped
      exit 0
    fi
    sleep 15
  done
) &
MON=$!

wait "$PID"; RC=$?
kill "$MON" 2>/dev/null; wait "$MON" 2>/dev/null
echo "######## $(date '+%F %T') identity 끝 rc=$RC"
if [ "$RC" -eq 0 ] && grep -q 'Q1: 통과' results/e11/identity.md 2>/dev/null; then
  echo "결과: 통과"
elif [ "$RC" -eq 6 ]; then
  echo "결과: 미통과 (Q1 위반 → 버그로 보고하고 멈춘다)"
else
  echo "결과: 미완료 (rc=$RC; 메모리 상한/감시/기타로 중단. 동일성 실패가 아님. 상한을 올리지 않고 보고만 한다)"
fi
