#!/usr/bin/env bash
# E11 11d V0 (계획서 plans/E11_nd9_speedup_20261215.md 9-9절): nd.py 에 --prof(보조 스레드 포함) 확장을 넣은 뒤, 실시간 측정 전에 하는 코드 확인. 시간 측정이 아니다.
#   1) 11a identity 를 다시 돌린다(Q1: 4,337프레임 완전 일치, 새 nd.py sha256 을 results/e11/identity.md 에 남긴다. 이전 기록은 identity_11a_nd_de469067.md)
#   2) `e11_offline.py v0`: V0-2 계측을 끈 `E7;fpar=1;rsplit=2;dsc=0` 의 코드 집합·정답 책이 11b 2차 B2 와 같은가, V0-3(추가) prof 켜짐 = 꺼짐(프레임마다)
#   하나라도 다르면 멈춘다(rc 6, 보고). 안전장치는 9-3절과 같다: MemoryMax=2000M, MemorySwapMax=0, choom 1000, nice 19, MemAvailable < 800 MB 면 스스로 멈춤.
#   단계 0 없이 돈다(시간을 안 쓴다). 결과: results/e11/identity.md, results/e11/v0.md
# 사용: nohup bash run_e11d_v0.sh > results/run_e11d_v0.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
mkdir -p results/e11
export E11_IDENT_NOTE="11d V0 재확인(계획서 9-9절): nd.py 에 --prof 확장을 넣은 뒤 단계 0 없이 돌린 코드 확인이다. dec 값은 측정이 아니며 어디에도 쓰지 않는다. 이전 기록(nd.py de469067…): identity_11a_nd_de469067.md"
[ -f results/e11/identity_11a_nd_de469067.md ] || { echo "이전 identity 기록 백업이 없다. 멈춘다"; exit 2; }
rm -f results/e11/identity.md results/e11/v0.md results/e11/v0.stopped
echo "######## $(date '+%F %T') 11d V0 시작. nd.py sha256 $(sha256sum exp/nd.py | cut -d' ' -f1). MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB, load $(cut -d' ' -f1 /proc/loadavg)"

guarded() {  # guarded <서브커맨드> : 제한을 걸고 돌리고, 가용 메모리 < 800 MB 면 그 PID 만 멈춘다. rc 를 돌려준다
  systemd-run --user --scope --quiet -p MemoryMax=2000M -p MemorySwapMax=0 -- \
    nice -n 19 choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$PY" -u exp/e11_offline.py "$1" &
  local PID=$!
  ( while kill -0 "$PID" 2>/dev/null; do
      A=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
      if [ "$A" -lt 800 ]; then
        echo "######## $(date '+%F %T') MemAvailable ${A} MB < 800 MB: $1 (PID $PID)를 멈춘다. 결과: 미완료(실패 아님)"
        kill -TERM "$PID"; sleep 10; kill -KILL "$PID" 2>/dev/null
        echo STOPPED_BY_MEM > results/e11/v0.stopped; exit 0
      fi
      sleep 15
    done ) &
  local MON=$!
  wait "$PID"; local RC=$?
  kill "$MON" 2>/dev/null; wait "$MON" 2>/dev/null
  return $RC
}

echo "######## $(date '+%F %T') V0-1: 11a identity 다시"
guarded identity; RC=$?
echo "######## $(date '+%F %T') identity 끝 rc=$RC"
if [ "$RC" -eq 0 ] && grep -q 'Q1: 통과' results/e11/identity.md 2>/dev/null; then
  echo "결과 V0-1: 통과 (Q1 그대로)"
else
  echo "결과 V0-1: 미통과 또는 미완료 (rc=$RC). 멈추고 보고한다. V0-2 는 돌리지 않았다"; exit 6
fi
echo "######## $(date '+%F %T') V0-2, V0-3: v0"
guarded v0; RC=$?
echo "######## $(date '+%F %T') v0 끝 rc=$RC"
if [ "$RC" -eq 0 ]; then
  echo "결과 V0-2, V0-3: 통과"
else
  echo "결과 V0-2, V0-3: 미통과 또는 미완료 (rc=$RC). 멈추고 보고한다"; exit 6
fi
echo "######## $(date '+%F %T') 11d V0 끝"
