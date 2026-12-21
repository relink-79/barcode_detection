#!/usr/bin/env bash
# E14 14b-4(시간 관문)·14b-5(crop 단위) 큐. 계획서 plans/E14_technique_bench_20261217.md 14b, 8-6~8-9절. 시간을 재는 일이라 앞마다 단계 0(exp/tech_step0.sh, 통과할 때까지 120초 간격 재점검),
# 끝나면 실험 외 CPU(others_user) > 0.5 코어면 오염이라 옮겨 두고 다시 돈다(최대 3번). 합성 거짓 수락 실행(tech_b_synth)·다른 측정과 겹치지 않게 돌린다.
# 사용: nohup bash run_queue_e14b.sh > results/run_queue_e14b.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PYD=/home/jetson/cho/bench/venv-dbr/bin/python
PYL=/home/jetson/cho/bench/venv-lab/bin/python
ND_SHA=26b68bfd65ae3097760c48cf2833666b868220f715079648158314c4f132f221
OUT=results/e14/board
log() { echo; echo "######## $(date '+%F %T') $*"; }
RUN="systemd-run --user --scope --quiet -p MemoryMax=3500M -p MemorySwapMax=0 -- choom -n 1000 -- env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $PYD -I -u"
step0() {
  local n=0
  while :; do
    n=$((n+1)); log "단계 0 ($1 시작 전) 시도 $n"
    /bin/bash exp/tech_step0.sh && return 0
    [ "$n" -ge 30 ] && { log "중단: 단계 0 이 30번 연속 통과하지 못했다. $1 은 시작하지 않았다."; exit 3; }
    log "단계 0 미통과. 120초 뒤 다시 점검한다(기준은 그대로)"; sleep 120
  done
}
[ "$(sha256sum exp/nd.py | cut -d' ' -f1)" = "$ND_SHA" ] || { echo "exp/nd.py sha256 이 기록값($ND_SHA)과 다르다. 멈춘다"; exit 2; }
ps -eo args | grep -q '[o]thers_cpu.py' || { echo "others_cpu.py 기록 프로세스가 없다. 멈춘다"; exit 2; }
[ -s $OUT/gate_14b3.json ] || { echo "$OUT/gate_14b3.json 이 없다(14b-3 합성 거짓 수락 보고 전). 멈춘다"; exit 2; }
grep -q '통과 (프레임 번호 체계가 같고' results/e14/randf_live_smoke.md 2>/dev/null || { echo "results/e14/randf_live_smoke.md 가 통과가 아니다. 멈춘다"; exit 2; }
for step in time crop; do
  case $step in
    time) SCRIPT=exp/tech_b_time.py; ARGS=""; JSON=$OUT/time_gate.json; MD=$OUT/time_gate.md ;;
    crop) SCRIPT=exp/tech_b_crop.py; ARGS="run"; JSON=$OUT/crop.json; MD="" ;;
  esac
  [ -e $JSON ] && { echo "$JSON 이 이미 있다. 건너뛴다"; continue; }
  attempt=0
  while :; do
    attempt=$((attempt+1))
    [ "$attempt" -gt 3 ] && { log "중단: $step 이 3번 연속 오염. 보고한다"; exit 4; }
    step0 "$step (시도 $attempt)"
    log "$step 시작 (시도 $attempt, 가용 메모리 $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB)"
    $RUN $SCRIPT $ARGS || { log "실행 실패: $step"; exit 5; }
    $PYL -I exp/tech_b_oth.py $JSON; rc=$?
    if [ $rc -eq 9 ]; then
      log "$step 오염(others_user > 0.5). 결과를 옮겨 두고 다시 돈다"
      for f in $JSON $MD; do [ -n "$f" ] && [ -e "$f" ] && mv "$f" "${f%.*}_contam${attempt}.${f##*.}"; done
      continue
    fi
    [ $rc -eq 10 ] && log "경고: others_cpu 기록이 없어 오염 판정을 못 했다($step)"
    break
  done
done
log "crop 보고서"
$PYD -I exp/tech_b_crop.py report > $OUT/crop_report_run.log 2>&1 || { log "crop report 실패"; exit 5; }
log "끝"
