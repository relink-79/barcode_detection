#!/usr/bin/env bash
# E11 11d 실측 (계획서 plans/E11_nd9_speedup_20261215.md 4절 11d, 9-9절): e11_prof(= e11_mfsx + --prof) 3회. 대조군은 같은 날 11c 의 e11_mfsx 3회(새로 돌리지 않는다).
#   시작 조건: 11d V0(run_e11d_v0.sh)가 통과했을 때만(results/e11/identity.md 에 Q1 통과 + 현재 nd.py sha256, results/e11/v0.md 에 V0-2, V0-3 통과). 아니면 멈춘다.
#   회차마다: 단계 0(통과할 때까지 120초 간격 재점검, 통과는 3회 연속) → 실행 1회 → exp/e11_live.py check (오염 판정: oc_events>0, tj_max>60, others_user>0.5; e11_base P95 범위 검사는 해당 없음)
#   오염이면 그 회차를 results/exp_contaminated/e11_prof/ 로 옮기고 같은 자리에서 다시 돈다(최대 3번, 3번 연속이면 멈추고 보고).
#   끝나면 exp/e11_prof.py(V2~V4, 단계 분해), exp/e11_figure.py(전후 비교 그림)를 돌린다. 판정은 계획 세션이 확인한다.
# 사용: nohup bash run_queue_e11d.sh > results/run_queue_e11d.log 2>&1 &
# 주의: 측정 중에는 명령줄에 단계 0 패턴(run_queue|expbench|e10_|e11_|…)이 들어간 명령을 내지 않는다(그 프로세스가 단계 0 에 걸린다). 로그는 파일 읽기 도구로만 본다.
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
log() { echo; echo "######## $(date '+%F %T') $*"; }
step0() {
  local n=0
  while :; do
    n=$((n+1)); log "단계 0 ($1 시작 전) 시도 $n"
    /bin/bash exp/e11_step0.sh && return 0
    [ "$n" -ge 30 ] && { log "중단: 단계 0 이 30번 연속 통과하지 못했다. $1 은 시작하지 않았다."; exit 3; }
    log "단계 0 미통과. 120초 뒤 다시 점검한다(기준은 그대로)"; sleep 120
  done
}
latest() { ls -d results/exp/$1/rep*/ | tail -1; }
pgrep -af 'others_cpu.py' | grep -v pgrep >/dev/null || { echo "실험 외 CPU 기록기(others_cpu.py)가 돌고 있지 않다. 멈춘다"; exit 2; }
SHA=$(sha256sum exp/nd.py | cut -d' ' -f1)
grep -q 'Q1: 통과' results/e11/identity.md 2>/dev/null && grep -q "$SHA" results/e11/identity.md 2>/dev/null || { echo "V0-1(identity)이 현재 nd.py($SHA)로 통과하지 않았다. 멈춘다"; exit 2; }
grep -q 'V0-2: 통과' results/e11/v0.md 2>/dev/null && grep -q 'V0-3.*통과' results/e11/v0.md 2>/dev/null && grep -q "$SHA" results/e11/v0.md 2>/dev/null || { echo "V0-2, V0-3 이 현재 nd.py 로 통과하지 않았다. 멈춘다"; exit 2; }
log "11d 시작. nd.py sha256 $SHA (V0 통과 확인). e11_prof 3회"
for i in 1 2 3; do
  attempt=0
  while :; do
    attempt=$((attempt+1))
    [ "$attempt" -gt 3 ] && { log "중단: e11_prof 회차 $i 가 3번 연속 오염. 보고한다"; exit 4; }
    step0 "11d e11_prof 회차 $i (시도 $attempt)"
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    have=$(ls -d results/exp/e11_prof/rep*/summary.json 2>/dev/null | wc -l)
    log "11d e11_prof 회차 $i 시작 (시도 $attempt, 가용 메모리 ${avail} MB, 기존 회차 ${have}개)"
    bash exp/run_exp.sh e11_prof --reps $((have+1)) || { log "실행 실패: e11_prof"; exit 5; }
    D=$(latest e11_prof); D=${D%/}
    log "판정(오염): $D"
    $PY -I exp/e11_live.py check "$D" --cfg e11_prof --round "$i" --avail "$avail" --attempt "$attempt"
    rc=$?
    if [ "$rc" -eq 0 ]; then echo "{\"round\": $i, \"attempt\": $attempt, \"dir\": \"$(basename $D)\", \"avail_mb\": $avail, \"status\": \"ok\"}" >> results/e11/prof_runs.jsonl; break; fi
    if [ "$rc" -eq 9 ]; then
      log "오염: $D 를 results/exp_contaminated/e11_prof/ 로 옮기고 다시 돈다"
      mkdir -p results/exp_contaminated/e11_prof && mv "$D" results/exp_contaminated/e11_prof/
      echo "{\"round\": $i, \"attempt\": $attempt, \"dir\": \"$(basename $D)\", \"avail_mb\": $avail, \"status\": \"contaminated\"}" >> results/e11/prof_runs.jsonl
    else
      log "판정 도구 오류 rc=$rc. 멈춘다"; exit 6
    fi
  done
done
log "11d 측정 끝. 분석과 그림"
mkdir -p results/e11/prof
$PY -I exp/e11_prof.py || { log "분석 실패(rc=$?). 측정 결과는 results/exp/e11_prof 에 있다"; exit 7; }
$PY -I exp/e11_figure.py || { log "그림 실패(rc=$?)"; exit 8; }
log "11d 끝. 계획 세션 판정을 기다린다"
