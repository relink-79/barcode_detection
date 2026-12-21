#!/usr/bin/env bash
# E13 13e 실시간 (계획서 plans/E13_gallo_structure_decode_20261216.md 13e, 10-11절). 설정 2개(e13_base, e13_fb) × 3 라운드, 라운드마다 순서를 바꾼다.
#   라운드 1: e13_base e13_fb / 라운드 2: e13_fb e13_base / 라운드 3: e13_base e13_fb  (순서는 결과 전에 정함. 실제 순서는 results/e13/live_runs.jsonl 의 pos)
#   회차마다: 단계 0(exp/e13_step0.sh, 통과할 때까지 120초 간격 재점검, 통과는 3회 연속) → 실행 1회 → exp/e13_live.py check (오염 판정: oc_events>0, tj_max>60,
#   e13_base P95 가 11c e11_mfsx 범위 ±10 ms 밖, others_user>0.5) → 오염이면 results/exp_contaminated/<설정>/ 으로 옮기고 같은 자리에서 다시 돈다(최대 3번, 3번 연속이면 멈추고 보고).
#   끝나면 exp/e13_live.py report 로 results/e13/live.md 를 쓴다. 판정은 계획 세션이 한다. 이 스크립트는 13f 를 시작하지 않는다.
# 시작 관문(하나라도 아니면 아무것도 시작하지 않는다): exp/nd.py sha256 이 기록값과 같음, results/e13/identity_13e.md 가 통과, fbcheck_13e_Zrlru_2.md 가 통과, others_cpu 기록기가 돌고 있음, results/e13/live_runs.jsonl 이 없음(이어 하려면 LIVE_RESUME=1)
# 사용: nohup bash run_queue_e13_live.sh > results/run_queue_e13_live.log 2>&1 &     (계획 세션의 승인 뒤에만)
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
ND_SHA=743c767e373719c0e4093d6eebafbf09536f25a7e24dfe4867b3caba9dbc356c
log() { echo; echo "######## $(date '+%F %T') $*"; }
step0() {
  local n=0
  while :; do
    n=$((n+1)); log "단계 0 ($1 시작 전) 시도 $n"
    /bin/bash exp/e13_step0.sh && return 0
    [ "$n" -ge 30 ] && { log "중단: 단계 0 이 30번 연속 통과하지 못했다. $1 은 시작하지 않았다."; exit 3; }
    log "단계 0 미통과. 120초 뒤 다시 점검한다(기준은 그대로)"; sleep 120
  done
}
latest() { ls -d results/exp/$1/rep*/ | tail -1; }
declare -A ORDER
ORDER[1]="e13_base e13_fb"
ORDER[2]="e13_fb e13_base"
ORDER[3]="e13_base e13_fb"
# ---- 시작 관문
[ "$(sha256sum exp/nd.py | cut -d' ' -f1)" = "$ND_SHA" ] || { echo "exp/nd.py sha256 이 기록값($ND_SHA)과 다르다. 멈춘다"; exit 2; }
grep -q '기본값 동일성: 통과' results/e13/identity_13e.md 2>/dev/null && grep -q "$ND_SHA" results/e13/identity_13e.md || { echo "results/e13/identity_13e.md 가 통과가 아니다. 멈춘다"; exit 2; }
grep -q 'Zrlru_2: 통과' results/e13/fbcheck_13e_Zrlru_2.md 2>/dev/null && grep -q "$ND_SHA" results/e13/fbcheck_13e_Zrlru_2.md || { echo "results/e13/fbcheck_13e_Zrlru_2.md 가 통과가 아니다. 멈춘다"; exit 2; }
ps -eo args | grep -q '[o]thers_cpu.py' || { echo "others_cpu.py 기록 프로세스가 없다. 멈춘다"; exit 2; }
if [ -z "${LIVE_RESUME:-}" ] && [ -e results/e13/live_runs.jsonl ]; then echo "results/e13/live_runs.jsonl 이 이미 있다. 이어서 하려면 LIVE_RESUME=1 로 부른다"; exit 2; fi
log "13e 시작. 순서: 1) ${ORDER[1]} / 2) ${ORDER[2]} / 3) ${ORDER[3]}. nd.py sha256 $ND_SHA"
for r in 1 2 3; do
  pos=0
  for cfg in ${ORDER[$r]}; do
    pos=$((pos+1)); attempt=0
    if [ -n "${LIVE_RESUME:-}" ] && grep -q "\"cfg\": \"$cfg\", \"round\": $r,.*\"status\": \"ok\"" results/e13/live_runs.jsonl 2>/dev/null; then log "라운드 $r $cfg 는 이미 있다. 건너뛴다"; continue; fi
    while :; do
      attempt=$((attempt+1))
      [ "$attempt" -gt 3 ] && { log "중단: $cfg 라운드 $r 가 3번 연속 오염. 보고한다"; exit 4; }
      step0 "13e 라운드 $r 순서 $pos $cfg (시도 $attempt)"
      avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
      have=$(ls -d results/exp/$cfg/rep*/summary.json 2>/dev/null | wc -l)
      log "13e 라운드 $r 순서 $pos $cfg 시작 (시도 $attempt, 가용 메모리 ${avail} MB, 기존 회차 ${have}개)"
      bash exp/run_exp.sh "$cfg" --reps $((have+1)) || { log "실행 실패: $cfg"; exit 5; }
      D=$(latest $cfg); D=${D%/}
      log "판정(오염): $D"
      $PY -I exp/e13_live.py check "$D" --cfg "$cfg" --round "$r" --pos "$pos" --avail "$avail" --attempt "$attempt"
      rc=$?
      if [ "$rc" -eq 0 ]; then break; fi
      [ "$rc" -eq 9 ] && log "오염: $D 를 results/exp_contaminated/$cfg/ 로 옮기고 다시 돈다" || { log "판정 도구 오류 rc=$rc. 멈춘다"; exit 6; }
    done
  done
done
log "13e 측정 끝. 보고서 작성"
$PY exp/e13_live.py report || { log "보고서 작성 실패(rc=$?). 측정 결과는 results/exp/e13_* 에 있다"; exit 7; }
log "13e 끝. 계획 세션 판정을 기다린다(13f 는 시작하지 않는다)"
