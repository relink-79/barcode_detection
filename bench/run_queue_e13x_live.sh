#!/usr/bin/env bash
# E13 규칙 밖 탐색 실시간 (계획서 plans/E13_gallo_structure_decode_20261216.md 10-12절 4, 12-18 계획 세션 전달 사용자 결정). 정식 13e(run_queue_e13_live.sh)와 같은 틀: 설정 2개 × 3 라운드, 라운드마다 순서를 바꾼다.
#   사용: nohup bash run_queue_e13x_live.sh fb4  > results/run_queue_e13x_live_fb4.log  2>&1 &     (Zrlru_4: e13x_b4 대 e13_fb4  = base + fb=zr;fbk=4;fbsel=lru)
#         nohup bash run_queue_e13x_live.sh fbr2 > results/run_queue_e13x_live_fbr2.log 2>&1 &     (Zrrand_2: e13x_br2 대 e13_fbr2 = base + fb=zr;fbk=2;fbsel=rand, 시드 20261216)
#   순서(결과 전에 정함): 라운드 1 base fb / 2 fb base / 3 base fb. 대조군(e13x_*)은 탐색 전용이고 인자는 정식 e13_base 와 같다(e11_mfsx 인자 + cvt=2).
#   회차마다: 단계 0(exp/e13_step0.sh, 통과할 때까지 120초 간격 재점검) -> 실행 1회 -> exp/e13_live.py --set <묶음> check(오염 판정, 정식 13e 와 같은 기준) -> 오염이면 results/exp_contaminated/<설정>/ 으로 옮기고 같은 자리에서 다시(최대 3번).
#   끝나면 exp/e13_live.py --set <묶음> report 로 results/e13/live_explore_<묶음>.md 를 쓴다. 판정은 계획 세션이 한다. 정식 13e 파일(live.md, live_runs.jsonl)은 건드리지 않는다.
# 시작 관문: exp/nd.py sha256 이 기록값과 같음, results/e13/identity_13e.md 가 통과, results/e13/fbcheck_13e_<안>.md 가 통과(같은 nd.py sha 로), others_cpu 기록기가 돌고 있음, 이 묶음의 기록 파일이 없음(이어 하려면 LIVE_RESUME=1)
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
ND_SHA=743c767e373719c0e4093d6eebafbf09536f25a7e24dfe4867b3caba9dbc356c
SET="$1"
case "$SET" in
  fb4)  BASE=e13x_b4;  FB=e13_fb4;  ARM=Zrlru_4 ;;
  fbr2) BASE=e13x_br2; FB=e13_fbr2; ARM=Zrrand_2 ;;
  fbr4) BASE=e13x_br4; FB=e13_fbr4; ARM=Zrrand_4 ;;
  *) echo "사용: run_queue_e13x_live.sh fb4|fbr2|fbr4"; exit 1 ;;
esac
RECS=results/e13/livex_${SET}_runs.jsonl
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
ORDER[1]="$BASE $FB"
ORDER[2]="$FB $BASE"
ORDER[3]="$BASE $FB"
# ---- 시작 관문
[ "$(sha256sum exp/nd.py | cut -d' ' -f1)" = "$ND_SHA" ] || { echo "exp/nd.py sha256 이 기록값($ND_SHA)과 다르다. 멈춘다"; exit 2; }
grep -q '기본값 동일성: 통과' results/e13/identity_13e.md 2>/dev/null && grep -q "$ND_SHA" results/e13/identity_13e.md || { echo "results/e13/identity_13e.md 가 통과가 아니다. 멈춘다"; exit 2; }
grep -q "$ARM: 통과" results/e13/fbcheck_13e_$ARM.md 2>/dev/null && grep -q "$ND_SHA" results/e13/fbcheck_13e_$ARM.md || { echo "results/e13/fbcheck_13e_$ARM.md 가 통과가 아니거나 현재 nd.py sha 가 아니다. 멈춘다"; exit 2; }
ps -eo args | grep -q '[o]thers_cpu.py' || { echo "others_cpu.py 기록 프로세스가 없다. 멈춘다"; exit 2; }
for c in $BASE $FB; do [ -z "${LIVE_RESUME:-}" ] && ls -d results/exp/$c/rep* >/dev/null 2>&1 && { echo "results/exp/$c 에 이미 회차가 있다. 이어서 하려면 LIVE_RESUME=1 로 부른다"; exit 2; }; done
if [ -z "${LIVE_RESUME:-}" ] && [ -e "$RECS" ]; then echo "$RECS 가 이미 있다. 이어서 하려면 LIVE_RESUME=1 로 부른다"; exit 2; fi
log "탐색 실시간 ($SET) 시작. 순서: 1) ${ORDER[1]} / 2) ${ORDER[2]} / 3) ${ORDER[3]}. nd.py sha256 $ND_SHA"
for r in 1 2 3; do
  pos=0
  for cfg in ${ORDER[$r]}; do
    pos=$((pos+1)); attempt=0
    if [ -n "${LIVE_RESUME:-}" ] && grep -q "\"cfg\": \"$cfg\", \"round\": $r,.*\"status\": \"ok\"" "$RECS" 2>/dev/null; then log "라운드 $r $cfg 는 이미 있다. 건너뛴다"; continue; fi
    while :; do
      attempt=$((attempt+1))
      [ "$attempt" -gt 3 ] && { log "중단: $cfg 라운드 $r 가 3번 연속 오염. 보고한다"; exit 4; }
      step0 "탐색 $SET 라운드 $r 순서 $pos $cfg (시도 $attempt)"
      avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
      have=$(ls -d results/exp/$cfg/rep*/summary.json 2>/dev/null | wc -l)
      log "탐색 $SET 라운드 $r 순서 $pos $cfg 시작 (시도 $attempt, 가용 메모리 ${avail} MB, 기존 회차 ${have}개)"
      bash exp/run_exp.sh "$cfg" --reps $((have+1)) || { log "실행 실패: $cfg"; exit 5; }
      D=$(latest $cfg); D=${D%/}
      log "판정(오염): $D"
      $PY -I exp/e13_live.py --set "$SET" check "$D" --cfg "$cfg" --round "$r" --pos "$pos" --avail "$avail" --attempt "$attempt"
      rc=$?
      if [ "$rc" -eq 0 ]; then break; fi
      [ "$rc" -eq 9 ] && log "오염: $D 를 results/exp_contaminated/$cfg/ 로 옮기고 다시 돈다" || { log "판정 도구 오류 rc=$rc. 멈춘다"; exit 6; }
    done
  done
done
log "탐색 실시간 ($SET) 측정 끝. 보고서 작성"
$PY exp/e13_live.py --set "$SET" report || { log "보고서 작성 실패(rc=$?). 측정 결과는 results/exp/ 에 있다"; exit 7; }
log "탐색 실시간 ($SET) 끝. 계획 세션 판정을 기다린다"
