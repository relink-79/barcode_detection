#!/usr/bin/env bash
# E11 11c 실시간 사다리 (계획서 plans/E11_nd9_speedup_20261215.md 11c, 9-5·9-7절). 설정 6개(e11_base, e11_m, e11_mf, e11_mfs, e11_mfsx, e11_last_t2) × 3 라운드.
#   라운드 1 정순, 라운드 2 역순, 라운드 3 섞은 순서(random.Random(1216).shuffle, 결과를 보기 전에 정함). 실제 순서는 results/e11/live_runs.jsonl 의 pos 에 남는다.
#   회차마다: 단계 0(통과할 때까지 120초 간격 재점검, 통과는 3회 연속) → 실행 1회 → exp/e11_live.py check (오염 판정: oc_events>0, tj_max>60, e11_base P95 85~121 밖, others_user>0.5)
#   오염이면 그 회차를 results/exp_contaminated/<설정>/ 으로 옮기고 같은 자리에서 다시 돈다(최대 3번). 3번 연속 오염이면 멈추고 보고한다.
#   끝나면 exp/e11_live.py report 로 results/e11/live.md 를 쓴다. 판정은 계획 세션이 한다. 이 스크립트는 11d 를 시작하지 않는다.
# 사용: nohup bash run_queue_e11.sh > results/run_queue_e11.log 2>&1 &     (단계 0 에서 지금 돌고 있는 other 프로세스가 없어야 한다)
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
declare -A ORDER
ORDER[1]="e11_base e11_m e11_mf e11_mfs e11_mfsx e11_last_t2"
ORDER[2]="e11_last_t2 e11_mfsx e11_mfs e11_mf e11_m e11_base"
ORDER[3]="e11_m e11_mf e11_mfs e11_last_t2 e11_base e11_mfsx"
mkdir -p results/e11
pgrep -af 'others_cpu.py' | grep -v pgrep >/dev/null || { echo "실험 외 CPU 기록기(others_cpu.py)가 돌고 있지 않다. 멈춘다"; exit 2; }
log "11c 시작. 순서: 1) ${ORDER[1]} / 2) ${ORDER[2]} / 3) ${ORDER[3]}"
for r in 1 2 3; do
  pos=0
  for cfg in ${ORDER[$r]}; do
    pos=$((pos+1)); attempt=0
    while :; do
      attempt=$((attempt+1))
      [ "$attempt" -gt 3 ] && { log "중단: $cfg 라운드 $r 가 3번 연속 오염. 보고한다"; exit 4; }
      step0 "11c 라운드 $r 순서 $pos $cfg (시도 $attempt)"
      avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
      have=$(ls -d results/exp/$cfg/rep*/summary.json 2>/dev/null | wc -l)
      log "11c 라운드 $r 순서 $pos $cfg 시작 (시도 $attempt, 가용 메모리 ${avail} MB, 기존 회차 ${have}개)"
      bash exp/run_exp.sh "$cfg" --reps $((have+1)) || { log "실행 실패: $cfg"; exit 5; }
      D=$(latest $cfg); D=${D%/}
      log "판정(오염): $D"
      $PY -I exp/e11_live.py check "$D" --cfg "$cfg" --round "$r" --pos "$pos" --avail "$avail" --attempt "$attempt"
      rc=$?
      if [ "$rc" -eq 0 ]; then break; fi
      [ "$rc" -eq 9 ] && log "오염: $D 를 results/exp_contaminated/$cfg/ 로 옮기고 다시 돈다" || { log "판정 도구 오류 rc=$rc. 멈춘다"; exit 6; }
    done
  done
done
log "11c 측정 끝. 보고서 작성"
$PY -I exp/e11_live.py report || { log "보고서 작성 실패(rc=$?). 측정 결과는 results/exp/e11_* 에 있다"; exit 7; }
log "11c 끝. 계획 세션 판정을 기다린다(11d 는 시작하지 않는다)"
