#!/usr/bin/env bash
# E14 14d 실시간 (계획서 plans/E14_technique_bench_20261217.md 8-14·8-15·8-16·8-17절 14d 지시). 설정 3개(e14d_base, e14d_t3c, e14d_zr2) × 최대 3 회차, 회차마다 이 순서 그대로(순서는 결과 전에 정함).
#   e14d_base = e13_base 와 인자가 같은 회차 기준선, e14d_t3c = + fb=t3;fbk=4;fbsel=randf;fbc=1(실시간 ·c), e14d_zr2 = + fb=zr;fbk=2;fbsel=rand(E13 Zrrand_2, 같은 날 비교 안).
#   실행마다: 단계 0(exp/tech_step0.sh, 통과할 때까지 120초 간격 재점검, 통과는 3회 연속) → 실행 1회 → exp/e14_live.py check(오염 판정 먼저: oc_events>0, tj_max>60, others_user>0.5, 실험 외 CPU 기록 없음, e14d_base 에만 P95 40.5~61.2 ms 범위)
#   → 오염이면 results/exp_contaminated/<설정>/ 으로 옮기고 같은 자리에서 다시 돈다(최대 3번, 3번 연속이면 멈추고 보고).
#   조기 중단(사용자 결정 "규칙대로, 조기 중단"): 오염되지 않은 e14d_t3c 가 F1(P95 ≤ 80, round(fps)=30, drop_pct=0, job_drop=0; 전력 조건 없음)을 못 지나면(check 가 exit 8) 그 회차의 e14d_zr2 까지만 돌고 멈춘다.
#   끝나면 보고서·눈 확인은 이 큐가 하지 않는다(실행 세션이 따로). 판정은 계획 세션이 한다. 이 스크립트는 14e·E15 를 시작하지 않는다.
# 시작 관문(하나라도 아니면 아무것도 시작하지 않는다): exp/nd.py sha256 이 기록값과 같음, 측정 전 확인 A1~A6 결과 파일이 모두 통과, others_cpu 기록기가 돌고 있음, results/e14/live_runs.jsonl 이 없음(이어 하려면 LIVE_RESUME=1)
# 사용: nohup bash run_queue_e14d.sh > results/run_queue_e14d.log 2>&1 &     (계획 세션이 지시한 뒤에만)
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
ND_SHA=4b75c341861e7c24ee09c2b6a891da33c1f79c5a4091d2279f546522c6aad2c7
log() { echo; echo "######## $(date '+%F %T') $*"; }
step0() {
  local n=0
  while :; do
    n=$((n+1)); log "단계 0 ($1 시작 전) 시도 $n"
    /bin/bash exp/tech_step0.sh && return 0
    [ "$n" -ge 30 ] && { log "중단: 단계 0 이 30번 연속 통과하지 못했다. $1 은 시작하지 않았다."; exit 3; }
    log "단계 0 미통과. 120초 뒤 다시 점검한다(기준은 그대로)"; sleep 120
  done
}
latest() { ls -d results/exp/$1/rep*/ | tail -1; }
# ---- 시작 관문
[ "$(sha256sum exp/nd.py | cut -d' ' -f1)" = "$ND_SHA" ] || { echo "exp/nd.py sha256 이 기록값($ND_SHA)과 다르다. 멈춘다"; exit 2; }
need() { grep -q "$2" "$1" 2>/dev/null || { echo "$1 에 '$2' 가 없다(측정 전 확인이 통과가 아니다). 멈춘다"; exit 2; }; }
need results/e14/live/identity_14d.md '기본값 동일성: 통과'; need results/e14/live/identity_14d.md "$ND_SHA"
need results/e14/live/check_Zrrandf_2.md 'Zrrandf_2: 통과'; need results/e14/live/check_Zrrandf_2.md "$ND_SHA"
need results/e14/live/check_T3randf_4.md 'T3randf_4: 통과'; need results/e14/live/check_T3randf_4.md "$ND_SHA"
need results/e14/live/check_T3randf_4_fbc.md 'T3randf_4 fbc: 통과'; need results/e14/live/check_T3randf_4_fbc.md "$ND_SHA"
need results/e14/live/check_filter.md '거르기 확인: 통과'
need results/e14/live/selcheck_T3randf_4_smoke.md '= 오프라인 T3·randf·4: 통과'
ps -eo args | grep -q '[o]thers_cpu.py' || { echo "others_cpu.py 기록 프로세스가 없다. 멈춘다"; exit 2; }
if [ -z "${LIVE_RESUME:-}" ] && [ -e results/e14/live_runs.jsonl ]; then echo "results/e14/live_runs.jsonl 이 이미 있다. 이어서 하려면 LIVE_RESUME=1 로 부른다"; exit 2; fi
log "14d 시작. 회차마다 e14d_base e14d_t3c e14d_zr2. nd.py sha256 $ND_SHA"
STOP=0
for r in 1 2 3; do
  [ "$STOP" -eq 1 ] && break
  pos=0
  for cfg in e14d_base e14d_t3c e14d_zr2; do
    pos=$((pos+1)); attempt=0
    if [ -n "${LIVE_RESUME:-}" ] && grep -q "\"cfg\": \"$cfg\", \"round\": $r,.*\"status\": \"ok\"" results/e14/live_runs.jsonl 2>/dev/null; then log "회차 $r $cfg 는 이미 있다. 건너뛴다"; continue; fi
    while :; do
      attempt=$((attempt+1))
      [ "$attempt" -gt 3 ] && { log "중단: $cfg 회차 $r 가 3번 연속 오염. 보고한다"; exit 4; }
      step0 "14d 회차 $r 순서 $pos $cfg (시도 $attempt)"
      avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
      have=$(ls -d results/exp/$cfg/rep*/summary.json 2>/dev/null | wc -l)
      log "14d 회차 $r 순서 $pos $cfg 시작 (시도 $attempt, 가용 메모리 ${avail} MB, 기존 회차 ${have}개)"
      bash exp/run_exp.sh "$cfg" --reps $((have+1)) || { log "실행 실패: $cfg"; exit 5; }
      D=$(latest $cfg); D=${D%/}
      log "판정(오염): $D"
      $PY -I exp/e14_live.py check "$D" --cfg "$cfg" --round "$r" --pos "$pos" --avail "$avail" --attempt "$attempt"
      rc=$?
      if [ "$rc" -eq 0 ]; then break; fi
      if [ "$rc" -eq 8 ]; then
        log "e14d_t3c 회차 $r: 오염되지 않았고 F1 을 못 지났다 -> 조기 중단 조건. 이 회차의 e14d_zr2 까지 돌고 멈춘다"; STOP=1; break
      fi
      [ "$rc" -eq 9 ] && log "오염: $D 를 results/exp_contaminated/$cfg/ 로 옮기고 다시 돈다" || { log "판정 도구 오류 rc=$rc. 멈춘다"; exit 6; }
    done
  done
done
if [ "$STOP" -eq 1 ]; then log "14d 조기 중단(탈락 확정 조건)으로 측정 끝. 3회 공통 책은 산출 불가. 보고서·눈 확인은 실행 세션이 한다"; else log "14d 측정 3회차 끝. 보고서·눈 확인은 실행 세션이 한다"; fi
