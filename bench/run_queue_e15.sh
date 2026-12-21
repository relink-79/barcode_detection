#!/usr/bin/env bash
# E15 15a ⓪①② 측정 큐 (계획서 plans/E15_cpu_relief_gpu_20261218.md 15a, 9-2절. 계획 세션 지시 12-18: ⓪①②층만, ③④층(nsys·perf)은 설치 뒤 따로).
#   순서(결과 전에 정함): e15_base(기준선, 새 단계 0 으로 처음 도는 묶음의 기준선 P95 확인) → e15_r(기본안 R, 계측 없음) → e15_r_prof(R + --prof --e15) → e15_k4s(R + 동기 fbk=4, 계측 없음)
#     → e15_k4s_prof(+ --prof --e15) → 오프라인 한 스레드 R 계측(혼자 잰 값) → 파이프라인 밖 확장성 시험(②, cvt 1·2).
#   실행마다: E15 단계 0(exp/e15_step0.sh: 고정 휴식 60초 + 10초 창 others_user ≤ 0.5 코어 + 금지 프로세스 없음 + 가용 메모리) → 실행 1회 → 오염 판정(exp/e15_live.py) →
#     오염이면(oc_events>0, tj_max>60, others_user>0.5, 기록 없음) results/exp_contaminated/ 로 옮기고 같은 자리에서 다시 돈다(최대 3번, 3번 연속이면 멈추고 보고).
#   켠 회차(_prof)는 판정에 쓰지 않는다. 이 큐는 ③④층·15b 이후를 시작하지 않는다. 분석(exp/e15_table.py)은 실행 세션이 따로 한다.
# 시작 관문(하나라도 아니면 아무것도 시작하지 않는다): exp/nd.py·exp/expbench.py sha256 이 기록값과 같음, results/e15/check_0step.md 가 통과(같은 nd.py sha256),
#   results/e15/smoke_live.md 가 있음(60초 스모크 통과 기록), others_cpu 기록기가 돌고 있음, results/e15/runs.jsonl 이 없음(이어 하기는 E15_RESUME=1).
# 사용: nohup bash run_queue_e15.sh > results/run_queue_e15.log 2>&1 &     (계획 세션이 지시한 뒤에만)
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
ND_SHA=9cd4b586f347d3cc9fe0e3b0584c4b8531b9307be559109a2b27c446a04adede
EB_SHA=7e8193a2e8ff4a60f7bfd5eb586aa9beb574ef6a09c4ef7fe95e26c80de0b74d
log() { echo; echo "######## $(date '+%F %T') $*"; }
snap() { echo "스냅샷 $(date +%T) cpufreq(MHz) $(for c in 0 1 2 3 4 5; do echo -n "$(( $(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq)/1000 )) "; done) EMC $(( $(cat /sys/class/devfreq/bwmgr/cur_freq)/1000000 )) MHz tj $(( $(cat /sys/class/thermal/thermal_zone8/temp)/1000 )) C $(nvpmodel -q 2>/dev/null | head -1)"; }
step0() {
  local n=0
  while :; do
    n=$((n+1)); log "단계 0 ($1) 시도 $n"
    /bin/bash exp/e15_step0.sh && { snap; return 0; }
    [ "$n" -ge 30 ] && { log "중단: 단계 0 이 30번 연속 통과하지 못했다. $1 은 시작하지 않았다."; exit 3; }
    log "단계 0 미통과. 다시 점검한다(기준은 그대로, 다음 시도는 60초 휴식부터)"
  done
}
latest() { ls -d results/exp/$1/rep*/ | tail -1; }
# ---- 시작 관문
[ "$(sha256sum exp/nd.py | cut -d' ' -f1)" = "$ND_SHA" ] || { echo "exp/nd.py sha256 이 기록값($ND_SHA)과 다르다. 멈춘다"; exit 2; }
[ "$(sha256sum exp/expbench.py | cut -d' ' -f1)" = "$EB_SHA" ] || { echo "exp/expbench.py sha256 이 기록값($EB_SHA)과 다르다. 멈춘다"; exit 2; }
grep -q '0단계 동일성: 통과' results/e15/check_0step.md 2>/dev/null || { echo "results/e15/check_0step.md 가 통과가 아니다. 멈춘다"; exit 2; }
grep -q "$ND_SHA" results/e15/check_0step.md || { echo "check_0step.md 의 nd.py sha256 이 기록값과 다르다. 멈춘다"; exit 2; }
[ -e results/e15/smoke_live.md ] || { echo "results/e15/smoke_live.md 가 없다(60초 스모크 확인 전). 멈춘다"; exit 2; }
ps -eo args | grep -q '[o]thers_cpu.py' || { echo "others_cpu.py 기록 프로세스가 없다. 멈춘다"; exit 2; }
if [ -z "${E15_RESUME:-}" ] && [ -e results/e15/runs.jsonl ]; then echo "results/e15/runs.jsonl 이 이미 있다. 이어서 하려면 E15_RESUME=1 로 부른다"; exit 2; fi
mkdir -p results/e15
log "E15 15a ⓪①② 시작. nd.py $ND_SHA expbench.py $EB_SHA"
pos=0
for cfg in e15_base e15_r e15_r_prof e15_k4s e15_k4s_prof; do
  pos=$((pos+1)); attempt=0
  if [ -n "${E15_RESUME:-}" ] && grep -q "\"cfg\": \"$cfg\",.*\"status\": \"ok\"" results/e15/runs.jsonl 2>/dev/null; then log "$cfg 는 이미 있다. 건너뛴다"; continue; fi
  while :; do
    attempt=$((attempt+1))
    [ "$attempt" -gt 3 ] && { log "중단: $cfg 가 3번 연속 오염. 보고한다"; exit 4; }
    step0 "순서 $pos $cfg (시도 $attempt)"
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    have=$(ls -d results/exp/$cfg/rep*/summary.json 2>/dev/null | wc -l)
    log "순서 $pos $cfg 시작 (시도 $attempt, 가용 메모리 ${avail} MB, 기존 회차 ${have}개)"
    bash exp/run_exp.sh "$cfg" --reps $((have+1)) || { log "실행 실패: $cfg"; exit 5; }
    snap
    D=$(latest $cfg); D=${D%/}
    log "판정(오염): $D"
    $PY -I exp/e15_live.py check "$D" --cfg "$cfg" --pos "$pos" --avail "$avail" --attempt "$attempt"
    rc=$?
    [ "$rc" -eq 0 ] && break
    [ "$rc" -eq 9 ] && log "오염: $D 를 results/exp_contaminated/$cfg/ 로 옮겼다. 다시 돈다" || { log "판정 도구 오류 rc=$rc. 멈춘다"; exit 6; }
  done
done
# ---- 오프라인 한 스레드 R 계측(혼자 잰 값), 파이프라인 밖 확장성 시험
for job in offR scale; do
  attempt=0
  while :; do
    attempt=$((attempt+1))
    [ "$attempt" -gt 3 ] && { log "중단: $job 가 3번 연속 오염. 보고한다"; exit 4; }
    step0 "$job (시도 $attempt)"
    t0=$(date +%s); log "$job 시작 (시도 $attempt)"
    if [ "$job" = offR ]; then
      rm -rf results/e15/offline_R
      $PY -I exp/e15_check.py run r_off_prof --spec zr2c --prof --out results/e15/offline_R --csv results/e15/offline_R || { log "실행 실패: $job"; exit 5; }
    else
      $PY -I exp/e15_scale.py || { log "실행 실패: $job"; exit 5; }
    fi
    t1=$(date +%s); snap
    $PY -I exp/e15_live.py window --tag "$job" --t0 "$t0" --t1 "$t1"
    rc=$?
    [ "$rc" -eq 0 ] && break
    [ "$rc" -eq 9 ] && log "오염: $job 를 다시 돈다" || { log "판정 도구 오류 rc=$rc. 멈춘다"; exit 6; }
  done
done
log "E15 15a ⓪①② 측정 끝. 분석(exp/e15_table.py)과 보고는 실행 세션이 한다"
