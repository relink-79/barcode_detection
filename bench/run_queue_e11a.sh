#!/usr/bin/env bash
# E11 11a(전체 동일성, A2 실시간, live-judge 실시간) → 11b(B류 오프라인). 계획서 plans/E11_nd9_speedup_20261215.md 4절. 계획 세션이 승인한 순서 그대로:
#   11a identity → e11_m 1회(A2) → e11_m_live 1회(판정) → 11b(R0, B1, B2, B3, B4, R0b) → 보고 후 계획 세션 판정을 기다린다(11c 는 이 스크립트가 시작하지 않는다).
# 단계마다 단계 0(exp/e11_step0.sh, 30초 간격 3회 연속)을 다시 확인한다. 깨지면 그 단계를 시작하지 않고 멈춘다(기준을 스스로 바꾸지 않는다). A류 동일성(Q1)·A2·판정 확인이 미통과면 멈춘다(버그로 보고).
# 사용: nohup bash run_queue_e11a.sh > results/run_queue_e11a.log 2>&1 &   (단계 0 이 통과하는 것을 확인한 뒤에만)
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
RUN="systemd-run --user --scope --quiet -p MemoryMax=4800M -p MemorySwapMax=0 -- choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 $PY -u"
log() { echo; echo "######## $(date '+%F %T') $*"; }
# 단계 0 이 통과할 때까지 기다린다(계획서 9-4절: 다른 사용자 앱이 CPU 를 쓰면 그 단계는 시작하지 않고 기다린다. 직전 단계의 우리 부하로 1분 load 가 높은 경우도 같다).
# 기준은 그대로이고 통과는 여전히 3회 연속 점검이어야 한다. 120초 간격으로 최대 30번(약 1시간) 다시 점검하고, 그래도 안 되면 그 단계를 시작하지 않고 멈춘다.
step0() {
  local n=0
  while :; do
    n=$((n+1)); log "단계 0 ($1 시작 전) 시도 $n"
    /bin/bash exp/e11_step0.sh && return 0
    [ "$n" -ge 30 ] && { log "중단: 단계 0 이 30번 연속 통과하지 못했다. $1 은 시작하지 않았다."; exit 3; }
    log "단계 0 미통과. 120초 뒤 다시 점검한다(기준은 그대로)"; sleep 120
  done
}
mkdir -p results/e11
latest() { ls -d results/exp/$1/rep*/ | tail -1; }

# 계획서 9-3절: identity 를 단계 0 전에 먼저 돌려 Q1 이 통과했고(run_e11_identity_pre.sh) nd.py 가 그때와 같으면 다시 돌리지 않는다.
H=$(sha256sum exp/nd.py | cut -d' ' -f1)
if grep -q 'Q1: 통과' results/e11/identity.md 2>/dev/null && grep -q "$H" results/e11/identity.md; then
  log "11a identity 는 이미 통과(nd.py sha256 일치, 계획서 9-3절). 건너뛴다"
else
  step0 "11a identity"
  log "11a identity 시작"
  $RUN exp/e11_offline.py identity || { log "11a identity 미통과(rc=$?). 멈춘다"; exit 6; }
  log "11a identity 끝"
fi

# e11_m 은 2026-12-16 10:28 에 단계 0 통과 뒤 이미 돌았고 A2 확인도 통과했다(results/run_queue_e11a_attempt2_e11m_done.log). 다시 돌리지 않는다.
if grep -q 'A2 motion.csv: 통과' results/e11/check_a2.txt 2>/dev/null; then
  log "e11_m(A2)는 이미 통과(results/e11/check_a2.txt). 건너뛴다"
else
  step0 "e11_m (A2)"
  log "e11_m 1회 시작"
  bash exp/run_exp.sh "e11_m" --reps 1 || { log "e11_m 실패"; exit 4; }
  D=$(latest e11_m); log "A2 확인: $D"
  $PY -I exp/e11_check.py a2 "$D" | tee results/e11/check_a2.txt || { log "A2 확인 미통과. 멈춘다(버그로 보고)"; exit 7; }
fi

step0 "e11_m_live (판정)"
log "e11_m_live 1회 시작"
bash exp/run_exp.sh "e11_m_live" --reps 1 || { log "e11_m_live 실패"; exit 4; }
D=$(latest e11_m_live); log "live-judge 확인: $D"
$PY -I exp/e11_check.py live "$D" | tee results/e11/check_live.txt || { log "live-judge 확인 미통과. 멈춘다(버그로 보고)"; exit 8; }

step0 "11b runs"
log "11b 시작 (R0, B1, B2, B3, B4, R0b)"
$RUN exp/e11_offline.py runs --only R0,B1,B2,B3,B4,R0b || { log "11b 실패(rc=$?)"; exit 5; }
$RUN exp/e11_offline.py report
log "11a·11b 끝. 계획 세션 판정을 기다린다(11c 는 시작하지 않는다)"
