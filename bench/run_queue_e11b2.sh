#!/usr/bin/env bash
# E11 11b 2차 (계획서 9-6절): Codex 가 없는 지금 조건에서 11b 를 한 번 더 돈다. 관문 (가)~(라) 판정은 2차만 쓴다. 1차는 offline_pass1(.md) 로 따로 보관한다(참고용).
# 순서: R0, B1, B2, B3, B4, R0b. 안마다 앞에서 단계 0(통과할 때까지 기다림)을 확인하고, 끝나면 report(오염 판정 포함)와 1차·2차 결정성 확인을 한다.
# 오염(others_user > 0.5 코어)이나 단계 0 실패로 빠진 안은 이 스크립트가 알아서 다시 돌지 않는다: 보고서에서 확인한 뒤 따로 다시 돈다(runs --only <안> --force --tag _pass2).
# 사용: nohup bash run_queue_e11b2.sh > results/run_queue_e11b2.log 2>&1 &     (ARMS="R0 B1" 처럼 일부만도 가능)
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
RUN="systemd-run --user --scope --quiet -p MemoryMax=4800M -p MemorySwapMax=0 -- choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 $PY -u"
TAG=_pass2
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
ARMS="${ARMS:-R0 B1 B2 B3 B4 R0b}"
[ -d results/e11/offline_pass1 ] || { echo "offline_pass1 이 없다(1차를 옮겨 두어야 한다). 멈춘다"; exit 2; }
if [ -z "${ARMS_RESUME:-}" ] && ls results/e11/offline${TAG}/*.json >/dev/null 2>&1; then echo "results/e11/offline${TAG} 에 이미 결과가 있다. 이어서 하려면 ARMS_RESUME=1 로 부른다"; exit 2; fi
for v in $ARMS; do
  step0 "11b 2차 $v"
  log "11b 2차 $v 시작"
  $RUN exp/e11_offline.py runs --only "$v" --tag $TAG || { log "11b 2차 $v 실패(rc=$?)"; exit 5; }
done
$RUN exp/e11_offline.py report --tag $TAG
$RUN exp/e11_offline.py compare --a _pass1 --b $TAG || { log "결정성 확인 미통과(버그로 보고하고 멈춘다)"; exit 6; }
log "11b 2차 끝. 오염 표시가 있는 안은 다시 돌고, 결과를 계획 세션에 한 번에 보고한다(11c 는 시작하지 않는다)"
