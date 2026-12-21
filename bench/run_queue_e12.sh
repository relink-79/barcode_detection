#!/usr/bin/env bash
# E12 12b (계획서 plans/E12_decoder_compare_20261216.md 5절): 오프라인 영상 전체(4,337프레임, 한 스레드)로 R0 → D0 → D1 → D2 → R0m → Q0 → Q1 → Q2 → R0b.
# 안마다 앞에서 단계 0(exp/e12_step0.sh, 통과할 때까지 기다림)을 확인하고, 끝나면 실험 외 CPU(others_user > 0.5 코어면 오염)를 보고 오염이면 그 안을 옮겨 두고 다시 돈다(최대 3번).
# 시작 관문: 12a 스모크 통과 기록(results/e12/smoke.md 에 가림·변형 의심 없음, 멈출 것 없음), exp/nd.py sha256 이 12a 시작 때 기록과 같음, others_cpu 기록 프로세스가 돌고 있음. 하나라도 아니면 아무것도 시작하지 않는다(exit 2).
# 키: 키 파일의 내용을 이 스크립트 안에서 환경변수로만 넘긴다. 로그에 찍지 않는다(set -x 쓰지 않음).
# 끝나면 멈추고 계획 세션 판정을 기다린다. 사용: nohup bash run_queue_e12.sh > results/run_queue_e12.log 2>&1 &   (ARMS="R0 D0" 처럼 일부만도 가능)
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-dbr/bin/python
ND_SHA=8422eb30593694b481177fc9260f23c557c129f7d89a1196da3364f0bb2493d3
log() { echo; echo "######## $(date '+%F %T') $*"; }
[ -r "$HOME/.config/dbr/key" ] || { echo "키 파일이 없다. 멈춘다"; exit 2; }
export DYNAMSOFT_LICENSE_KEY="$(cat "$HOME/.config/dbr/key")"
RUN="systemd-run --user --scope --quiet -p MemoryMax=4800M -p MemorySwapMax=0 -- choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 $PY -u"
step0() {
  local n=0
  while :; do
    n=$((n+1)); log "단계 0 ($1 시작 전) 시도 $n"
    /bin/bash exp/e12_step0.sh && return 0
    [ "$n" -ge 30 ] && { log "중단: 단계 0 이 30번 연속 통과하지 못했다. $1 은 시작하지 않았다."; exit 3; }
    log "단계 0 미통과. 120초 뒤 다시 점검한다(기준은 그대로)"; sleep 120
  done
}
# ---- 시작 관문
[ "$(sha256sum exp/nd.py | cut -d' ' -f1)" = "$ND_SHA" ] || { echo "exp/nd.py sha256 이 12a 시작 때 기록($ND_SHA)과 다르다. 멈춘다"; exit 2; }
grep -q '평가판 가림·변형 의심 없음' results/e12/smoke.md 2>/dev/null && ! grep -q '멈추고 보고할 것' results/e12/smoke.md || { echo "results/e12/smoke.md 에 스모크 통과 기록이 없다. 멈춘다"; exit 2; }
ps -eo args | grep -q '[o]thers_cpu.py' || { echo "others_cpu.py 기록 프로세스가 없다. 멈춘다"; exit 2; }
ARMS="${ARMS:-R0 D0 D1 D2 R0m Q0 Q1 Q2 R0b}"
if [ -z "${ARMS_RESUME:-}" ] && ls results/e12/offline/*.json >/dev/null 2>&1; then echo "results/e12/offline 에 이미 결과가 있다. 이어서 하려면 ARMS_RESUME=1 로 부른다"; exit 2; fi
log "12b 시작. 안 순서: $ARMS. nd.py sha256 $ND_SHA"
for v in $ARMS; do
  attempt=0
  while :; do
    attempt=$((attempt+1))
    step0 "12b $v (시도 $attempt)"
    log "12b $v 시작 (시도 $attempt, 가용 메모리 $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB)"
    $RUN exp/e12_offline.py runs --only "$v" || { rc=$?; log "12b $v 실패(rc=$rc)"; exit $((rc==6 ? 6 : 5)); }
    $PY exp/e12_offline.py check "$v"; rc=$?
    if [ "$rc" -eq 0 ]; then break; fi
    if [ "$rc" -eq 9 ]; then
      mkdir -p results/e12/offline_contaminated
      for f in results/e12/offline/$v.json results/e12/offline/${v}_frame_ms.npy; do mv "$f" "results/e12/offline_contaminated/$(basename "${f%.*}")_try${attempt}.${f##*.}"; done
      log "12b $v 오염(others_user > 0.5): 옮겨 두고 다시 돈다 (시도 $attempt)"
      [ "$attempt" -ge 3 ] && { log "중단: $v 가 3번 연속 오염됐다"; exit 4; }
      continue
    fi
    log "12b $v: others_user 기록이 없어 오염 판정을 못 했다(rc=$rc). 멈춘다"; exit 7
  done
done
log "12b 끝. 계획 세션 판정을 기다린다(report 는 따로 만든다)"
