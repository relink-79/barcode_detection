#!/usr/bin/env bash
# E13 규칙 밖 탐색 (c): 오프라인 R0d(새 nd.py 로 돈 기준선) 다음 Zrrand_4(S_rand 대조, 시드 20261216). 계획 세션 지시(계획서 10-12절 4(c), 12-18 순서 변경: (c) 가 (a)(b) 보다 먼저).
# 안마다 앞에서 단계 0(exp/e13_step0.sh, 통과할 때까지 기다림), 끝나면 others_user > 0.5 코어면 오염이라 옮겨 두고 다시 돈다(최대 3번). 정식 13e 와 섞지 않는다: 결과는 results/e13/offline/ 에 안 이름 R0d, Zrrand_4 로 놓이고
# 보고는 results/e13/explore.md 의 "탐색" 절에 따로 쓴다. R0d 는 exp/nd.py sha256 743c767e… (13e 에서 fb 옵션을 더한 판)로 돈다 -> 13d 의 R0b(옛 nd.py)와의 드리프트를 보고서에 적는다.
# 사용: nohup bash run_queue_e13x_off.sh > results/run_queue_e13x_off.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
ND_SHA=743c767e373719c0e4093d6eebafbf09536f25a7e24dfe4867b3caba9dbc356c
log() { echo; echo "######## $(date '+%F %T') $*"; }
RUN="systemd-run --user --scope --quiet -p MemoryMax=4800M -p MemorySwapMax=0 -- choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $PY -u"
step0() {
  local n=0
  while :; do
    n=$((n+1)); log "단계 0 ($1 시작 전) 시도 $n"
    /bin/bash exp/e13_step0.sh && return 0
    [ "$n" -ge 30 ] && { log "중단: 단계 0 이 30번 연속 통과하지 못했다. $1 은 시작하지 않았다."; exit 3; }
    log "단계 0 미통과. 120초 뒤 다시 점검한다(기준은 그대로)"; sleep 120
  done
}
# ---- 시작 관문
[ "$(sha256sum exp/nd.py | cut -d' ' -f1)" = "$ND_SHA" ] || { echo "exp/nd.py sha256 이 계획서 값($ND_SHA)과 다르다. 멈춘다"; exit 2; }
[ -s results/e13/freeze.json ] || { echo "results/e13/freeze.json 이 없다(13b 동결 전). 멈춘다"; exit 2; }
ps -eo args | grep -q '[o]thers_cpu.py' || { echo "others_cpu.py 기록 프로세스가 없다. 멈춘다"; exit 2; }
ARMS="${ARMS:-R0d Zrrand_4}"
for v in $ARMS; do [ -e results/e13/offline/$v.json ] && [ -z "${ARMS_RESUME:-}" ] && { echo "results/e13/offline/$v.json 이 이미 있다. 이어서 하려면 ARMS_RESUME=1 로 부른다"; exit 2; }; done
log "탐색 (c) 시작. 순서: $ARMS. nd.py sha256 $ND_SHA"
for v in $ARMS; do
  if [ "$v" = "crop" ]; then
    if [ -s results/e13/crop.json ] && [ -n "${ARMS_RESUME:-}" ]; then log "13c 는 이미 있다. 건너뛴다"; continue; fi
    step0 "13c"
    log "13c 시작"
    $RUN exp/e13_offline.py crop || { rc=$?; log "13c 실패(rc=$rc)"; exit 5; }
    continue
  fi
  attempt=0
  while :; do
    attempt=$((attempt+1))
    step0 "탐색 $v (시도 $attempt)"
    log "탐색 $v 시작 (시도 $attempt, 가용 메모리 $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB)"
    EXTRA=""
    if [ "$v" = "Zall" ] || [ "$v" = "G1all" ]; then
      EST=$($RUN exp/e13_offline.py est "$v" | tail -1) || { log "13d $v 추정 실패"; exit 5; }
      log "13d $v 전체 시간 추정 ${EST}분 (파일럿 150프레임, 한도 60분)"
      [ "$EST" -gt 60 ] && { EXTRA="--subset"; log "13d $v: 60분 초과 추정 -> 부분 집합으로 돈다(참고 상한)"; }
    fi
    $RUN exp/e13_offline.py runs --only "$v" $EXTRA || { rc=$?; log "탐색 $v 실패(rc=$rc)"; exit $((rc==6 ? 6 : 5)); }
    $PY exp/e13_offline.py check "$v"; rc=$?
    if [ "$rc" -eq 0 ]; then break; fi
    if [ "$rc" -eq 9 ]; then
      mkdir -p results/e13/offline_contaminated
      for f in results/e13/offline/$v.json results/e13/offline/${v}_frame_ms.npy; do mv "$f" "results/e13/offline_contaminated/$(basename "${f%.*}")_try${attempt}.${f##*.}"; done
      log "탐색 $v 오염(others_user > 0.5): 옮겨 두고 다시 돈다 (시도 $attempt)"
      [ "$attempt" -ge 3 ] && { log "중단: $v 가 3번 연속 오염됐다"; exit 4; }
      continue
    fi
    log "탐색 $v: others_user 기록이 없어 오염 판정을 못 했다(rc=$rc). 멈춘다"; exit 7
  done
done
log "탐색 (c) 측정 끝. 계획 세션에 알린다(보고서는 따로 만든다)"
