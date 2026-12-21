#!/usr/bin/env bash
# E13 13c·13d (계획서 plans/E13_gallo_structure_decode_20261216.md 13c, 13d): 오프라인 영상 전체(4,337프레임, 한 스레드). 안마다 앞에서 단계 0(exp/e13_step0.sh, 통과할 때까지 기다림)을 확인하고,
# 끝나면 실험 외 CPU(others_user > 0.5 코어면 오염)를 보고 오염이면 그 안을 옮겨 두고 다시 돈다(최대 3번).
# 시작 관문: results/e13/freeze.json 이 있음(13b 동결), exp/nd.py sha256 이 계획서 값과 같음, others_cpu 기록 프로세스가 돌고 있음. 하나라도 아니면 아무것도 시작하지 않는다(exit 2).
# 안 순서(기본, 계획 10-10): crop R0 Z1 Z2 Z4 Zr1 Zr2 Zr4 R0m G1_1 G1_2 G2_4 Zall G1all R0c Zlru_1,2,4 Zrlru_1,2,4 G1lru_1,2 R0b  (ARMS="..." 로 바꿈. 13b 시간 관문을 못 지난 k=4 의 G1·G1lru 는 뺐다. 'crop' 은 13c)
# 기준선: Z·Zr = R0·R0m 평균, G·all = R0m·R0c 평균, 사후(lru) = R0c·R0b 평균. Zall·G1all 은 안 앞에서 150프레임 파일럿으로 전체 시간을 추정해 60분을 넘으면 부분 집합(--subset)으로 돈다(참고 상한).
# 사후 안(lru)은 계획서 10-9절: 진입 k = 1, 2, 4. 13e 후보가 된 사후 안이 있으면 같은 계열·k 의 S_rand 안(Zrand_k, Zrrand_k, G1rand_k)을 R0b 앞에 더해 따로 돈다.
# 끝나면 멈추고 계획 세션 판정을 기다린다.
# 사용: nohup bash run_queue_e13.sh > results/run_queue_e13.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
ND_SHA=8422eb30593694b481177fc9260f23c557c129f7d89a1196da3364f0bb2493d3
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
ARMS="${ARMS:-crop R0 Z1 Z2 Z4 Zr1 Zr2 Zr4 R0m G1_1 G1_2 G2_4 Zall G1all R0c Zlru_1 Zlru_2 Zlru_4 Zrlru_1 Zrlru_2 Zrlru_4 G1lru_1 G1lru_2 R0b}"
if [ -z "${ARMS_RESUME:-}" ] && ls results/e13/offline/*.json >/dev/null 2>&1; then echo "results/e13/offline 에 이미 결과가 있다. 이어서 하려면 ARMS_RESUME=1 로 부른다"; exit 2; fi
log "13c·13d 시작. 순서: $ARMS. nd.py sha256 $ND_SHA"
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
    step0 "13d $v (시도 $attempt)"
    log "13d $v 시작 (시도 $attempt, 가용 메모리 $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB)"
    EXTRA=""
    if [ "$v" = "Zall" ] || [ "$v" = "G1all" ]; then
      EST=$($RUN exp/e13_offline.py est "$v" | tail -1) || { log "13d $v 추정 실패"; exit 5; }
      log "13d $v 전체 시간 추정 ${EST}분 (파일럿 150프레임, 한도 60분)"
      [ "$EST" -gt 60 ] && { EXTRA="--subset"; log "13d $v: 60분 초과 추정 -> 부분 집합으로 돈다(참고 상한)"; }
    fi
    $RUN exp/e13_offline.py runs --only "$v" $EXTRA || { rc=$?; log "13d $v 실패(rc=$rc)"; exit $((rc==6 ? 6 : 5)); }
    $PY exp/e13_offline.py check "$v"; rc=$?
    if [ "$rc" -eq 0 ]; then break; fi
    if [ "$rc" -eq 9 ]; then
      mkdir -p results/e13/offline_contaminated
      for f in results/e13/offline/$v.json results/e13/offline/${v}_frame_ms.npy; do mv "$f" "results/e13/offline_contaminated/$(basename "${f%.*}")_try${attempt}.${f##*.}"; done
      log "13d $v 오염(others_user > 0.5): 옮겨 두고 다시 돈다 (시도 $attempt)"
      [ "$attempt" -ge 3 ] && { log "중단: $v 가 3번 연속 오염됐다"; exit 4; }
      continue
    fi
    log "13d $v: others_user 기록이 없어 오염 판정을 못 했다(rc=$rc). 멈춘다"; exit 7
  done
done
log "13c·13d 끝. 계획 세션 판정을 기다린다(report 는 따로 만든다)"
