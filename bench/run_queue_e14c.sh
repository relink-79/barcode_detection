#!/usr/bin/env bash
# E14 14c (계획서 plans/E14_technique_bench_20261217.md 14c, 8-10~8-12절): 오프라인 영상 전체(4,337프레임, 한 스레드). 안마다 앞에서 단계 0(exp/tech_step0.sh, 통과할 때까지 120초 간격 재점검),
# 끝나면 실험 외 CPU(others_user > 0.5 코어)를 보고 오염이면 그 안을 옮겨 두고 다시 돈다(최대 3번).
# 안 순서(8-12절, 기법 안에서는 k 오름차순): R0 Zrrandf_1,2,4 T4randf_1 R0m T2randf_1,2 T1randf_1,2,4 R0n T3randf_1,2,4 Zrrand_2 B2randf_1,2,4 R0b
# 기준선 짝: R0·R0m (Zr, T4), R0m·R0n (T2, T1), R0n·R0b (T3, E13 비교 안, B2). 드리프트 3% 규칙과 ·c 후처리는 보고(exp/e14_report.py)에서 한다.
# 시작 관문: exp/nd.py sha256 26b68bfd…(E14 8-10절), results/e14/freeze.json, others_cpu 기록 프로세스, 키 파일(B2 만 쓴다). 하나라도 아니면 아무것도 시작하지 않는다(exit 2).
# 키: B2 안에서만 하위 셸의 환경변수로 넘긴다. 명령줄·로그에 찍지 않는다(set -x 쓰지 않음).
# 끝나면 멈추고 계획 세션 판정을 기다린다(보고서는 따로 만든다).
# 사용: nohup bash run_queue_e14c.sh > results/run_queue_e14c.log 2>&1 &   (ARMS="R0 Zrrandf_1" 처럼 일부만도 가능)
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PYD=/home/jetson/cho/bench/venv-dbr/bin/python
PYL=/home/jetson/cho/bench/venv-lab/bin/python
ND_SHA=26b68bfd65ae3097760c48cf2833666b868220f715079648158314c4f132f221
OFF=results/e14/offline
log() { echo; echo "######## $(date '+%F %T') $*"; }
RUN="systemd-run --user --scope --quiet -p MemoryMax=4800M -p MemorySwapMax=0 -- choom -n 1000 -- env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $PYD -I -u"
step0() {
  local n=0
  while :; do
    n=$((n+1)); log "단계 0 ($1 시작 전) 시도 $n"
    /bin/bash exp/tech_step0.sh && return 0
    [ "$n" -ge 30 ] && { log "중단: 단계 0 이 30번 연속 통과하지 못했다. $1 은 시작하지 않았다."; exit 3; }
    log "단계 0 미통과. 120초 뒤 다시 점검한다(기준은 그대로)"; sleep 120
  done
}
# ---- 시작 관문
[ "$(sha256sum exp/nd.py | cut -d' ' -f1)" = "$ND_SHA" ] || { echo "exp/nd.py sha256 이 기록값($ND_SHA)과 다르다. 멈춘다"; exit 2; }
[ -s results/e14/freeze.json ] || { echo "results/e14/freeze.json 이 없다(14b 동결 전). 멈춘다"; exit 2; }
ps -eo args | grep -q '[o]thers_cpu.py' || { echo "others_cpu.py 기록 프로세스가 없다. 멈춘다"; exit 2; }
[ -r "$HOME/.config/dbr/key" ] || { echo "키 파일이 없다(B2 에 필요). 멈춘다"; exit 2; }
ARMS="${ARMS:-R0 Zrrandf_1 Zrrandf_2 Zrrandf_4 T4randf_1 R0m T2randf_1 T2randf_2 T1randf_1 T1randf_2 T1randf_4 R0n T3randf_1 T3randf_2 T3randf_4 Zrrand_2 B2randf_1 B2randf_2 B2randf_4 R0b}"
if [ -z "${ARMS_RESUME:-}" ] && ls $OFF/*.json >/dev/null 2>&1; then echo "$OFF 에 이미 결과가 있다. 이어서 하려면 ARMS_RESUME=1 로 부른다"; exit 2; fi
log "14c 시작. 순서: $ARMS. nd.py sha256 $ND_SHA"
for v in $ARMS; do
  [ -s $OFF/$v.json ] && [ -n "${ARMS_RESUME:-}" ] && { log "$v 는 이미 있다. 건너뛴다"; continue; }
  attempt=0
  while :; do
    attempt=$((attempt+1))
    step0 "14c $v (시도 $attempt)"
    log "14c $v 시작 (시도 $attempt, 가용 메모리 $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB)"
    case $v in
      B2*) ( export DYNAMSOFT_LICENSE_KEY="$(cat "$HOME/.config/dbr/key")"; $RUN exp/e14_offline.py runs --only "$v" ) || { rc=$?; log "14c $v 실패(rc=$rc)"; exit 5; } ;;
      *)   $RUN exp/e14_offline.py runs --only "$v" || { rc=$?; log "14c $v 실패(rc=$rc)"; exit $((rc==6 ? 6 : 5)); } ;;
    esac
    $PYL -I exp/tech_b_oth.py $OFF/$v.json; rc=$?
    if [ "$rc" -eq 0 ]; then break; fi
    if [ "$rc" -eq 9 ]; then
      mkdir -p results/e14/offline_contaminated
      for f in $OFF/$v.json $OFF/${v}_frame_ms.npy $OFF/${v}_fb_ms.npy; do mv "$f" "results/e14/offline_contaminated/$(basename "${f%.*}")_try${attempt}.${f##*.}"; done
      log "14c $v 오염(others_user > 0.5): 옮겨 두고 다시 돈다 (시도 $attempt)"
      [ "$attempt" -ge 3 ] && { log "중단: $v 가 3번 연속 오염됐다"; exit 4; }
      continue
    fi
    log "14c $v: others_user 기록이 없어 오염 판정을 못 했다(rc=$rc). 멈춘다"; exit 7
  done
done
log "14c 끝. 계획 세션 판정을 기다린다(보고서는 따로 만든다)"
