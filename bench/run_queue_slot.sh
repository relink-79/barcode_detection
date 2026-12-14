#!/usr/bin/env bash
# 대기열 slot (SlotMap 실험, 다른 세션의 run_queue8.sh 와 별개): 보드가 완전히 비면 시작한다.
#   0) 보드가 빌 때까지 대기 (run_queue*.sh / trtexec / expbench·mem_probe·export_formats·dump_cache·slotlive 가 모두 없고 3번 연속 확인)
#   1) E3 오프라인 순서 평가 (캐시만 읽음, 몇 초)
#   2) 사전 점검: SlotMap 구현 동치 확인(check_slotmap.py) + 정책별 30초 시험 실행. A 시험이 실패하면 중단, D 계열 점검이 실패하면 D 계열만 건너뜀
#   3) E2 실시간(30fps 입력, 3회): D, A, B, A1, DT(이동량을 입력 스레드에서), D1
#   4) E2 고정 작업량(모든 프레임, 2회): D, A1, B, A
#   5) E3 라이브 순서 평가 + E2 요약표
# 다른 세션 파일은 건드리지 않는다. 결과: results/slot_live/<설정>/rep*/, 요약 results/slot_live_summary.txt, 로그 results/run_queue_slot.log
# 사용: nohup bash run_queue_slot.sh > results/run_queue_slot.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
OUT=results/slot_live
RT_REPS=3; OFF_REPS=2
log() { echo; echo "######## $(date +%H:%M:%S) $*"; }
busy() {
  pgrep -f '^(/usr/bin/)?bash .*run_queue[0-9]+\.sh' > /dev/null && return 0
  pgrep -f '^/usr/src/tensorrt/bin/trtexec' > /dev/null && return 0
  pgrep -f '^[^ ]*venv-lab/bin/python[0-9.]* .*(expbench|mem_probe|export_formats|dump_cache|replay_policies|slotlive)\.py' > /dev/null && return 0
  return 1
}
wait_idle() { local n=0; while [ $n -lt 3 ]; do if busy; then n=0; sleep 30; else n=$((n+1)); sleep 20; fi; done; }
RUN() {  # 메모리 상한 + OOM 시 이 프로세스 먼저 종료 (run_exp.sh 와 같은 안전장치)
  systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$@"
}

log "보드가 빌 때까지 대기 (다른 대기열 종료)"
wait_idle
mkdir -p $OUT results/slot_live_smoke

log "1) E3 오프라인 순서 평가 (캐시)"
nice -n 10 $PY -I exp/order_eval.py --cache results/slot_cache/camera-20261126-204150-617198 --out $OUT/order_cache.json 2>&1 | tee $OUT/order_cache.txt

log "2) 사전 점검: SlotMap 구현 동치"
D_OK=1
chk=$($PY exp/check_slotmap.py 2>&1); rc=$?
echo "$chk" | grep -v deprecated
[ $rc = 0 ] || { D_OK=0; echo "!!! check_slotmap 실패(rc=$rc) → D 계열 정책은 건너뜀 (E1 과 다른 구현이므로 결과를 쓸 수 없음)"; }

smoke() {  # $1 이름 $2 정책 $3 이동량 $4 fps
  RUN $PY exp/slotlive.py --name smoke_$1 --policy $2 --motion $3 --fps $4 --max-seconds 30 --reps 1 --cooldown 99 --out results/slot_live_smoke 2>&1 | grep -vE "deprecated|^$" | tail -n 4
  return ${PIPESTATUS[0]}
}
log "2) 사전 점검: 정책별 30초 시험 실행"
smoke A A inline 30 || { echo "!!! A 시험 실행 실패 → 중단"; exit 1; }
smoke Aoff A1 inline 0 || { echo "!!! 고정 작업량(fps 0) 시험 실패 → 중단"; exit 1; }
smoke B B inline 30 || { echo "!!! B 시험 실패 → B 건너뜀"; B_OK=0; }
if [ $D_OK = 1 ]; then
  smoke D D inline 30 || { echo "!!! D inline 시험 실패 → D 계열 건너뜀"; D_OK=0; }
  smoke DT D thread 30 || { echo "!!! D thread 시험 실패 → DT 건너뜀"; DT_OK=0; }
fi
B_OK=${B_OK:-1}; DT_OK=${DT_OK:-$D_OK}

# 설정 이름|정책|이동량|fps|반복 — 중요한 순서대로
cfg() {  # $1 태그 $2 정책 $3 이동량 $4 fps $5 반복
  local name=s_$([ "$4" = 0 ] && echo off || echo rt)_$1
  case "$2" in D|D1) [ $D_OK = 1 ] || return;; B) [ $B_OK = 1 ] || return;; esac
  [ "$3" = thread ] && { [ $DT_OK = 1 ] || return; }
  local have=$(ls -d $OUT/$name/rep*/summary.json 2>/dev/null | wc -l)
  [ $have -ge $5 ] && { echo "건너뜀(이미 ${have}회): $name"; return; }
  log "$name (정책 $2, 이동량 $3, fps $4, 남은 반복 $(($5-have)))"
  RUN $PY exp/slotlive.py --name $name --policy $2 --motion $3 --fps $4 --reps $(($5-have)) 2>&1 | grep -vE "deprecated|^$"
}
log "3) E2 실시간 (30fps 입력, ${RT_REPS}회)"
cfg D D inline 30 $RT_REPS
cfg A A inline 30 $RT_REPS
cfg B B inline 30 $RT_REPS
cfg A1 A1 inline 30 $RT_REPS
cfg DT D thread 30 $RT_REPS
cfg D1 D1 inline 30 $RT_REPS
log "4) E2 고정 작업량 (모든 프레임, ${OFF_REPS}회)"
cfg D D inline 0 $OFF_REPS
cfg A1 A1 inline 0 $OFF_REPS
cfg B B inline 0 $OFF_REPS
cfg A A inline 0 $OFF_REPS

log "5) E3 라이브 순서 평가 + E2 요약"
for n in s_rt_D s_rt_DT s_off_D; do
  for f in $OUT/$n/rep*/codes.json; do
    [ -e "$f" ] || continue
    r=$(basename $(dirname $f))
    echo "--- $n $r"; nice -n 10 $PY -I exp/order_eval.py --codes $f --out $OUT/order_${n}_$r.json 2>&1 | tee $OUT/order_${n}_$r.txt | tail -n 4
  done
done
$PY -I exp/slot_summary.py $OUT | tee results/slot_live_summary.txt
log "대기열 slot 완료"
