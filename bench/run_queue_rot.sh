#!/usr/bin/env bash
# 대기열 rot (E6): E5 회전 변형(4배 확대 + -8도)을 E2 라이브 파이프라인에 넣어 실시간 측정. 다른 대기열/세션 파일은 건드리지 않는다.
#   A1  = clahe_4x 만 (기준)            A1R = A1 + 박스 안 코드를 못 읽은 박스에만 회전 변형
#   D   = SlotMap(3변형 → 7변형 단계)   DR  = D + 7변형 단계에 회전 변형 추가
#   0) 보드가 빌 때까지 대기
#   1) 실시간(30fps 입력) 3회: A1, A1R, D, DR 을 번갈아 (보드 상태 변화가 한 정책에만 몰리지 않게)  → s_rt2_<정책>
#   2) 고정 작업량(모든 프레임) 1회: A1R, DR, A1, D                                              → s_off2_<정책>
# 결과: results/slot_live/<이름>/rep*/, 요약 results/slot_live_rot_summary.txt, 로그 results/run_queue_rot.log
# 사용: nohup bash run_queue_rot.sh > results/run_queue_rot.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
OUT=results/slot_live
log() { echo; echo "######## $(date +%H:%M:%S) $*"; }
busy() {
  pgrep -f '^(/usr/bin/)?bash .*run_queue[0-9]+\.sh' > /dev/null && return 0
  pgrep -f '^(/usr/bin/)?bash .*run_queue_slot\.sh' > /dev/null && return 0
  pgrep -f '^/usr/src/tensorrt/bin/trtexec' > /dev/null && return 0
  pgrep -f '^[^ ]*venv-lab/bin/python[0-9.]* .*(expbench|mem_probe|export_formats|dump_cache|replay_policies|slotlive)\.py' > /dev/null && return 0
  return 1
}
wait_idle() { local n=0; while [ $n -lt 3 ]; do if busy; then n=0; sleep 30; else n=$((n+1)); sleep 20; fi; done; }
RUN() {  # 메모리 상한 + OOM 시 이 프로세스 먼저 종료 (run_queue_slot.sh 와 같은 안전장치)
  systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$@"
}
one() {  # $1 이름 $2 정책 $3 fps
  log "$1 (정책 $2, fps $3)"
  RUN $PY exp/slotlive.py --name $1 --policy $2 --fps $3 --reps 1 2>&1 | grep -vE "deprecated|^$|\[TRT\]"
}

log "보드가 빌 때까지 대기"
wait_idle

log "1) 실시간 30fps, 3회 번갈아"
for rep in 1 2 3; do
  for P in A1 A1R D DR; do one s_rt2_$P $P 30; done
done

log "2) 고정 작업량(모든 프레임) 1회"
for P in A1R DR A1 D; do one s_off2_$P $P 0; done

log "3) 요약"
$PY -I exp/slot_summary.py $OUT | grep -E "^설정|s_rt2_|s_off2_" | tee results/slot_live_rot_summary.txt
log "대기열 rot 완료"
