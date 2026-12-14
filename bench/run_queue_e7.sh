#!/usr/bin/env bash
# E7 7c: 실시간 비용 측정. 계획서 plans/E7_nd9_order_20261211.md 단계 3 의 명령 그대로(반복 r=1,2,3 마다 e7_base, e7_obs, e7_mot 한 번씩).
# 매 반복 전에 단계 0 을 확인한다: 보드 비어 있음(3회 연속), VS Code 서버 없음, 가용 메모리 >= 3800 MB(계획서 11-3b).
# 조건이 깨지면 그 반복을 시작하지 않고 멈춘다(기준을 스스로 바꾸지 않는다). run_exp.sh 는 이미 있는 반복을 건너뛰므로 이어 할 수 있다.
# 사용: nohup bash run_queue_e7.sh > results/run_queue_e7.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench
MEM_MIN=3800
log() { echo; echo "######## $(date +%H:%M:%S) $*"; }
busy() {
  pgrep -f '^(/usr/bin/)?bash run_queue[0-9a-z_]*\.sh' | grep -vx "$$" > /dev/null && return 0
  pgrep -f '^/usr/src/tensorrt/bin/trtexec' > /dev/null && return 0
  pgrep -f '^[^ ]*venv-lab/bin/python[0-9.]* .*(expbench|dump_cache|replay_policies|slotlive|check_slotmap|nd_obs)\.py' > /dev/null && return 0
  return 1
}
wait_idle() { local n=0; while [ $n -lt 3 ]; do if busy; then n=0; sleep 30; else n=$((n+1)); sleep 20; fi; done; }
step0() {
  local avail; avail=$(free -m | awk 'NR==2{print $7}')
  echo "단계0: 가용 ${avail} MB (기준 >= ${MEM_MIN}); 상위 CPU/메모리:"
  ps -eo pid,pcpu,rss,etimes,comm --sort=-pcpu | sed -n '2,6p'
  if pgrep -f '[v]scode-server' > /dev/null; then echo "단계0 실패: VS Code 서버"; return 1; fi
  if [ "$avail" -lt "$MEM_MIN" ]; then echo "단계0 실패: 가용 메모리 ${avail} MB < ${MEM_MIN}"; return 1; fi
  return 0
}
for r in 1 2 3; do
  log "반복 $r: 보드 비움 대기"
  wait_idle
  if ! step0; then log "중단: 단계 0 조건이 깨졌다. 반복 $r 은 시작하지 않았다."; exit 3; fi
  log "반복 $r 시작 (e7_base e7_obs e7_mot)"
  bash exp/run_exp.sh "e7_base e7_obs e7_mot" --reps $r
  log "반복 $r 종료"
done
log "7c 전체 종료"
