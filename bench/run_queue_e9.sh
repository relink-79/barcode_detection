#!/usr/bin/env bash
# E9 9d: nd9 프로파일링 측정. 계획서 plans/E9_profile_nd9_20261214.md 단계 4 의 명령 그대로(설정 순서를 회차마다 바꿈). run_queue_e8.sh 를 고쳐 썼다.
#   회차 1: e9_off e9_prof / 회차 2: e9_prof e9_off / 회차 3: e9_off e9_prof  (run_exp.sh 는 이미 r회분 있는 설정을 건너뛴다)
# 매 회차 전에 단계 0 을 확인한다: 보드 비어 있음(3회 연속), VS Code 서버 없음, 가용 메모리 >= 3800 MB, RustDesk 연결 기록.
# 조건이 깨지면 그 회차를 시작하지 않고 멈춘다(기준을 스스로 바꾸지 않는다). 회차 뒤에는 오염 판정 값(oc_events, tj_max, e8_mot P95)을 로그에 남긴다.
# 사용: nohup bash run_queue_e9.sh > results/run_queue_e9.log 2>&1 &   (9c 오프라인 점검 통과 뒤에만)
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench
MEM_MIN=3800
ORDER=("e9_off e9_prof" "e9_prof e9_off" "e9_off e9_prof")
log() { echo; echo "######## $(date +%H:%M:%S) $*"; }
busy() {
  pgrep -f '^(/usr/bin/)?bash run_queue[0-9a-z_]*\.sh' | grep -vx "$$" > /dev/null && return 0
  pgrep -f '^/usr/src/tensorrt/bin/trtexec' > /dev/null && return 0
  pgrep -f '^[^ ]*venv-lab/bin/python[0-9.]* .*(expbench|dump_cache|replay_policies|slotlive|check_slotmap|nd_obs)\.py' > /dev/null && return 0
  return 1
}
wait_idle() { local n=0; while [ $n -lt 3 ]; do if busy; then n=0; sleep 30; else n=$((n+1)); sleep 20; fi; done; }
step0() {
  local avail rd; avail=$(free -m | awk 'NR==2{print $7}')
  rd=$(ss -tnp 2>/dev/null | grep -ci rustdesk)
  echo "단계0: 가용 ${avail} MB (기준 >= ${MEM_MIN}); RustDesk 연결 ${rd}건; 상위 CPU/메모리:"
  ps -eo pid,pcpu,rss,etimes,comm --sort=-pcpu | sed -n '2,6p'
  if pgrep -f '[v]scode-server' > /dev/null; then echo "단계0 실패: VS Code 서버"; return 1; fi
  if [ "$avail" -lt "$MEM_MIN" ]; then echo "단계0 실패: 가용 메모리 ${avail} MB < ${MEM_MIN}"; return 1; fi
  if [ "$rd" -gt 0 ]; then echo "단계0 실패: RustDesk 연결이 있다(측정 중 화면 보기 금지)"; ss -tnp 2>/dev/null | grep -i rustdesk; return 1; fi
  return 0
}
gate() {  # 오염 판정에 쓰는 값: 가장 최근 폴더의 oc_events, tj_max, lag_p95
  for n in e9_off e9_prof; do
    d=$(ls -d results/exp/$n/rep*/ 2>/dev/null | tail -1)
    [ -n "$d" ] && /home/jetson/cho/bench/venv-lab/bin/python -c "
import json,sys;s=json.load(open('${d}summary.json'));print('  $n', '${d}'.split('/')[-2], 'oc_events', s['oc_events'], 'tj_max', round(s['tj_max'],1), 'P95', round(s['lag_p95_ms'],1), 'drop%', round(s['drop_pct'],2), 'job_drop', s['job_drop'])"
  done
}
for r in 1 2 3; do
  log "회차 $r: 보드 비움 대기"
  wait_idle
  if ! step0; then log "중단: 단계 0 조건이 깨졌다. 회차 $r 은 시작하지 않았다."; exit 3; fi
  log "회차 $r 시작 (${ORDER[$((r-1))]})"
  bash exp/run_exp.sh "${ORDER[$((r-1))]}" --reps $r
  log "회차 $r 종료 — 오염 판정 값:"; gate
  step0 > /dev/null || echo "  (주의: 회차 $r 종료 직후 단계 0 이 깨져 있다 — 측정 중에 깨졌는지 확인 필요)"
done
log "9d 전체 종료"
