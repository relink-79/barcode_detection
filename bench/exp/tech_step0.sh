#!/usr/bin/env bash
# E14 단계 0 (계획서 plans/E14_technique_bench_20261217.md 14b-4·14b-5·14c, E13 단계 0 와 같은 기준에 패턴만 더했다: tech_b_ 와 tech_synth_check 실행). 시간을 재는 실행 앞에서 부른다.
#   30초 간격으로 3회 연속 아래를 모두 만족해야 통과(exit 0). 하나라도 깨지면 그 자리에서 실패(exit 1)하고 아무것도 시작하지 않는다. 다른 사람의 프로세스는 끄지 않는다.
#   1) 실험 프로세스 없음: pgrep -af 'run_queue|expbench|slotlive|dump_cache|replay_policies|check_slotmap|trtexec|nd_obs|e10_|e11_|udp_tap|live_viewer' (이 스크립트와 그 조상 프로세스는 뺀다)
#   2) VS Code 서버 없음, RustDesk 연결 없음, 가용 메모리 >= 2800 MB (3800 에서 2800 으로 낮춤: 계획서 9-4절, 2026-12-16 10:20, 사용자 승인, 측정 결과 나오기 전)
#   3) (수정 1) 1분 load average <= 2.0, 그리고 실험 외 프로세스 중 순간 CPU 가 10% 를 넘는 것이 없음(top 두 번째 표본). ps 의 pcpu 는 시작 이후 평균이라 쓰지 않고 로그에만 남긴다
# 사용: bash exp/tech_step0.sh        (ONCE=1 bash exp/tech_step0.sh: 한 번만 점검하는 진단용. 통과 판정에는 쓰지 않는다)
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
MEM_MIN=2800; LOAD_MAX=2.0; CPU_MAX=10
PAT='run_queue|expbench|slotlive|dump_cache|replay_policies|check_slotmap|trtexec|nd_obs|e10_|e11_|e12_|e13_|gallo|udp_tap|live_viewer|tech_b_|tech_synth_check|quagga_bridge'  # E12: e12_, quagga_bridge, 우리 Node(~/opt/node-v24...)만 더한다. 다른 사용자의 orca node(.orca-remote)는 패턴에 걸리지 않는다
ANC=" $$"; p=$$
while [ "$p" -gt 1 ]; do p=$(awk '{print $4}' /proc/$p/stat 2>/dev/null) || break; [ -z "$p" ] && break; ANC="$ANC $p"; done
N=3; [ -n "$ONCE" ] && N=1
fail=0
for i in $(seq 1 $N); do
  echo "---- 단계 0 점검 $i/$N $(date '+%F %T')"
  # 1) 실험 프로세스
  exp_left=$(pgrep -af "$PAT" | awk -v anc="$ANC" 'BEGIN{n=split(anc,a," ");for(i=1;i<=n;i++)s[a[i]]=1} !($1 in s) && $0 !~ /tech_step0.sh/ && $2 !~ /(^|\/)(awk|pgrep)$/')  # 명령 치환 서브셸은 PID 가 달라 조상 목록에 없으니 이 스크립트 이름으로도 뺀다
  if [ -n "$exp_left" ]; then echo "실패: 실험 프로세스가 있다"; echo "$exp_left" | cut -c1-200; fail=1; fi
  # 2) VS Code, RustDesk, 메모리
  if pgrep -f '[v]scode-server|[c]ode-server' > /dev/null; then echo "실패: VS Code 서버가 있다"; fail=1; fi
  rd=$(ss -tnp 2>/dev/null | grep -ci rustdesk)
  [ "$rd" -gt 0 ] && { echo "실패: RustDesk 연결 ${rd}건"; fail=1; }
  avail=$(free -m | awk 'NR==2{print $7}')
  [ "$avail" -lt "$MEM_MIN" ] && { echo "실패: 가용 메모리 ${avail} MB < ${MEM_MIN} MB"; fail=1; }
  # 3) load, 순간 CPU
  load1=$(awk '{print $1}' /proc/loadavg)
  awk -v l="$load1" -v m="$LOAD_MAX" 'BEGIN{exit !(l>m)}' && { echo "실패: 1분 load average ${load1} > ${LOAD_MAX}"; fail=1; }
  echo "가용 메모리 ${avail} MB, load ${load1}, RustDesk ${rd}건. 상위 프로세스(ps pcpu = 시작 이후 평균, 참고용):"
  ps -eo pid,pcpu,rss,args --sort=-pcpu | head -6 | cut -c1-170
  busy=$(top -b -n 2 -d 1 -w 512 | awk '/^top -/{blk++} blk==2 && $1 ~ /^[0-9]+$/ && $9+0 > '"$CPU_MAX"' {print}' | awk -v anc="$ANC" 'BEGIN{n=split(anc,a," ");for(i=1;i<=n;i++)s[a[i]]=1} !($1 in s) && $12 != "top"')
  if [ -n "$busy" ]; then echo "실패: 실험 외 프로세스의 순간 CPU 가 ${CPU_MAX}% 를 넘는다 (PID USER PR NI VIRT RES SHR S %CPU %MEM TIME+ COMMAND):"; echo "$busy" | cut -c1-170; fail=1; fi
  [ "$fail" -ne 0 ] && break
  [ "$i" -lt "$N" ] && sleep 30
done
if [ "$fail" -eq 0 ]; then echo "STEP0 RESULT: PASS $(date '+%F %T')"; exit 0; else echo "STEP0 RESULT: FAIL $(date '+%F %T')"; exit 1; fi
