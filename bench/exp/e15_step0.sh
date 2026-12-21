#!/usr/bin/env bash
# E15 단계 0 (계획서 plans/E15_cpu_relief_gpu_20261218.md 2절 "단계 0 개선", 결과 전에 정함). 시간을 재는 실행 앞에서 부른다.
#   E14 까지(exp/tech_step0.sh)와 다른 점: 1분 load average ≤ 2.0 과 순간 CPU 10% 검사를 빼고(load 는 기록만), 아래 둘을 넣었다.
#   1) 직전 실행이 끝난 뒤 고정 60초를 쉰다(열·클럭 안정). 이 스크립트가 시작할 때 쉰다(큐가 실행 끝 바로 뒤에 부른다).
#   2) 쉰 뒤 처음 나오는 others_cpu 기록(results/e11/others_cpu.csv, 10초 창, E11 기록기와 같은 정의의 others_user)이 ≤ 0.5 코어여야 한다.
#   3) 실험 프로세스 없음(pgrep 패턴; 이 스크립트와 조상 프로세스는 뺀다), VS Code 서버 없음, RustDesk 연결 없음, 가용 메모리 ≥ 2800 MB(E14 와 같다).
#   하나라도 깨지면 exit 1 (아무것도 시작하지 않는다). 다른 사람의 프로세스는 끄지 않는다. 통과는 1회 점검이다(E14 의 30초 간격 3회 연속이 아니다).
# 사용: bash exp/e15_step0.sh        (ONCE=1 bash exp/e15_step0.sh: 쉬지 않고 한 번 점검하는 진단용. 통과 판정에 쓰지 않는다)
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
MEM_MIN=2800; OU_MAX=0.5; REST=${REST:-60}
CSV=/home/jetson/cho/bench/results/e11/others_cpu.csv
PAT='run_queue|expbench|slotlive|dump_cache|replay_policies|check_slotmap|trtexec|nd_obs|e10_|e11_|e12_|e13_|e14_|e15_|gallo|udp_tap|live_viewer|tech_b_|tech_synth_check|quagga_bridge'
ANC=" $$"; p=$$
while [ "$p" -gt 1 ]; do p=$(awk '{print $4}' /proc/$p/stat 2>/dev/null) || break; [ -z "$p" ] && break; ANC="$ANC $p"; done
fail=0
echo "---- E15 단계 0 $(date '+%F %T')"
if [ -z "$ONCE" ]; then echo "고정 휴식 ${REST}초"; sleep "$REST"; fi
# 1) 실험 프로세스
exp_left=$(pgrep -af "$PAT" | awk -v anc="$ANC" 'BEGIN{n=split(anc,a," ");for(i=1;i<=n;i++)s[a[i]]=1} !($1 in s) && $0 !~ /e15_step0.sh/ && $2 !~ /(^|\/)(awk|pgrep)$/')
if [ -n "$exp_left" ]; then echo "실패: 실험 프로세스가 있다"; echo "$exp_left" | cut -c1-200; fail=1; fi
# 2) VS Code, RustDesk, 메모리
if pgrep -f '[v]scode-server|[c]ode-server' > /dev/null; then echo "실패: VS Code 서버가 있다"; fail=1; fi
rd=$(ss -tnp 2>/dev/null | grep -ci rustdesk)
[ "$rd" -gt 0 ] && { echo "실패: RustDesk 연결 ${rd}건"; fail=1; }
avail=$(free -m | awk 'NR==2{print $7}')
[ "$avail" -lt "$MEM_MIN" ] && { echo "실패: 가용 메모리 ${avail} MB < ${MEM_MIN} MB"; fail=1; }
# 3) others_user: 쉰 뒤 처음 나오는 기록(앞 10초 창)
last_t=$(tail -1 "$CSV" 2>/dev/null | cut -d, -f1)
now=$(date +%s)
age=$(awk -v n="$now" -v t="${last_t:-0}" 'BEGIN{printf "%d", n-t}')
ou="없음"
if [ "$age" -gt 30 ]; then echo "실패: others_cpu 기록이 ${age}초째 갱신되지 않았다(기록기가 멈춤?)"; fail=1
else
  want=$(awk -v n="$now" 'BEGIN{printf "%.1f", n}')
  for i in $(seq 1 20); do   # 지금 이후 처음 쓰인 줄(그 줄의 others_user 는 앞 10초 평균)
    row=$(tail -1 "$CSV"); t=$(echo "$row" | cut -d, -f1)
    awk -v t="$t" -v w="$want" 'BEGIN{exit !(t>=w)}' && { ou=$(echo "$row" | cut -d, -f5); break; }
    sleep 1
  done
  if [ "$ou" = "없음" ]; then echo "실패: 20초 안에 새 others_cpu 기록이 없다"; fail=1
  elif awk -v o="$ou" -v m="$OU_MAX" 'BEGIN{exit !(o>m)}'; then echo "실패: others_user ${ou} > ${OU_MAX} 코어"; echo "상위: $(echo "$row" | cut -d, -f6)"; fail=1; fi
fi
load1=$(awk '{print $1}' /proc/loadavg)
echo "기록: others_user(10초 창) ${ou}, load average(1분, 기록만) ${load1}, 가용 메모리 ${avail} MB, RustDesk ${rd}건"
ps -eo pid,pcpu,rss,args --sort=-pcpu | head -5 | cut -c1-150
if [ "$fail" -eq 0 ]; then echo "STEP0 RESULT: PASS $(date '+%F %T') others_user=${ou} load=${load1}"; exit 0; else echo "STEP0 RESULT: FAIL $(date '+%F %T') others_user=${ou} load=${load1}"; exit 1; fi
