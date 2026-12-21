#!/usr/bin/env bash
# E17b: full-video A/G/M/C, four balanced groups, with fixed order and no defaults changed.
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
ND_BASE='grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2;fb=zr;fbk=2;fbsel=randf;fbasync=1;fbq=16;fbthreads=1'
ORDER=results/e17/17b_order.jsonl
mkdir -p results/e17
[ "$(sha256sum plans/E17_pipeline_scheduling_20261219.md | cut -d' ' -f1)" = f1d0c59a049c956d7f184e87d0b14e583d9ba445ec05bff468cc4e53a6e0b61c ] || { echo 'E17 plan hash mismatch'; exit 2; }
sha256sum -c results/e17/e17_17b_before_run.sha256 || exit 2
$PY - <<'PY'
import json
assert json.load(open('results/e17/identity/full/full_output_identity.json'))['passed']
m = json.load(open('results/e17/m_smoke_check.json'))
assert all(m['checks'].values()) and m['completion_audit']['passed']
assert all(x['passed'] for x in m['corruption_self_checks'].values())
PY
if [ -e "$ORDER" ]; then
  [ "${E17B_RESUME:-0}" = 1 ] || { echo '17b order file already exists; set E17B_RESUME=1 to continue'; exit 2; }
else
  : > "$ORDER"
fi
step0() {
  local e17_try=0 e17_log rc avail
  while :; do
    e17_try=$((e17_try + 1)); e17_log="results/e17/step0_17b_${1}_$(date +%s%N).log"
    /bin/bash exp/e15_step0.sh >"$e17_log" 2>&1
    rc=$?
    cat "$e17_log"
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$rc" -eq 0 ] && [ "$avail" -ge 2800 ]; then
      echo "STEP0 LAUNCH CHECK PASS available_mb=$avail"
      return 0
    fi
    echo "STEP0 retry: rc=$rc immediate_available_mb=$avail required=2800"
    [ "$e17_try" -ge 30 ] && { echo "STEP0_STOP $1 after 30 failures"; return 3; }
  done
}
latest() { ls -1dt "results/exp/$1"/rep* 2>/dev/null | head -1; }
pos=0
for entry in 'A e17b_1_A' 'G e17b_1_G' 'M e17b_1_M' 'C e17b_1_C' \
             'G e17b_2_G' 'C e17b_2_C' 'A e17b_2_A' 'M e17b_2_M' \
             'C e17b_3_C' 'M e17b_3_M' 'G e17b_3_G' 'A e17b_3_A' \
             'M e17b_4_M' 'A e17b_4_A' 'C e17b_4_C' 'G e17b_4_G'; do
  read -r backend cfg <<<"$entry"
  pos=$((pos + 1)); attempt=0
  if [ "${E17B_RESUME:-0}" = 1 ] && awk -v c="$cfg" 'index($0, "\"cfg\": \"" c "\"") && index($0, "\"status\": \"ok\"") { ok=1 } END{exit !ok}' results/e17/live_runs.jsonl 2>/dev/null; then
    echo "RESUME skip completed config $cfg"
    continue
  fi
  if [ -d "results/exp/$cfg" ] && [ "${E17B_RESUME:-0}" != 1 ]; then
    echo "Existing run path: $cfg; set E17B_RESUME=1 to continue"
    exit 2
  fi
  memory_retry=0
  while :; do
    attempt=$((attempt + 1))
    [ "$attempt" -le 3 ] || { echo "STOP: $cfg contaminated three attempts"; exit 4; }
    step0 "p${pos}_${cfg}_a${attempt}" || exit $?
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$avail" -lt 2800 ]; then
      memory_retry=$((memory_retry + 1))
      [ "$memory_retry" -lt 30 ] || { echo "STOP: $cfg immediate memory floor failed 30 times"; exit 3; }
      echo "Immediate memory check failed: ${avail} MiB < 2800 MiB; retrying stage0"
      attempt=$((attempt - 1))
      continue
    fi
    nd_spec="$ND_BASE"
    [[ "$backend" == G || "$backend" == C ]] && nd_spec="${ND_BASE};e17=${backend}"
    e17_args=()
    [[ "$backend" == M ]] && e17_args+=(--e17-immediate-merge)
    run_log="results/e17/${cfg}_a${attempt}.log"
    echo "RUN pos=$pos cfg=$cfg backend=$backend attempt=$attempt available_mb=$avail $(date '+%F %T')"
    echo "{\"pos\":$pos,\"cfg\":\"$cfg\",\"backend\":\"$backend\",\"attempt\":$attempt,\"avail_mb\":$avail}" >> "$ORDER"
    "$PY" -I exp/expbench.py --name "$cfg" --mode direct --nd "$nd_spec" --workers 3 --queue 4 --qpolicy drop_oldest \
      --fps 30 --reps 1 --cooldown 58 --dump-obs --motion post --e15 --e17 "${e17_args[@]}" --out results/exp >"$run_log" 2>&1
    rc=$?
    cat "$run_log"
    [ "$rc" -eq 0 ] || { echo "STOP: expbench rc=$rc for $cfg"; exit 5; }
    run_dir=$(latest "$cfg")
    [ -n "$run_dir" ] || { echo "STOP: missing result directory for $cfg"; exit 6; }
    "$PY" -I exp/e17_live.py "$run_dir" --cfg "$cfg" --pos "$pos" --avail "$avail" --attempt "$attempt"
    rc=$?
    [ "$rc" -eq 0 ] && break
    [ "$rc" -eq 9 ] || { echo "STOP: E17 contamination check rc=$rc"; exit 7; }
    echo "CONTAMINATED: retry same position $cfg"
  done
done
echo 'E17b sixteen runs complete.'
