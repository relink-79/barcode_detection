#!/usr/bin/env bash
# E17a only: fixed G -> S -> S -> G, 60 s / 1,800 frames per valid run.
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
ND_BASE='grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2;fb=zr;fbk=2;fbsel=randf;fbasync=1;fbq=16;fbthreads=1'
mkdir -p results/e17
[ "$(sha256sum plans/E17_pipeline_scheduling_20261219.md | cut -d' ' -f1)" = f1d0c59a049c956d7f184e87d0b14e583d9ba445ec05bff468cc4e53a6e0b61c ] || { echo 'E17 plan hash mismatch'; exit 2; }
$PY - <<'PY'
import json
assert json.load(open('results/e17/identity/identity.json'))['passed']
assert json.load(open('results/e17/identity/roi_output_smoke.json'))['same_A_G_S']
PY
[ -e results/e17/live_runs.jsonl ] && { echo 'E17 live log already exists; refusing to overwrite'; exit 2; }
step0() {
  local e17_try=0 e17_log
  while :; do
    e17_try=$((e17_try + 1)); e17_log="results/e17/step0_${1}_${e17_try}.log"
    /bin/bash exp/e15_step0.sh >"$e17_log" 2>&1
    e17_rc=$?
    cat "$e17_log"
    [ "$e17_rc" -eq 0 ] && return 0
    [ "$e17_try" -ge 30 ] && { echo "STEP0_STOP $1 after 30 failures"; return 3; }
  done
}
latest() { ls -1dt "results/exp/$1"/rep* 2>/dev/null | head -1; }
pos=0
for cfg in e17a_G1 e17a_S1 e17a_S2 e17a_G2; do
  pos=$((pos + 1)); attempt=0
  while :; do
    attempt=$((attempt + 1))
    [ "$attempt" -le 3 ] || { echo "STOP: $cfg contaminated three attempts"; exit 4; }
    step0 "${cfg}_a${attempt}" || exit $?
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    backend=G
    [[ "$cfg" == *S* ]] && backend=S
    nd_spec="${ND_BASE};e17=${backend};e17trace=1"
    run_log="results/e17/${cfg}_a${attempt}.log"
    echo "RUN $cfg attempt=$attempt backend=$backend available_mb=$avail $(date '+%F %T')"
    "$PY" -I exp/expbench.py --name "$cfg" --mode direct --nd "$nd_spec" --workers 3 --queue 4 --qpolicy drop_oldest \
      --fps 30 --max-seconds 60 --reps 1 --cooldown 58 --dump-obs --motion post --e15 --e17 --out results/exp >"$run_log" 2>&1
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
echo 'E17a four runs complete.'
