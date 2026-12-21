#!/usr/bin/env bash
# E18 A4/A6/M4/M6 queue and merge timing, with E18-only records and paths.
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
OUT=results/e18
ORDER=$OUT/order.jsonl
SLOTS=$OUT/slots.jsonl
ND='grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2;fb=zr;fbk=2;fbsel=randf;fbasync=1;fbq=16;fbthreads=1'
PLAN_SHA=de2ad12717a3d34a4a02125e33bee1dafcb4fb920f9e7a4c162e47764c1da144

mkdir -p "$OUT/run_logs" "$OUT/step0"
[ "$(sha256sum plans/E18_queue_merge_20261219.md | cut -d' ' -f1)" = "$PLAN_SHA" ] || { echo 'E18 plan hash mismatch'; exit 2; }
sha256sum -c results/e17/e17_17b_before_run.sha256 || exit 2
sha256sum -c "$OUT/e18_pinned.sha256" || exit 2
"$PY" -I exp/e18_preflight.py --verify || exit 2
[ ! -e "$ORDER" ] && [ ! -e "$SLOTS" ] && [ ! -e "$OUT/attempts.jsonl" ] || { echo 'E18 run manifest already exists; refusing duplicate run'; exit 2; }
for cfg in e18_1_A4 e18_1_A6 e18_1_M6 e18_1_M4 e18_2_A6 e18_2_M4 e18_2_A4 e18_2_M6 \
           e18_3_M4 e18_3_M6 e18_3_A6 e18_3_A4 e18_4_M6 e18_4_A4 e18_4_M4 e18_4_A6; do
  [ ! -e "results/exp/$cfg" ] || { echo "Existing E18 run path: results/exp/$cfg"; exit 2; }
done
[ ! -e results/exp_contaminated/e18 ] || { echo 'Existing E18 contamination path; refusing duplicate run'; exit 2; }
if pgrep -af '[e]xpbench\.py' | cut -c1-200 | grep .; then echo 'Another expbench process is active'; exit 2; fi

step0() {
  local tag="$1" tries=0 log rc avail
  while :; do
    tries=$((tries + 1))
    log="$OUT/step0/${tag}_check${tries}_$(date +%s%N).log"
    /bin/bash exp/e15_step0.sh >"$log" 2>&1
    rc=$?
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$rc" -eq 0 ] && [ "$avail" -ge 2800 ]; then
      echo "STEP0 PASS tag=$tag avail_mb=$avail log=$log"
      STEP0_AVAIL=$avail
      return 0
    fi
    echo "STEP0 retry tag=$tag rc=$rc immediate_available_mb=$avail log=$log"
    [ "$tries" -lt 30 ] || { echo "STOP: step0 failed 30 times for $tag"; return 3; }
  done
}

pos=0
for cfg in e18_1_A4 e18_1_A6 e18_1_M6 e18_1_M4 e18_2_A6 e18_2_M4 e18_2_A4 e18_2_M6 \
           e18_3_M4 e18_3_M6 e18_3_A6 e18_3_A4 e18_4_M6 e18_4_A4 e18_4_M4 e18_4_A6; do
  pos=$((pos + 1))
  case "$cfg" in
    *_A4) q=4; immediate=0 ;;
    *_M4) q=4; immediate=1 ;;
    *_A6) q=6; immediate=0 ;;
    *_M6) q=6; immediate=1 ;;
  esac
  attempt=0
  while :; do
    attempt=$((attempt + 1))
    [ "$attempt" -le 3 ] || { echo "STOP: three contaminated attempts at position $pos ($cfg)"; exit 4; }
    step0 "p${pos}_${cfg}_a${attempt}" || exit $?
    avail=$STEP0_AVAIL
    launch_avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$launch_avail" -lt 2800 ]; then
      echo "Immediate memory check $launch_avail MiB < 2800; rerunning step0 without consuming a run attempt"
      attempt=$((attempt - 1))
      continue
    fi
    log="$OUT/run_logs/${cfg}_a${attempt}.log"
    before_dirs=$(find "results/exp/$cfg" -mindepth 1 -maxdepth 1 -type d -name 'rep*' -printf '%p\n' 2>/dev/null | sort)
    printf '{"pos":%d,"cfg":"%s","queue":%d,"immediate_merge":%s,"attempt":%d,"avail_mb":%d,"time":"%s"}\n' \
      "$pos" "$cfg" "$q" "$([ "$immediate" -eq 1 ] && echo true || echo false)" "$attempt" "$launch_avail" "$(date '+%F %T %Z')" >> "$ORDER"
    echo "RUN pos=$pos cfg=$cfg queue=$q immediate=$immediate attempt=$attempt avail_mb=$launch_avail log=$log"
    extra=()
    [ "$immediate" -eq 1 ] && extra+=(--e17-immediate-merge)
    "$PY" -I exp/expbench.py --name "$cfg" --mode direct --nd "$ND" --workers 3 --queue "$q" --qpolicy drop_oldest \
      --fps 30 --reps 1 --cooldown 58 --dump-obs --motion post --e15 --e17 "${extra[@]}" --out results/exp >"$log" 2>&1
    rc=$?
    cat "$log"
    [ "$rc" -eq 0 ] || { echo "STOP: expbench rc=$rc at $cfg"; exit 5; }
    run_dir=$(sed -nE 's/^.*\| (results\/exp\/e18_[^ /]+\/rep[^ ]+)[[:space:]]*$/\1/p' "$log" | tail -n 1)
    [ -n "$run_dir" ] && [ -d "$run_dir" ] || { echo "STOP: exact fresh output path not found in $log"; exit 6; }
    after_dirs=$(find "results/exp/$cfg" -mindepth 1 -maxdepth 1 -type d -name 'rep*' -printf '%p\n' 2>/dev/null | sort)
    [ "$after_dirs" != "$before_dirs" ] && ! grep -Fxq "$run_dir" <<<"$before_dirs" || { echo "STOP: output path was not newly created for this attempt: $run_dir"; exit 6; }
    out=$("$PY" -I exp/e18_live.py "$run_dir" --cfg "$cfg" --pos "$pos" --avail "$launch_avail" --attempt "$attempt" --queue "$q" --immediate "$immediate")
    rc=$?
    echo "$out"
    if [ "$rc" -eq 0 ]; then
      printf '{"pos":%d,"cfg":"%s","queue":%d,"immediate_merge":%s,"attempt":%d,"avail_mb":%d,"run_dir":"%s"}\n' \
        "$pos" "$cfg" "$q" "$([ "$immediate" -eq 1 ] && echo true || echo false)" "$attempt" "$launch_avail" "$run_dir" >> "$SLOTS"
      break
    fi
    [ "$rc" -eq 9 ] || { echo "STOP: E18 contamination gate rc=$rc at $cfg"; exit 7; }
    echo "CONTAMINATED: retry only position $pos ($cfg); moved source is logged in attempts.jsonl"
  done
done
echo 'E18 sixteen runs complete.'
