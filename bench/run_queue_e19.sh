#!/usr/bin/env bash
# E19 R/X/Y full-video queue, using isolated paths and fixed E18 M4 settings.
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
OUT=results/e19
ORDER=$OUT/order.jsonl
SLOTS=$OUT/slots.jsonl
ND_BASE='grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2;fb=zr;fbk=2;fbsel=randf;fbasync=1;fbq=16;fbthreads=1'
PLAN_SHA=ff29fda92204cdf3be9560c1ffab4f18dbe721831c78f2602a7507534a5c119e

[ "$(sha256sum plans/E19_selective_fallback_20261220.md | cut -d' ' -f1)" = "$PLAN_SHA" ] || { echo 'E19 plan hash mismatch'; exit 2; }
"$PY" -I exp/e19_preflight.py --verify || exit 2
[ ! -e "$ORDER" ] && [ ! -e "$SLOTS" ] && [ ! -e "$OUT/attempts.jsonl" ] || { echo 'E19 run manifest already exists; refusing duplicate run'; exit 2; }
for cfg in e19_1_R e19_1_X e19_1_Y e19_2_Y e19_2_X e19_2_R \
           e19_3_X e19_3_Y e19_3_R e19_4_R e19_4_Y e19_4_X; do
  [ ! -e "results/exp/$cfg" ] || { echo "Existing E19 run path: results/exp/$cfg"; exit 2; }
done
[ ! -e results/exp_contaminated/e19 ] || { echo 'Existing E19 contamination path; refusing duplicate run'; exit 2; }
if pgrep -af '[e]xpbench\.py' | cut -c1-200 | grep .; then echo 'Another expbench process is active'; exit 2; fi
mkdir -p "$OUT/run_logs" "$OUT/step0"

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
for cfg in e19_1_R e19_1_X e19_1_Y e19_2_Y e19_2_X e19_2_R \
           e19_3_X e19_3_Y e19_3_R e19_4_R e19_4_Y e19_4_X; do
  pos=$((pos + 1))
  case "$cfg" in
    e19_*_R) extra=0 ;;
    e19_*_X) extra=1 ;;
    e19_*_Y) extra=2 ;;
  esac
  group=${cfg#e19_}; group=${group%%_*}
  attempt=0
  while :; do
    attempt=$((attempt + 1))
    [ "$attempt" -le 3 ] || { echo "STOP: three contaminated attempts at position $pos ($cfg)"; exit 4; }
    step0 "p${pos}_${cfg}_a${attempt}" || exit $?
    launch_avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$launch_avail" -lt 2800 ]; then
      echo "Immediate memory check $launch_avail MiB < 2800; rechecking without consuming a run attempt"
      attempt=$((attempt - 1))
      continue
    fi
    nd="$ND_BASE;fbextra=$extra"
    log="$OUT/run_logs/${cfg}_a${attempt}.log"
    before_dirs=$(find "results/exp/$cfg" -mindepth 1 -maxdepth 1 -type d -name 'rep*' -printf '%p\n' 2>/dev/null | sort)
    printf '{"pos":%d,"group":%d,"cfg":"%s","extra_cap":%d,"queue":4,"immediate_merge":true,"attempt":%d,"avail_mb":%d,"time":"%s"}\n' \
      "$pos" "$group" "$cfg" "$extra" "$attempt" "$launch_avail" "$(date '+%F %T %Z')" >> "$ORDER"
    echo "RUN pos=$pos cfg=$cfg extra=$extra attempt=$attempt avail_mb=$launch_avail log=$log"
    "$PY" -I exp/expbench.py --name "$cfg" --mode direct --nd "$nd" --workers 3 --queue 4 --qpolicy drop_oldest \
      --fps 30 --reps 1 --cooldown 58 --dump-obs --motion post --e15 --e17 --e17-immediate-merge --out results/exp >"$log" 2>&1
    rc=$?
    cat "$log"
    [ "$rc" -eq 0 ] || { echo "STOP: expbench rc=$rc at $cfg"; exit 5; }
    run_dir=$(sed -nE 's/^.*\| (results\/exp\/e19_[^ /]+\/rep[^ ]+)[[:space:]]*$/\1/p' "$log" | tail -n 1)
    [ -n "$run_dir" ] && [ -d "$run_dir" ] || { echo "STOP: exact fresh output path not found in $log"; exit 6; }
    after_dirs=$(find "results/exp/$cfg" -mindepth 1 -maxdepth 1 -type d -name 'rep*' -printf '%p\n' 2>/dev/null | sort)
    [ "$after_dirs" != "$before_dirs" ] && ! grep -Fxq "$run_dir" <<<"$before_dirs" || { echo "STOP: output path was not newly created for this attempt: $run_dir"; exit 6; }
    out=$("$PY" -I exp/e19_live.py "$run_dir" --cfg "$cfg" --pos "$pos" --avail "$launch_avail" --attempt "$attempt" --extra "$extra")
    rc=$?
    echo "$out"
    if [ "$rc" -eq 0 ]; then
      printf '{"pos":%d,"group":%d,"cfg":"%s","extra_cap":%d,"queue":4,"immediate_merge":true,"attempt":%d,"avail_mb":%d,"run_dir":"%s"}\n' \
        "$pos" "$group" "$cfg" "$extra" "$attempt" "$launch_avail" "$run_dir" >> "$SLOTS"
      break
    fi
    [ "$rc" -eq 9 ] || { echo "STOP: E19 contamination gate rc=$rc at $cfg"; exit 7; }
    echo "CONTAMINATED: retry only position $pos ($cfg); moved result is logged in attempts.jsonl"
  done
done
echo 'E19 twelve runs complete.'
