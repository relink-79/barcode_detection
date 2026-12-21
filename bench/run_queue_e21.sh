#!/usr/bin/env bash
# E21-only ABBA queue comparison; E20 records and operational settings stay untouched.
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
OUT=results/e21
PLAN_SHA=91ac85d63a2bbf618462cba1644c3dc5750ab4b0cc092bcb94d0643485fe9735
BASE_ND='grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2'
ORDER=$OUT/order.jsonl
SLOTS=$OUT/slots.jsonl
[ "$(sha256sum plans/E21_yolo_decode_queue_20261220.md | cut -d' ' -f1)" = "$PLAN_SHA" ] || { echo 'E21 plan hash mismatch'; exit 2; }
"$PY" -I exp/e21_preflight.py --verify || exit 2
[ ! -e "$ORDER" ] && [ ! -e "$SLOTS" ] && [ ! -e "$OUT/attempts.jsonl" ] || { echo 'E21 run manifest already exists; refusing duplicate run'; exit 2; }
for cfg in e21_A1 e21_B1 e21_B2 e21_A2; do
  [ ! -e "results/exp/$cfg" ] || { echo "Existing E21 run path: results/exp/$cfg"; exit 2; }
done
[ ! -e results/exp_contaminated/e21 ] || { echo 'Existing E21 contamination path; refusing duplicate run'; exit 2; }
if pgrep -af '[e]21_expbench\.py' | cut -c1-200 | grep .; then echo 'Another E21 expbench process is active'; exit 2; fi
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

step0 actual_frame_queue_precheck || exit $?
precheck_attempt=1
[ ! -f "$OUT/precheck_attempts.jsonl" ] || precheck_attempt=$(( $(wc -l < "$OUT/precheck_attempts.jsonl") + 1 ))
precheck_log="$OUT/run_logs/precheck_a${precheck_attempt}.log"
timeout --signal=TERM --kill-after=10s 1200 "$PY" -I exp/e21_precheck.py >"$precheck_log" 2>&1
precheck_rc=$?
cat "$precheck_log"
printf '{"attempt":%d,"status":"%s","rc":%d,"log":"%s","time":"%s"}\n' "$precheck_attempt" "$([ "$precheck_rc" -eq 0 ] && echo ready || echo failed)" "$precheck_rc" "$precheck_log" "$(date '+%F %T %Z')" >> "$OUT/precheck_attempts.jsonl"
[ "$precheck_rc" -eq 0 ] || { echo "STOP: E21 actual queue precheck rc=$precheck_rc"; exit 4; }
"$PY" -I exp/e21_preflight.py --verify || exit 4

pos=0
run_item() {
  local cfg="$1" queue="$2"
  pos=$((pos + 1))
  local attempt=0 rc log run_dir before_dirs after_dirs live_out
  while :; do
    attempt=$((attempt + 1))
    [ "$attempt" -le 3 ] || { echo "STOP: three contaminated attempts at position $pos ($cfg)"; return 5; }
    "$PY" -I exp/e21_preflight.py --verify || return 4
    step0 "p${pos}_${cfg}_a${attempt}" || return $?
    local launch_avail
    launch_avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$launch_avail" -lt 2800 ]; then
      echo "Immediate memory check $launch_avail MiB < 2800 MiB; repeating step0 without consuming a run attempt"
      attempt=$((attempt - 1)); continue
    fi
    log="$OUT/run_logs/${cfg}_a${attempt}.log"
    before_dirs=$(find "results/exp/$cfg" -mindepth 1 -maxdepth 1 -type d -name 'rep*' -printf '%p\n' 2>/dev/null | sort)
    printf '{"pos":%d,"cfg":"%s","queue":%d,"attempt":%d,"avail_mb":%d,"time":"%s"}\n' \
      "$pos" "$cfg" "$queue" "$attempt" "$launch_avail" "$(date '+%F %T %Z')" >> "$ORDER"
    echo "RUN pos=$pos cfg=$cfg queue=$queue attempt=$attempt avail_mb=$launch_avail log=$log"
    timeout --signal=TERM --kill-after=10s 600 "$PY" -I exp/e21_expbench.py --name "$cfg" --mode direct --nd "$BASE_ND" \
      --workers 3 --queue 4 --qpolicy drop_oldest --fps 30 --reps 1 --cooldown 58 \
      --dump-obs --motion post --e20 assist --e20-offset 0 --e21-queue "$queue" --out results/exp >"$log" 2>&1
    rc=$?
    cat "$log"
    if [ "$rc" -ne 0 ]; then
      printf '{"pos":%d,"cfg":"%s","queue":%d,"attempt":%d,"rc":%d,"log":"%s","time":"%s"}\n' \
        "$pos" "$cfg" "$queue" "$attempt" "$rc" "$log" "$(date '+%F %T %Z')" >> "$OUT/failures.jsonl"
      echo "STOP: E21 expbench rc=$rc at $cfg; partial output and log are preserved"
      return 6
    fi
    run_dir=$(sed -nE 's/^.*\| (results\/exp\/[^[:space:]]+)[[:space:]]*$/\1/p' "$log" | tail -n 1)
    [ -n "$run_dir" ] && [ -d "$run_dir" ] || { echo "STOP: exact fresh output path not found in $log"; return 7; }
    after_dirs=$(find "results/exp/$cfg" -mindepth 1 -maxdepth 1 -type d -name 'rep*' -printf '%p\n' 2>/dev/null | sort)
    [ "$after_dirs" != "$before_dirs" ] && ! grep -Fxq "$run_dir" <<<"$before_dirs" || { echo "STOP: output path was not newly created: $run_dir"; return 7; }
    live_out=$("$PY" -I exp/e21_live.py "$run_dir" --cfg "$cfg" --pos "$pos" --avail "$launch_avail" --attempt "$attempt" --queue "$queue")
    rc=$?
    echo "$live_out"
    if [ "$rc" -eq 0 ]; then
      printf '{"pos":%d,"cfg":"%s","queue":%d,"attempt":%d,"avail_mb":%d,"run_dir":"%s","status":"ok"}\n' \
        "$pos" "$cfg" "$queue" "$attempt" "$launch_avail" "$run_dir" >> "$SLOTS"
      return 0
    fi
    [ "$rc" -eq 9 ] || { echo "STOP: E21 measurement/contamination gate rc=$rc at $cfg"; return 8; }
    echo "CONTAMINATED: retry only position $pos ($cfg)"
  done
}

run_item e21_A1 1 || exit $?
run_item e21_B1 4 || exit $?
run_item e21_B2 4 || exit $?
run_item e21_A2 1 || exit $?
"$PY" -I exp/e21_preflight.py --verify || exit 4
"$PY" -I exp/e21_analyze.py || exit 9
echo 'E21 ABBA run and saved-data analysis complete.'
