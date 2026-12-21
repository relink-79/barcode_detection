#!/usr/bin/env bash
# E20 measured queue: 20a gate, then conditional five-pair 20b.
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
OUT=results/e20
PLAN_SHA=b5d095cd8e56be8c4e79405f97536ae2a32f706af38919e320b19ecd7aa3c317
BASE_ND='grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2'
C_ND="$BASE_ND;fb=zr;fbk=2;fbsel=randf;fbasync=1;fbq=16;fbthreads=1;fbextra=0"
ORDER=$OUT/order.jsonl
SLOTS=$OUT/slots.jsonl
ATTEMPTS=$OUT/attempts.jsonl

[ "$(sha256sum plans/E20_inventory_yolo_20261220.md | cut -d' ' -f1)" = "$PLAN_SHA" ] || { echo 'E20 plan hash mismatch'; exit 2; }
"$PY" -I exp/e20_preflight.py --verify || exit 2
[ ! -e "$ORDER" ] && [ ! -e "$SLOTS" ] && [ ! -e "$ATTEMPTS" ] || { echo 'E20 run manifest already exists; refusing duplicate run'; exit 2; }
for cfg in e20_20a_B e20_20a_D0 e20_20a_G0 e20_20b_1_C e20_20b_1_G0 \
           e20_20b_2_C e20_20b_2_G1 e20_20b_3_C e20_20b_3_G2 \
           e20_20b_4_C e20_20b_4_G3 e20_20b_5_C e20_20b_5_G4; do
  [ ! -e "results/exp/$cfg" ] || { echo "Existing E20 run path: results/exp/$cfg"; exit 2; }
done
[ ! -e results/exp_contaminated/e20 ] || { echo 'Existing E20 contamination path; refusing duplicate run'; exit 2; }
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

step0 actual_frame_precheck || exit $?
precheck_log="$OUT/run_logs/precheck_actual.log"
timeout --signal=TERM --kill-after=10s 600 "$PY" -I exp/e20_precheck.py --out "$OUT/precheck_actual.json" >"$precheck_log" 2>&1
precheck_rc=$?
cat "$precheck_log"
[ "$precheck_rc" -eq 0 ] || { echo "STOP: E20 actual-frame precheck rc=$precheck_rc"; exit 4; }
"$PY" -I exp/e20_preflight.py --verify --require-precheck || exit 4

pos=0
run_item() {
  local stage="$1" cfg="$2" mode="$3" offset="$4" nd="$5" common="$6" e20_mode="$3"
  [ "$mode" = C ] && e20_mode=c
  pos=$((pos + 1))
  local attempt=0 rc log run_dir before_dirs after_dirs live_out
  while :; do
    attempt=$((attempt + 1))
    [ "$attempt" -le 3 ] || { echo "STOP: three contaminated attempts at position $pos ($cfg)"; return 5; }
    "$PY" -I exp/e20_preflight.py --verify --require-precheck || return 4
    step0 "p${pos}_${cfg}_a${attempt}" || return $?
    local launch_avail
    launch_avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$launch_avail" -lt 2800 ]; then
      echo "Immediate memory check $launch_avail MiB < 2800; repeating step0 without consuming a run attempt"
      attempt=$((attempt - 1))
      continue
    fi
    log="$OUT/run_logs/${cfg}_a${attempt}.log"
    before_dirs=$(find "results/exp/$cfg" -mindepth 1 -maxdepth 1 -type d -name 'rep*' -printf '%p\n' 2>/dev/null | sort)
    printf '{"pos":%d,"stage":"%s","cfg":"%s","mode":"%s","offset":%d,"attempt":%d,"avail_mb":%d,"time":"%s"}\n' \
      "$pos" "$stage" "$cfg" "$mode" "$offset" "$attempt" "$launch_avail" "$(date '+%F %T %Z')" >> "$ORDER"
    echo "RUN pos=$pos stage=$stage cfg=$cfg mode=$mode offset=$offset attempt=$attempt avail_mb=$launch_avail log=$log"
    timeout --signal=TERM --kill-after=10s 600 "$PY" -I exp/expbench.py --name "$cfg" --mode direct --nd "$nd" \
      --workers 3 --queue 4 --qpolicy drop_oldest --fps 30 --reps 1 --cooldown 58 \
      --dump-obs --motion post --e20 "$e20_mode" --e20-offset "$offset" --out results/exp $common >"$log" 2>&1
    rc=$?
    cat "$log"
    if [ "$rc" -ne 0 ]; then
      printf '{"pos":%d,"stage":"%s","cfg":"%s","mode":"%s","offset":%d,"attempt":%d,"rc":%d,"log":"%s","time":"%s"}\n' \
        "$pos" "$stage" "$cfg" "$mode" "$offset" "$rc" "$log" "$(date '+%F %T %Z')" >> "$OUT/failures.jsonl"
      echo "STOP: expbench rc=$rc at $cfg; partial output and log are preserved"
      return 6
    fi
    run_dir=$(sed -nE 's/^.*\| (results\/exp\/[^[:space:]]+)[[:space:]]*$/\1/p' "$log" | tail -n 1)
    [ -n "$run_dir" ] && [ -d "$run_dir" ] || { echo "STOP: exact fresh output path not found in $log"; return 7; }
    after_dirs=$(find "results/exp/$cfg" -mindepth 1 -maxdepth 1 -type d -name 'rep*' -printf '%p\n' 2>/dev/null | sort)
    [ "$after_dirs" != "$before_dirs" ] && ! grep -Fxq "$run_dir" <<<"$before_dirs" || { echo "STOP: output path was not newly created: $run_dir"; return 7; }
    live_out=$("$PY" -I exp/e20_live.py "$run_dir" --cfg "$cfg" --pos "$pos" --avail "$launch_avail" \
      --attempt "$attempt" --mode "$mode" --offset "$offset")
    rc=$?
    echo "$live_out"
    if [ "$rc" -eq 0 ]; then
      printf '{"pos":%d,"stage":"%s","cfg":"%s","mode":"%s","offset":%d,"attempt":%d,"avail_mb":%d,"run_dir":"%s"}\n' \
        "$pos" "$stage" "$cfg" "$mode" "$offset" "$attempt" "$launch_avail" "$run_dir" >> "$SLOTS"
      return 0
    fi
    [ "$rc" -eq 9 ] || { echo "STOP: E20 contamination gate rc=$rc at $cfg"; return 8; }
    echo "CONTAMINATED: retry only position $pos ($cfg); moved output is logged in attempts.jsonl"
  done
}

run_item 20a e20_20a_B base 0 "$BASE_ND" '' || exit $?
"$PY" -I exp/e20_analyze.py --stage B || exit 9
b_ok=$("$PY" -I -c 'import json; print(json.load(open("results/e20/baseline_gate.json"))["baseline_B_qualified"])')
[ "$b_ok" = True ] || { echo 'STOP: B baseline is not qualified'; exit 9; }

run_item 20a e20_20a_D0 det 0 "$BASE_ND" '' || exit $?
run_item 20a e20_20a_G0 assist 0 "$BASE_ND" '' || exit $?
"$PY" -I exp/e20_analyze.py --stage 20a || exit 9
proceed=$("$PY" -I -c 'import json; print(json.load(open("results/e20/report.json"))["proceed_20b"])')
[ "$proceed" = True ] || { echo '20a gate failed; 20b was not started'; exit 0; }

run_item 20b e20_20b_1_C C 0 "$C_ND" '--e15 --e17 --e17-immediate-merge' || exit $?
run_item 20b e20_20b_1_G0 assist 0 "$BASE_ND" '' || exit $?
run_item 20b e20_20b_2_G1 assist 1 "$BASE_ND" '' || exit $?
run_item 20b e20_20b_2_C C 0 "$C_ND" '--e15 --e17 --e17-immediate-merge' || exit $?
run_item 20b e20_20b_3_C C 0 "$C_ND" '--e15 --e17 --e17-immediate-merge' || exit $?
run_item 20b e20_20b_3_G2 assist 2 "$BASE_ND" '' || exit $?
run_item 20b e20_20b_4_G3 assist 3 "$BASE_ND" '' || exit $?
run_item 20b e20_20b_4_C C 0 "$C_ND" '--e15 --e17 --e17-immediate-merge' || exit $?
run_item 20b e20_20b_5_C C 0 "$C_ND" '--e15 --e17 --e17-immediate-merge' || exit $?
run_item 20b e20_20b_5_G4 assist 4 "$BASE_ND" '' || exit $?
"$PY" -I exp/e20_analyze.py --stage 20b || exit 9
echo 'E20 conditional run queue complete.'
