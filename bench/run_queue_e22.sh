#!/usr/bin/env bash
# E22 five-offset diagnostic only; E20/E21 inputs, source and operating defaults remain pinned.
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
set -o pipefail
cd /home/jetson/cho/bench || exit 1
PY=/home/jetson/cho/bench/venv-lab/bin/python
OUT=results/e22
BASE_ND='grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2'
ORDER=(2 4 0 3 1)
if [ ! -f "$OUT/preflight.json" ]; then "$PY" -I exp/e22_preflight.py --prepare || exit 2; fi
"$PY" -I exp/e22_preflight.py --pin || exit 2
"$PY" -I exp/e22_preflight.py --verify || exit 2
mkdir -p "$OUT/run_logs" "$OUT/step0" "$OUT/precheck"

step0() {
  local tag="$1" tries=0 log rc avail
  while :; do
    tries=$((tries + 1)); log="$OUT/step0/${tag}_check${tries}_$(date +%s%N).log"
    REST=60 /bin/bash exp/e15_step0.sh >"$log" 2>&1; rc=$?
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$rc" -eq 0 ] && [ "$avail" -ge 2800 ]; then
      echo "STEP0 PASS tag=$tag available_mib=$avail log=$log"; STEP0_AVAIL=$avail; return 0
    fi
    echo "STEP0 retry tag=$tag rc=$rc available_mib=$avail log=$log"
    [ "$tries" -lt 30 ] || { echo "STOP: 30 consecutive start checks failed for $tag"; return 3; }
  done
}

precheck_ready=$("$PY" - "$OUT/precheck_attempts.jsonl" <<'PY'
import json,sys
try: rows=[json.loads(x) for x in open(sys.argv[1]) if x.strip()]
except FileNotFoundError: rows=[]
print('yes' if any(r.get('status')=='ready' for r in rows) else 'no')
PY
)
if [ "$precheck_ready" != yes ]; then
  step0 actual_preparation || exit $?
  precheck_log="$OUT/run_logs/precheck_$(date +%s).log"
  timeout --signal=TERM --kill-after=10s 1200 "$PY" -I exp/e22_precheck.py >"$precheck_log" 2>&1
  precheck_rc=$?; cat "$precheck_log"
  [ "$precheck_rc" -eq 0 ] || { echo "STOP: E22 actual/mock preparation failed rc=$precheck_rc"; exit 4; }
fi
if [ -f "$OUT/precheck/mock_report_checks.json" ]; then
  "$PY" - "$OUT/precheck/mock_report_checks.json" <<'PY'
import json,sys
assert json.load(open(sys.argv[1])).get('status')=='passed'
PY
else
  "$PY" -I exp/e22_mockcheck.py >"$OUT/run_logs/mock_report_check.log" 2>&1 || { cat "$OUT/run_logs/mock_report_check.log"; echo 'STOP: E22 full-length mock report check failed'; exit 4; }
fi
cat "$OUT/run_logs/mock_report_check.log" 2>/dev/null || true
"$PY" -I exp/e22_preflight.py --verify || exit 4

slot=0
run_item() {
  local offset="$1" slot="$2" cfg="e22_s$1" attempt=0 rc log run_dir before_dirs after_dirs live_out avail cmd_json
  attempt=$("$PY" - "$OUT/order.jsonl" "$slot" <<'PY'
import json,sys
try: rows=[json.loads(x) for x in open(sys.argv[1]) if x.strip()]
except FileNotFoundError: rows=[]
print(sum(r.get('pos')==int(sys.argv[2]) for r in rows))
PY
)
  while :; do
    attempt=$((attempt + 1))
    [ "$attempt" -le 3 ] || { echo "STOP: three contaminated attempts at position $slot (s=$offset)"; return 5; }
    "$PY" -I exp/e22_preflight.py --verify || return 4
    step0 "p${slot}_${cfg}_a${attempt}" || return $?
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$avail" -lt 2800 ]; then
      echo "Immediate available RAM $avail MiB < 2800 MiB; repeat step0 without consuming an attempt"
      attempt=$((attempt - 1)); continue
    fi
    log="$OUT/run_logs/${cfg}_a${attempt}.log"
    before_dirs=$(find "results/exp/$cfg" -mindepth 1 -maxdepth 1 -type d -name 'rep*' -printf '%p\n' 2>/dev/null | sort)
    cmd_json=$("$PY" - "$cfg" "$offset" "$BASE_ND" <<'PY'
import json,sys
cfg,offset,nd=sys.argv[1],int(sys.argv[2]),sys.argv[3]
print(json.dumps(dict(name=cfg,mode='direct',nd=nd,workers=3,queue=4,qpolicy='drop_oldest',fps=30,reps=1,cooldown=58,
 dump_obs=True,motion='post',e20='assist',e20_offset=offset,e21_queue=4,out='results/exp'),ensure_ascii=False))
PY
)
    printf '{"pos":%d,"offset":%d,"cfg":"%s","queue":4,"attempt":%d,"avail_mb":%d,"plan_sha256":"a612b419db5377340a0273ba68f728fe8f0d4903d26643765a7a3bed54b6c56b","command_config":%s,"time":"%s"}\n' \
      "$slot" "$offset" "$cfg" "$attempt" "$avail" "$cmd_json" "$(date '+%F %T %Z')" >> "$OUT/order.jsonl"
    echo "RUN pos=$slot offset=$offset cfg=$cfg attempt=$attempt avail_mib=$avail log=$log"
    timeout --signal=TERM --kill-after=10s 600 "$PY" -I exp/e21_expbench.py --name "$cfg" --mode direct --nd "$BASE_ND" \
      --workers 3 --queue 4 --qpolicy drop_oldest --fps 30 --reps 1 --cooldown 58 --dump-obs --motion post \
      --e20 assist --e20-offset "$offset" --e21-queue 4 --out results/exp >"$log" 2>&1
    rc=$?; cat "$log"
    if [ "$rc" -ne 0 ]; then
      printf '{"pos":%d,"offset":%d,"cfg":"%s","attempt":%d,"rc":%d,"log":"%s","time":"%s"}\n' \
        "$slot" "$offset" "$cfg" "$attempt" "$rc" "$log" "$(date '+%F %T %Z')" >> "$OUT/failures.jsonl"
      echo "STOP: expbench rc=$rc; partial results and logs are preserved"; return 6
    fi
    run_dir=$(sed -nE 's/^.*\| (results\/exp\/[^[:space:]]+)[[:space:]]*$/\1/p' "$log" | tail -n 1)
    [ -n "$run_dir" ] && [ -d "$run_dir" ] || { echo "STOP: exact fresh output path not found in $log"; return 7; }
    after_dirs=$(find "results/exp/$cfg" -mindepth 1 -maxdepth 1 -type d -name 'rep*' -printf '%p\n' 2>/dev/null | sort)
    [ "$after_dirs" != "$before_dirs" ] && ! grep -Fxq "$run_dir" <<<"$before_dirs" || { echo "STOP: output path not newly created: $run_dir"; return 7; }
    live_out=$("$PY" -I exp/e22_live.py "$run_dir" --cfg "$cfg" --offset "$offset" --avail "$avail" --attempt "$attempt")
    rc=$?; echo "$live_out"
    if [ "$rc" -eq 0 ]; then
      status=$("$PY" -c 'import json,sys; print(json.loads(sys.stdin.read())["status"])' <<<"$live_out")
      printf '{"pos":%d,"offset":%d,"cfg":"%s","queue":4,"attempt":%d,"avail_mb":%d,"run_dir":"%s","status":"%s"}\n' \
        "$slot" "$offset" "$cfg" "$attempt" "$avail" "$run_dir" "$status" >> "$OUT/slots.jsonl"
      return 0
    fi
    [ "$rc" -eq 9 ] || { printf '{"pos":%d,"offset":%d,"cfg":"%s","attempt":%d,"status":"measurement_error","reason":%s}\n' "$slot" "$offset" "$cfg" "$attempt" "$(printf '%s' "$live_out" | "$PY" -c 'import json,sys; print(json.dumps(sys.stdin.read()))')" >> "$OUT/failures.jsonl"; echo "STOP: E22 integrity/environment gate rc=$rc"; return 8; }
    echo "CONTAMINATED: preserving and repeating only position $slot (s=$offset)"
  done
}

slot=0
for offset in "${ORDER[@]}"; do
  slot=$((slot + 1))
  completed=$("$PY" - "$OUT/slots.jsonl" "$slot" "$offset" <<'PY'
import json,sys
try: rows=[json.loads(x) for x in open(sys.argv[1]) if x.strip()]
except FileNotFoundError: rows=[]
print('yes' if any(r.get('pos')==int(sys.argv[2]) and r.get('offset')==int(sys.argv[3]) for r in rows) else 'no')
PY
)
  if [ "$completed" = yes ]; then echo "SKIP completed slot $slot offset=$offset"; continue; fi
  run_item "$offset" "$slot" || exit $?
done
"$PY" -I exp/e22_preflight.py --verify || exit 4
"$PY" -I exp/e22_analyze.py || exit 9
echo 'E22 five-offset run and saved-data analysis complete.'
