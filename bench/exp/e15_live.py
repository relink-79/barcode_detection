#!/usr/bin/env python3
"""E15 15a 실행 뒤 오염 판정 + 기록 (계획서 plans/E15_cpu_relief_gpu_20261218.md, E13 13e·E14 14d 와 같은 기준). 판정 값은 결과 전에 정했다.
  check <run_dir> --cfg --pos --avail --attempt   expbench 실행 폴더. 오염: oc_events>0, tj_max>60, 실험 외 CPU(others_user)>0.5 코어, 실험 외 CPU 기록 없음. 오염이면 results/exp_contaminated/<cfg>/ 로 옮기고 exit 9.
                                                  e15_base 는 P95 가 11c·E13 범위(e11_mfsx P95 ±10 ms)에 드는지 기록만 한다(판정 아님, 계획서 2절). -> results/e15/runs.jsonl
  window --tag --t0 --t1 [--out FILE]             expbench 가 아닌 실행(오프라인 한 스레드 계측, 확장성 시험)의 시간 구간 [t0, t1](epoch 초)에서 others_cpu 기록을 본다. >0.5 이면 exit 9.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e11_live as L11  # noqa: E402
import e13_live as L13  # noqa: E402

RECS = ROOT / 'results/e15/runs.jsonl'
J = L13.J


def flags_of(s, o):
    fl = []
    if s['oc_events'] > 0:
        fl.append('oc_events>0')
    if s['tj_max'] > 60:
        fl.append('tj_max>60')
    if o is None:
        fl.append('실험 외 CPU 기록 없음')
    elif o[0] > L11.OTH_MAX:
        fl.append(f'others_user>{L11.OTH_MAX}')
    return fl


def cmd_check(a):
    d = Path(a.run_dir)
    s = J(d / 'summary.json')
    o = L11.others_for(d)
    fl = flags_of(s, o)
    lo, hi = L13.p95_range()
    rec = dict(cfg=a.cfg, pos=a.pos, dir=d.name, avail_mb=a.avail, attempt=a.attempt, status='contaminated' if fl else 'ok', reasons='; '.join(fl),
               others_user=None if o is None else round(o[0], 3), others_proc=None if o is None else round(o[1], 3), others_sys=None if o is None else round(o[2], 3),
               p95=round(s['lag_p95_ms'], 2), lag_mean=round(s['lag_mean_ms'], 2), fps=round(s['proc_fps'], 2), drop_pct=s['drop_pct'], job_drop=s['job_drop'], code128=s['unique_code128'],
               power_w=round(s['power_mean_w'], 2), tj_max=s['tj_max'], oc_events=s['oc_events'])
    if a.cfg == 'e15_base':
        rec['p95_range_11c_e13'] = [round(lo, 1), round(hi, 1)]
        rec['p95_in_range'] = bool(lo <= s['lag_p95_ms'] <= hi)
    print(json.dumps(rec, ensure_ascii=False))
    with open(RECS, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    if fl:
        dst = ROOT / 'results/exp_contaminated' / a.cfg
        dst.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(dst / d.name))
        sys.exit(9)


def cmd_window(a):
    lines = L11.OTHERS.read_text(encoding='utf-8').splitlines()
    col = {n: i for i, n in enumerate(lines[0].split(','))}
    v = []
    for ln in lines[1:]:
        f = ln.split(',')
        try:
            t = float(f[col['t']])
            u = float(f[col['others_user']])
        except (ValueError, IndexError, KeyError):
            continue
        if a.t0 + 10 <= t <= a.t1:
            v.append(u)
    mean = float(np.mean(v)) if v else None
    fl = [] if (mean is not None and len(v) >= 3 and mean <= L11.OTH_MAX) else ['others_user>0.5 또는 기록 없음']
    rec = dict(cfg=a.tag, kind='window', status='contaminated' if fl else 'ok', reasons='; '.join(fl), others_user=None if mean is None else round(mean, 3), others_user_max=None if not v else round(max(v), 3), n=len(v))
    print(json.dumps(rec, ensure_ascii=False))
    with open(RECS, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    if fl:
        sys.exit(9)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('check')
    c.add_argument('run_dir')
    c.add_argument('--cfg', required=True)
    c.add_argument('--pos', type=int, default=0)
    c.add_argument('--avail', type=int, default=0)
    c.add_argument('--attempt', type=int, default=1)
    w = sp.add_parser('window')
    w.add_argument('--tag', required=True)
    w.add_argument('--t0', type=float, required=True)
    w.add_argument('--t1', type=float, required=True)
    a = ap.parse_args()
    cmd_check(a) if a.cmd == 'check' else cmd_window(a)
