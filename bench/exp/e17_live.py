#!/usr/bin/env python3
"""E17 start-of-run quality gate using the E15 contamination definitions."""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e11_live as L11  # noqa: E402
import e15_live as L15  # noqa: E402

RECS = ROOT / 'results/e17/live_runs.jsonl'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--pos', type=int, required=True)
    ap.add_argument('--avail', type=int, required=True)
    ap.add_argument('--attempt', type=int, required=True)
    a = ap.parse_args()
    d = Path(a.run_dir)
    s = json.loads((d / 'summary.json').read_text())
    others = L11.others_for(d)
    flags = L15.flags_of(s, others)
    rec = dict(cfg=a.cfg, pos=a.pos, attempt=a.attempt, dir=d.name, avail_mb=a.avail,
               status='contaminated' if flags else 'ok', reasons=flags,
               others_user=None if others is None else round(others[0], 3),
               p95=s['lag_p95_ms'], fps=s['proc_fps'], dropped=s['dropped'], job_drop=s['job_drop'],
               tj_max=s['tj_max'], oc_events=s['oc_events'])
    RECS.parent.mkdir(parents=True, exist_ok=True)
    with open(RECS, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print(json.dumps(rec, ensure_ascii=False))
    if flags:
        dst = ROOT / 'results/exp_contaminated/e17' / a.cfg / d.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(dst))
        sys.exit(9)


if __name__ == '__main__':
    main()
