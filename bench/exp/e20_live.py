#!/usr/bin/env python3
"""E20-only environmental contamination gate and attempt ledger."""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results/e20'
sys.path.insert(0, str(HERE))
import e11_live as L11  # noqa: E402
import e15_live as L15  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--pos', type=int, required=True)
    ap.add_argument('--avail', type=int, required=True)
    ap.add_argument('--attempt', type=int, required=True)
    ap.add_argument('--mode', choices=('base', 'det', 'assist', 'C'), required=True)
    ap.add_argument('--offset', type=int, choices=range(5), default=0)
    a = ap.parse_args()
    d = Path(a.run_dir).resolve()
    exp_root = (ROOT / 'results/exp').resolve()
    if not d.is_relative_to(exp_root) or d.parent.name != a.cfg or not (d/'summary.json').is_file():
        raise SystemExit(f'not a complete E20 exp result path: {d}')
    s = json.loads((d/'summary.json').read_text(encoding='utf-8'))
    others = L11.others_for(d)
    flags = L15.flags_of(s, others)
    rec = dict(cfg=a.cfg, pos=a.pos, attempt=a.attempt, mode=a.mode, offset=a.offset,
               run_dir=d.relative_to(ROOT).as_posix(), avail_mb=a.avail,
               status='contaminated' if flags else 'ok', reasons=flags,
               others_user=None if others is None else round(others[0], 3),
               others_samples=None if others is None else others[3],
               p95=s['lag_p95_ms'], fps=s['proc_fps'], dropped=s['dropped'],
               job_drop=s['job_drop'], tj_max=s['tj_max'], oc_events=s['oc_events'])
    if flags:
        dst = ROOT / 'results/exp_contaminated/e20' / a.cfg / d.name
        if dst.exists():
            raise SystemExit(f'contaminated destination already exists: {dst}')
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(dst))
        rec['contaminated_dir'] = dst.relative_to(ROOT).as_posix()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'attempts.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False)+'\n')
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    if flags:
        raise SystemExit(9)


if __name__ == '__main__':
    main()
