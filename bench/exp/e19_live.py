#!/usr/bin/env python3
"""E19 environment contamination gate and attempt log."""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results/e19'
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
    ap.add_argument('--extra', type=int, choices=(0, 1, 2), required=True)
    a = ap.parse_args()
    d = Path(a.run_dir).resolve()
    exp_root = (ROOT / 'results/exp').resolve()
    if not d.is_relative_to(exp_root) or d.parent.name != a.cfg or not (d / 'summary.json').is_file():
        raise SystemExit(f'not a complete E19 exp result path: {d}')
    summary = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
    others = L11.others_for(d)
    flags = L15.flags_of(summary, others)
    rec = dict(cfg=a.cfg, group=int(a.cfg.split('_')[1]), pos=a.pos, attempt=a.attempt, extra_cap=a.extra,
               run_dir=d.relative_to(ROOT).as_posix(), avail_mb=a.avail, queue=4, immediate_merge=True,
               status='contaminated' if flags else 'ok', reasons=flags,
               others_user=None if others is None else round(others[0], 3),
               others_samples=None if others is None else others[3],
               p95=summary['lag_p95_ms'], fps=summary['proc_fps'], dropped=summary['dropped'],
               job_drop=summary['job_drop'], tj_max=summary['tj_max'], oc_events=summary['oc_events'])
    if flags:
        dst = ROOT / 'results/exp_contaminated/e19' / a.cfg / d.name
        if dst.exists():
            raise SystemExit(f'contaminated destination already exists: {dst}')
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(dst))
        rec['contaminated_dir'] = dst.relative_to(ROOT).as_posix()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'attempts.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    if flags:
        raise SystemExit(9)


if __name__ == '__main__':
    main()
