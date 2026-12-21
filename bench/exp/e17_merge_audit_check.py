#!/usr/bin/env python3
"""Exercise E17's completion audit against real and deliberately corrupted rows."""
import json
import sys
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e17_merge_audit import audit  # noqa: E402

ROOT = HERE.parent
BASE = ROOT / 'results/exp/e15e_a1/rep1-20261219-185238'
RUN = ROOT / 'results/exp/e17_smoke_M20b/rep1-20261219-204921'
REPORT = ROOT / 'results/e17/m_smoke_check.json'
N = 600


def jl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s]


def observations(path):
    raw = json.loads(Path(path).read_text())
    return {text: sorted((int(k), float(x), float(y)) for k, x, y in items if int(k) < N)
            for text, items in raw.items() if any(int(r[0]) < N for r in items)}


def selection_records(path):
    return sorted((int(r['k']), int(r['seq']), tuple(r['box'])) for r in jl(path) if int(r['k']) < N)


def requests(path):
    out = []
    for r in jl(path):
        if int(r['k']) >= N:
            continue
        outs = [(int(o['k']), int(o['seq']), tuple(o['roi']), o['fmt'], o['text'],
                 None if o.get('c') is None else tuple(o['c'])) for o in r['outputs']]
        out.append((int(r['k']), int(r['seq']), tuple(r['roi']), bool(r['dropped']), r['error'], outs))
    return sorted(out)


def motion(path):
    return [tuple(r[k] for k in ('k', 'dx', 'dy', 'resp', 'cum'))
            for r in csv.DictReader(open(path)) if int(r['k']) < N]


def first_frames(path):
    return {r['text']: int(r['first_frame']) for r in json.loads(Path(path).read_text())
            if '128' in r['format'] and int(r['first_frame']) < N}


def main():
    sel_rows, rows = jl(RUN / 'fb_sel.jsonl'), jl(RUN / 'fb_async.jsonl')
    summary = json.loads((RUN / 'summary.json').read_text())
    real = audit(sel_rows, rows)
    assert real['passed'], real
    assert summary['fb_merge']['request_audit']['passed']
    comparisons = dict(frames=summary['processed'] == N and summary['dropped'] == summary['job_drop'] == 0,
                       requests=summary['fb_async']['requests'] == summary['fb_async']['completed'] == len(rows)
                                and summary['fb_async']['dropped'] == summary['fb_async']['errors'] == 0,
                       merged=summary['fb_merge']['unresolved_frames'] == 0 and len(jl(RUN / 'fb_merge.jsonl')) == N,
                       selection_equal=selection_records(BASE / 'fb_sel.jsonl') == selection_records(RUN / 'fb_sel.jsonl'),
                       outputs_equal=requests(BASE / 'fb_async.jsonl') == requests(RUN / 'fb_async.jsonl'),
                       observations_equal=observations(BASE / 'obs.json') == observations(RUN / 'obs.json'),
                       motion_equal=motion(BASE / 'motion.csv') == motion(RUN / 'motion.csv'),
                       first_frames_equal=first_frames(BASE / 'codes.json') == first_frames(RUN / 'codes.json'),
                       full_fps=round(summary['proc_fps']) == 30)
    assert all(comparisons.values()), comparisons
    cases = {}
    cases['missing'] = audit(sel_rows, rows[:-1])
    cases['duplicate'] = audit(sel_rows, rows + [rows[0]])
    changed = json.loads(json.dumps(rows))
    changed[0]['roi'][0] += 1
    cases['coordinate'] = audit(sel_rows, changed)
    changed = json.loads(json.dumps(rows))
    changed[0]['merged'] = changed[0]['merge_start'] - 0.001
    cases['time_reversal'] = audit(sel_rows, changed)
    assert cases['missing']['missing'] == 1
    assert cases['duplicate']['duplicates'] == 1
    assert cases['coordinate']['roi_mismatches'] == 1
    assert cases['time_reversal']['time_reversals'] == 1
    report = json.loads(REPORT.read_text())
    waits = sorted(r['queue_wait_ms'] for r in rows)
    merges = sorted(r['merge_ms'] for r in rows)
    p95 = lambda values: values[int(0.95 * (len(values) - 1))] if values else None
    report.update(run=str(RUN), processed=summary['processed'], requests=summary['fb_async']['requests'],
                  successful_requests=sum(bool(r['outputs']) for r in rows), queue_wait_p95_ms=p95(waits),
                  merge_p95_ms=p95(merges), checks=comparisons)
    report['completion_audit'] = real
    report['corruption_self_checks'] = {
        k: dict(passed=not v['passed'], detected=dict(missing=v['missing'], duplicates=v['duplicates'],
                    roi_mismatches=v['roi_mismatches'], time_reversals=v['time_reversals']), examples=v['examples'])
        for k, v in cases.items()}
    REPORT.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(dict(real=real, comparisons=comparisons, self_checks=report['corruption_self_checks']), indent=1))


if __name__ == '__main__':
    main()
