#!/usr/bin/env python3
"""E23 per-run integrity and environment gate."""
import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results/e23'
sys.path.insert(0, str(ROOT / 'exp'))
import e11_live as L11
import e15_live as L15
import e22_live as E22L
from e23_aux import eligibility


def j(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def jl(path): return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


def validate(d, cfg, offset, pos, avail, attempt=1):
    d = Path(d).resolve()
    exp = (ROOT / 'results/exp').resolve()
    if not d.is_relative_to(exp) or d.parent.name != cfg:
        raise ValueError(f'run path is not isolated under E23 config: {d}')
    base = E22L.validate(d, cfg, offset, mock=True)
    config = j(OUT / 'config.json')
    ledger = jl(OUT / 'order.jsonl')
    rows = [x for x in ledger if x.get('cfg') == cfg and x.get('offset') == offset and x.get('pos') == pos and x.get('attempt') == attempt]
    if len(rows) != 1:
        raise ValueError('E23 invocation is missing or duplicated in order ledger')
    item = rows[0]
    expected = dict(config['run_args'], name=cfg, e20_offset=offset, entrypoint='exp/e23_expbench.py')
    if item.get('plan_sha256') != config['plan_sha256'] or item.get('command_config') != expected:
        raise ValueError('E23 plan hash or recorded benchmark arguments do not match')

    aux = jl(d / 'e21_aux.jsonl')
    boxes = jl(d / 'e23_boxes.jsonl')
    skips = jl(d / 'e23_skips.jsonl')
    pixels = jl(d / 'e23_pixels.jsonl')
    samples = jl(d / 'e23_decode_samples.jsonl')
    snapshots = jl(d / 'e23_snapshots.jsonl')
    if any(not (d / name).is_file() for name in ('e23_boxes.jsonl','e23_skips.jsonl','e23_pixels.jsonl','e23_decode_samples.jsonl','e23_snapshots.jsonl')):
        raise ValueError('E23 evidence file is missing')
    exp_boxes = {(int(r['k']), i) for r in aux for i, _ in enumerate(r.get('detection_boxes') or [])}
    box_keys = [(int(r['k']), int(r['box_index'])) for r in boxes]
    if len(box_keys) != len(set(box_keys)) or set(box_keys) != exp_boxes:
        raise ValueError('E23 box records do not map one-to-one to detected boxes')
    if skips != [r for r in boxes if r.get('status') == 'skipped']:
        raise ValueError('E23 skip file does not match per-box records')

    snap_by = {int(r['k']): r for r in snapshots}
    if len(snapshots) != E22L.N or set(snap_by) != set(range(E22L.N)):
        raise ValueError('E23 basic snapshots do not cover every completed base frame')
    if len(snap_by) != len(snapshots) or len({r['sequence'] for r in snapshots}) != len(snapshots):
        raise ValueError('E23 basic snapshots contain duplicate keys or sequences')
    if [r['sequence'] for r in snapshots] != sorted(r['sequence'] for r in snapshots):
        raise ValueError('E23 snapshot publication sequence is not monotonic')
    aux_by = {int(r['k']): r for r in aux}
    for req in aux:
        if req.get('decode_status') != 'completed':
            continue
        k = int(req['k'])
        q = req.get('e23_snapshot_queried_at')
        if q is None or req.get('e23_snapshot_count') is None:
            raise ValueError(f'E23 snapshot query record missing at key {k}')
        snap = snap_by.get(k)
        if req.get('e23_snapshot_sequence') is None:
            if snap is not None and snap['published_at'] <= q:
                raise ValueError(f'E23 missed an already published snapshot at key {k}')
            if any(r['k'] == k and r['status'] == 'skipped' for r in boxes):
                raise ValueError(f'E23 skipped without a visible basic snapshot at key {k}')
        elif snap is None or snap['sequence'] != req['e23_snapshot_sequence'] or snap['published_at'] > q:
            raise ValueError(f'E23 query snapshot does not match publication at key {k}')
        elif req['e23_snapshot_count'] != len(snap['points']):
            raise ValueError(f'E23 query snapshot point count mismatch at key {k}')
    for b in boxes:
        if b['status'] == 'skipped':
            k = int(b['k']); snap = snap_by.get(k)
            req = aux_by[k]
            if not b.get('pixel_sha256') or snap is None or b.get('snapshot_sequence') != snap['sequence']:
                raise ValueError(f'E23 skip evidence is incomplete at {(k,b["box_index"])}')
            recomputed = eligibility(aux_by[k]['detection_boxes'], [
                (x['text'], x['center'][0], x['center'][1]) for x in snap['points']])[int(b['box_index'])]
            if not recomputed['eligible'] or recomputed != b['decision']:
                raise ValueError(f'E23 skip eligibility evidence mismatch at {(k,b["box_index"])}')

    px_by = {int(r['k']): r for r in pixels}
    if len(px_by) != len(pixels):
        raise ValueError('More than one whole-frame hash was recorded for a key')
    expected_refs = {(int(r['k']), int(r['box_index']), 'skip') for r in skips}
    expected_refs |= {(int(r['k']), int(r['box_index']), 'sample') for r in samples}
    recorded_refs = set()
    for px in pixels:
        if px.get('byte_order') != 'BGR row-major C' or len(px.get('sha256','')) != 64:
            raise ValueError(f'Invalid whole-frame hash metadata at key {px.get("k")}')
        for ref in px.get('references', []):
            recorded_refs.add((int(ref['k']), int(ref['box_index']), ref['kind']))
    if recorded_refs != expected_refs:
        raise ValueError('Whole-frame hash references do not exactly cover skips and decode samples')
    for sample in samples:
        px = px_by.get(int(sample['k']))
        if px is None or sample.get('pixel_sha256') != px['sha256']:
            raise ValueError(f'Decode sample lacks its linked full-frame hash at {(sample["k"],sample["box_index"])}')
    decoded = sorted((int(r['decoded_ordinal']), int(r['k']), int(r['box_index'])) for r in boxes if r.get('decoded_ordinal') is not None)
    wanted_samples = [(n,k,bi) for n,k,bi in decoded if n % 20 == 0]
    got_samples = sorted((int(r['ordinal']),int(r['k']),int(r['box_index'])) for r in samples)
    if got_samples != wanted_samples:
        raise ValueError('E23 every-twentieth decoded-box sample schedule mismatch')
    summary = j(d / 'e21_aux_summary.json').get('e23')
    if summary is None or summary.get('normal_skips') != len(skips) or summary.get('pixel_frames') != len(pixels):
        raise ValueError('E23 summary counts do not match evidence rows')
    if summary.get('detected_boxes') != len(boxes):
        raise ValueError('E23 detected box denominator does not match per-box outcomes')

    s = j(d / 'summary.json')
    if not (d / 'tegrastats.log').is_file():
        raise ValueError('tegrastats missing')
    others = L11.others_for(d)
    flags = L15.flags_of(s, others)
    if others is None:
        flags.append('external CPU sample window missing')
    if avail < 2800:
        flags.append('launch available RAM < 2800 MiB')
    avail_now = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) // 1024
    complete = all(x['exact'] for x in base['completion']['stages'].values()) and not base['base_missing']
    status = 'contaminated' if flags else ('ok' if complete and not s.get('dropped') and not s.get('job_drop') and not summary['box_failures'] else 'valid_failure')
    rec = dict(cfg=cfg, offset=offset, pos=pos, attempt=attempt, run_dir=d.relative_to(ROOT).as_posix(),
        avail_mb=avail, status=status, reasons=flags, external_cpu=None if others is None else round(others[0],3),
        external_samples=None if others is None else others[3], base_gate=base, e23_summary=summary,
        box_status_counts=dict(Counter(r['status'] for r in boxes)), skips=len(skips), pixels=len(pixels), samples=len(samples),
        base_p95_ms=s.get('lag_p95_ms'), base_fps=s.get('proc_fps'), tj_max=s.get('tj_max'),
        oc_events=s.get('oc_events'), current_available_mb=avail_now)
    if flags:
        dst = ROOT/'results/exp_contaminated/e23'/cfg/d.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(dst))
        rec['contaminated_dir'] = dst.relative_to(ROOT).as_posix()
    with (OUT/'attempts.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(rec,ensure_ascii=False)+'\n')
    print(json.dumps(rec,ensure_ascii=False))
    return rec


def main():
    p=argparse.ArgumentParser()
    p.add_argument('run_dir'); p.add_argument('--cfg',required=True); p.add_argument('--offset',type=int,choices=range(5),required=True)
    p.add_argument('--pos',type=int,choices=range(1,6),required=True); p.add_argument('--avail',type=int,required=True); p.add_argument('--attempt',type=int,default=1)
    a=p.parse_args()
    try: rec=validate(a.run_dir,a.cfg,a.offset,a.pos,a.avail,a.attempt)
    except Exception as exc:
        print(json.dumps(dict(status='measurement_error',reason=f'{type(exc).__name__}: {exc}'),ensure_ascii=False)); raise SystemExit(10)
    raise SystemExit(9 if rec['status']=='contaminated' else 0)


if __name__=='__main__': main()
