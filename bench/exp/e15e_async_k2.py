#!/usr/bin/env python3
"""E15e fixed k=2 source and deterministic fallback merge precheck."""
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results/e15/async_k2'
E14 = ROOT / 'results/e14/offline/Zrrandf_2.json'
E15 = ROOT / 'results/e15/check/zr2c_off.json'
B = ROOT / 'results/exp/e15_base/rep1-20261218-183612'
R = ROOT / 'results/exp/e15_l2_r1/rep1-20261219-064322'
A = ROOT / 'results/exp/e15_l2_a2_ref/rep1-20261219-070517'


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def obs_map(path):
    raw = read_json(path)
    result = {}
    duplicates = 0
    for text, rows in raw.items():
        for k, x, y in rows:
            key = (int(k), text)
            duplicates += key in result
            result[key] = (round(float(x), 1), round(float(y), 1))
    return result, duplicates


def put(state, key, center, rank):
    old = state.get(key)
    if old is None or rank >= old[1]:
        state[key] = (center, rank)


def merge_events(events):
    state = {}
    for rank, key, center in events:
        put(state, key, center, rank)
    return {key: value[0] for key, value in state.items()}


def main():
    e14, e15 = read_json(E14), read_json(E15)
    assert e14['k'] == 2 and '2' in e14['name'] and len(e14['sel_log']) == 8608 and len(e14['fb_log']) == 212
    assert 'zr2' in e15['name'] and 'fbk=2' in e15['spec'] and len(e15['frames']) == 4337 and len(e15['sel']) == 8608 and len(e15['obs']) == 212

    source_sel = [(int(r[0]), tuple(map(int, r[1:5]))) for r in e14['sel_log']]
    combined_sel = [(int(r[0]), tuple(map(int, r[1]))) for r in e15['sel']]
    assert source_sel == combined_sel, 'E14 direct k=2 selection rows differ from E15 combined rows'
    source_obs = {(int(r['k']), tuple(r['roi']), r['text']): tuple(r['c']) for r in e14['fb_log']}
    combined_obs = {(int(r[0]), tuple(r[1]), r[2]): tuple(r[3]) for r in e15['obs']}
    assert source_obs == combined_obs, 'E14 direct k=2 fallback outputs differ from E15 combined rows'

    sel_seq = {}
    next_seq = defaultdict(int)
    for k, roi in source_sel:
        key = (k, roi)
        assert key not in sel_seq, f'duplicate selected ROI {key}'
        sel_seq[key] = next_seq[k]
        next_seq[k] += 1
    requests = read_jsonl(A / 'fb_async.jsonl')
    a_sel = read_jsonl(A / 'fb_sel.jsonl')
    a_obs = read_jsonl(A / 'fb_obs.jsonl')
    assert len(requests) == len(a_sel) == 8608 and not any(r['dropped'] or r['error'] for r in requests)
    assert [(int(r['k']), tuple(r['box'])) for r in a_sel] == source_sel, 'saved async selection order differs from direct k=2 source'
    request_rows = []
    output_by_request = defaultdict(list)
    matched_sel = set()
    for r in requests:
        key = (int(r['k']), tuple(r['roi']))
        assert key in sel_seq, f'async request missing from selected source: {key}'
        seq = sel_seq[key]
        assert (key, seq) not in matched_sel, f'duplicate async request: {key}'
        matched_sel.add((key, seq))
        for o in r['outputs']:
            output_by_request[(key[0], seq)].append(o)
        request_rows.append((key[0], seq, r))
    assert len(matched_sel) == 8608 and len(request_rows) == 8608
    assert len(a_obs) == sum(len(r['outputs']) for r in requests)
    for o in a_obs:
        key = (int(o['k']), tuple(o['roi']))
        assert key in sel_seq and o.get('c') is not None
        seq = sel_seq[key]
        assert any(x['text'] == o['text'] and tuple(x['c']) == tuple(o['c']) for x in output_by_request[(key[0], seq)])

    base, base_dups = obs_map(B / 'obs.json')
    r1, r_dups = obs_map(R / 'obs.json')
    events = []
    for (k, text), center in base.items():
        events.append(((0, -1, -1), (k, text), center))
    successful = 0
    for k, seq, row in request_rows:
        for o in row['outputs']:
            if o['c'] is not None:
                events.append(((1, k, seq), (k, o['text']), tuple(round(float(v), 1) for v in o['c'])))
                successful += 1
    forward = merge_events(events)
    reverse = merge_events(reversed(events))
    rotated = merge_events(events[len(events) // 3:] + events[:len(events) // 3])
    assert forward == reverse == rotated, 'arrival order changes deterministic merge result'
    assert forward == r1, f'B + async fallback does not reconstruct R1: mismatched keys={len(set(forward)^set(r1))}, centers={sum(forward.get(k)!=r1.get(k) for k in set(forward)&set(r1))}'

    off_frames = {k: {row[0] for row in values} for k, values in enumerate(e15['frames'])}
    merged_frames = defaultdict(set)
    for k, text in forward:
        merged_frames[k].add(text)
    frame_text_mismatch = [(k, off_frames[k], merged_frames.get(k, set())) for k in range(4337) if off_frames[k] != merged_frames.get(k, set())]
    assert not frame_text_mismatch, f'final frame strings differ from offline k=2 rows: {frame_text_mismatch[:3]}'

    codes = read_json(R / 'codes.json')
    computed_first = {}
    for k, text in forward:
        computed_first[text] = min(k, computed_first.get(text, k))
    first_frame_changes = []
    for code in codes:
        text = code['text']
        if text in computed_first and code['first_frame'] != computed_first[text]:
            first_frame_changes.append(dict(text=text, saved=code['first_frame'], corrected=computed_first[text]))

    report = dict(
        status='PASS', direct_k=2, source_name=e14['name'], combined_name=e15['name'], frames=len(e15['frames']),
        selections=len(source_sel), fallback_outputs=len(source_obs), async_requests=len(requests), async_successful_outputs=successful,
        saved_async_obs=len(a_obs), base_observations=len(base), base_duplicate_rows=base_dups, r1_observations=len(r1), r1_duplicate_rows=r_dups,
        merged_observations=len(forward), merged_centers_match_r1=True, arrival_orders_checked=3,
        frame_text_rows_match_offline=True, first_frame_corrections=len(first_frame_changes), first_frame_correction_rows=first_frame_changes,
        empty_requests=sum(not r['outputs'] for _, _, r in request_rows), terminal_requests_remaining=0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'precheck.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
