#!/usr/bin/env python3
"""Small shared audit for E22 scheduled keys and frame denominators."""
from collections import Counter

N = 4337
ORDER = (2, 4, 0, 3, 1)


def expected_keys(offset, total=N):
    if type(offset) is not int or not 0 <= offset <= 4 or total != N:
        raise ValueError('E22 offset must be an integer 0..4 and total must be 4337')
    return list(range(offset, total, 5))


def key_audit(records, offset, key='k'):
    expected = expected_keys(offset)
    got = [int(r[key]) for r in records if r.get(key) is not None]
    counts = Counter(got)
    wanted, actual = set(expected), set(got)
    return dict(expected=len(expected), rows=len(got), unique=len(actual),
                missing=sorted(wanted-actual), extra=sorted(actual-wanted),
                duplicates=sorted(k for k,n in counts.items() if n > 1),
                exact=(actual == wanted and len(got) == len(expected)))


def completion_audit(aux, offset):
    expected = expected_keys(offset)
    by_key = {int(r['k']): r for r in aux if r.get('k') is not None}
    def keys(pred): return sorted(k for k,r in by_key.items() if pred(r))
    stages = {
        'detection': keys(lambda r: r.get('det_done') is not None),
        'decode': keys(lambda r: r.get('decode_status') == 'completed'),
        'merge': keys(lambda r: r.get('completed') is True and r.get('merge_done') is not None),
    }
    stage_audits = {name: key_audit([{'k':k} for k in vals], offset) for name,vals in stages.items()}
    return dict(expected=expected, submitted=key_audit(aux, offset),
                stages=stage_audits, status_counts=dict(Counter(r.get('status','<missing>') for r in aux)),
                base_expected=N)


def final_latencies(inputs, aux, offset):
    """One final completion latency per original input key; no sidecar fallback."""
    input_by = {int(r['k']): r for r in inputs}
    aux_by = {int(r['k']): r for r in aux}
    values=[]; missing=[]
    scheduled = set(expected_keys(offset))
    for k in range(N):
        base = input_by.get(k, {}).get('base_record')
        side = aux_by.get(k)
        done = (side.get('merge_done') if side else None) if k in scheduled else base
        start = input_by.get(k, {}).get('tcap')
        if done is None or start is None:
            missing.append(k)
        else:
            values.append((k, (done-start)*1000))
    return values, missing
