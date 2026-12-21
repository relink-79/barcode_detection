"""Integrity checks for E17 async completion and merge records."""
from collections import Counter
import math


def audit(selections, rows):
    seq = lambda r: -1 if r.get('seq') is None else int(r['seq'])
    expected = {}
    duplicate_selections = 0
    for s in selections:
        key = (int(s['k']), int(s['seq']))
        duplicate_selections += key in expected
        expected[key] = tuple(s['box'])
    seen = Counter((int(r['k']), seq(r)) for r in rows)
    duplicates = sum(n - 1 for n in seen.values() if n > 1)
    missing = sorted(set(expected) - set(seen))
    extra = sorted(set(seen) - set(expected))
    roi_bad, output_bad, time_bad, duration_bad = [], [], [], []
    for r in rows:
        key = (int(r['k']), seq(r))
        roi = tuple(r.get('roi', ()))
        if key not in expected or roi != expected[key]:
            roi_bad.append(key)
        outputs = set()
        for o in r.get('outputs', []):
            c = o.get('c')
            ckey = None if c is None else tuple(c)
            item = (int(o.get('k', -1)), seq(o), tuple(o.get('roi', ())), o.get('fmt'), o.get('text'), ckey)
            if item[:3] != (key[0], key[1], roi) or item[3:] in outputs:
                output_bad.append(key)
            outputs.add(item[3:])
        times = [r.get(k) for k in ('enqueued', 'started', 'done', 'queue_put', 'collector_get', 'merge_start', 'merged')]
        times = [t for t in times if t is not None]
        if any(not math.isfinite(t) for t in times) or any(a > b for a, b in zip(times, times[1:])):
            time_bad.append(key)
        fields = ('queue_wait_ms', 'merge_ms', 'queue_put', 'merge_start', 'merged')
        if (any(r.get(k) is None for k in fields) or
                (all(r.get(k) is not None for k in fields[2:]) and
                 ((r['merge_start'] - r['queue_put']) * 1000 < -1e-6 or
                  abs(r['queue_wait_ms'] - (r['merge_start'] - r['queue_put']) * 1000) > 0.2 or
                  abs(r['merge_ms'] - (r['merged'] - r['merge_start']) * 1000) > 0.2))):
            duration_bad.append(key)
    return dict(selection_rows=len(selections), completion_rows=len(rows), duplicate_selections=duplicate_selections,
                duplicates=duplicates, missing=len(missing), extra=len(extra), roi_mismatches=len(roi_bad),
                output_mismatches=len(output_bad), time_reversals=len(time_bad), duration_mismatches=len(duration_bad),
                examples=dict(missing=missing[:10], extra=extra[:10], roi=roi_bad[:10], outputs=output_bad[:10],
                              time=time_bad[:10], duration=duration_bad[:10]),
                passed=not (duplicate_selections or duplicates or missing or extra or roi_bad or output_bad or time_bad or duration_bad))
