#!/usr/bin/env python3
"""Critic check for (나2) item 5: how many unverifiable in-catalog outputs remain under (frame,string) vs (place,string) units,
split by whether R0 (nd9) already read the string. Data: E12 D2 location re-run (Dynamsoft outputs), E13 tracks."""
import json
import sys
from collections import Counter, defaultdict
import numpy as np

sys.path.insert(0, '/home/jetson/cho/bench/exp')
import roi_sets as R  # noqa
import recall  # noqa

ROOT = R.ROOT
fr = R.load_cache()
tracks = R.load_tracks()
li = R.LocIndex(tracks, fr)
_g = json.load(open(ROOT / 'exp/gt_books.json')); gt = set(_g['gt']) | set(_g['catalog_other'])
r0 = set()
for ln in open(R.OUT / 'nd9_rois.jsonl', encoding='utf-8'):
    d = json.loads(ln)
    r0.update(t[0] for t in d['tiles'])
    for r in d['rois']:
        r0.update(x[0] for x in r[6])
# output points from records
pts = {}
rec = json.load(open(ROOT / 'results/e12/d2_loc_records.json'))
for r in rec['recs']:
    for x in r['dyn']:
        for t, p in x['outs']:
            pts.setdefault((r['k'], t, tuple(x['roi'])), []).append(p)
loc = json.load(open(ROOT / 'results/e12/location_check.json'))
print('gt type', type(gt), len(gt) if gt else None)


def incat(t):
    return (gt is not None and t in gt) or recall.SHELF.fullmatch(t) is not None


rows = []
for f, t, roi, verdict, *rest in loc:
    if verdict.startswith('확인 불가') and incat(t):
        for p in pts.get((f, t, tuple(roi)), []):
            rows.append((f, t, p, verdict))
print('unverifiable in-catalog outputs', len(rows), Counter(v for _, _, _, v in rows))
fs = {(f, t) for f, t, p, v in rows}
print('unique (frame,string)', len(fs))
# place clustering per string: share an owner track, else world point within 25 px
groups = defaultdict(list)  # t -> list of clusters: dict(tids set, wpts list)
for f, t, p, v in sorted(rows):
    tids = {tid for tid, b in li.owners(f, p)}
    w = (p[0] - li.PX[f], p[1] - li.PY[f])
    hit = None
    for c in groups[t]:
        if (tids and c['tids'] & tids) or (not tids and not c['tids'] and min(np.hypot(w[0] - q[0], w[1] - q[1]) for q in c['w']) <= 25):
            hit = c
            break
    if hit is None:
        groups[t].append(dict(tids=set(tids), w=[w], n=1, r0=t in r0, frames={f}))
    else:
        hit['tids'] |= tids
        hit['w'].append(w)
        hit['n'] += 1
        hit['frames'].add(f)
cl = [(t, c) for t, cs in groups.items() for c in cs]
print('unique (place,string)', len(cl))
print('  string already read by R0:', sum(1 for t, c in cl if c['r0']), ' outputs', sum(c['n'] for t, c in cl if c['r0']))
print('  string NOT read by R0   :', sum(1 for t, c in cl if not c['r0']), ' outputs', sum(c['n'] for t, c in cl if not c['r0']))
for t, c in sorted(cl, key=lambda z: -z[1]['n']):
    if not c['r0']:
        print('   new', t, 'outputs', c['n'], 'frames', len(c['frames']))

# ---- proposed tiering for strings R0 already read
def syms(c):
    d = [int(x) for x in c]
    s = [10 * d[0] + d[1], 10 * d[2] + d[3], 10 * d[4] + d[5], 16 + d[6]]
    return s + [(105 + s[0] + 2 * s[1] + 3 * s[2] + 400 + 5 * s[3]) % 103]


def sdist(a, b):
    if not (len(a) == len(b) == 7 and a.isdigit() and b.isdigit()):
        return 99
    return sum(x != y for x, y in zip(syms(a), syms(b)))


r0pts = defaultdict(list)  # text -> [(f, wx, wy)]
for ln in open(R.OUT / 'nd9_rois.jsonl', encoding='utf-8'):
    d = json.loads(ln)
    f = d['k']
    for t, x, y in d['tiles'] + [x for r in d['rois'] for x in r[6]]:
        r0pts[t].append((f, x - li.PX[f], y - li.PY[f]))

res = Counter()
unres = []
for f, t, p, v in rows:
    if t not in r0:
        continue
    ow = li.owners(f, p)
    if v == '확인 불가(복수)':
        labs = [tracks[tid]['label'] for tid, b in ow]
        if t in labs and all(sdist(t, o) >= 3 for o in labs if o and o != t):
            res['복수: 출력=라벨 하나, 다른 라벨과 거리>=3'] += 1
            continue
        if t in labs:
            res['복수: 출력=라벨 하나, 다른 라벨과 거리<=2'] += 1
        else:
            res['복수: 출력이 어느 라벨과도 다름'] += 1
    elif v in ('확인 불가(없음)', '확인 불가(라벨 없음)'):
        w = (p[0] - li.PX[f], p[1] - li.PY[f])
        if any(abs(g - f) <= 15 and np.hypot(w[0] - x, w[1] - y) <= 25 for g, x, y in r0pts[t]):
            res[v + ': R0가 같은 자리(25px, ±15f)에서 같은 문자열 읽음'] += 1
            continue
        res[v + ': R0 자리 일치 없음'] += 1
    else:
        res[v] += 1
    unres.append((f, t, p, v))
print('\nR0-read strings, outputs by resolution:')
for k_, n in sorted(res.items()):
    print('  ', k_, n)
# unresolved places
up = defaultdict(list)
for f, t, p, v in sorted(unres):
    tids = {tid for tid, b in li.owners(f, p)}
    w = (p[0] - li.PX[f], p[1] - li.PY[f])
    hit = None
    for c in up[t]:
        if (tids and c['tids'] & tids) or (not tids and not c['tids'] and min(np.hypot(w[0] - q[0], w[1] - q[1]) for q in c['w']) <= 25):
            hit = c
            break
    if hit is None:
        up[t].append(dict(tids=set(tids), w=[w], v=Counter([v])))
    else:
        hit['tids'] |= tids; hit['w'].append(w); hit['v'][v] += 1
ul = [(t, c) for t, cs in up.items() for c in cs]
print('unresolved R0-read outputs', len(unres), '-> (place,string)', len(ul), Counter(c['v'].most_common(1)[0][0] for t, c in ul))
