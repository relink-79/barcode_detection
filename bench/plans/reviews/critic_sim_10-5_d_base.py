#!/usr/bin/env python3
"""Critic check of the S_lru proposal (E13 10-5). Reads the ROI log, cache dx/dy and weak labels; simulates selection rules.
All attempts are assumed to fail (as in the plan's precheck). Output: per-rule reach, tries per target book, budget use."""
import json
import sys
from collections import defaultdict, Counter
import numpy as np

sys.path.insert(0, '/home/jetson/cho/bench/exp')
import roi_sets as R  # noqa

fr = R.load_cache()
tracks = R.load_tracks()
li = R.LocIndex(tracks, fr)
PX, PY = li.PX, li.PY
nd9_read_at = defaultdict(set)
F = {}  # f -> dict(box (n,4), score (n,), cov [set of labels])  failed ROIs only, in ROI order
for ln in open(R.OUT / 'nd9_rois.jsonl', encoding='utf-8'):
    d = json.loads(ln)
    f = d['k']
    for t in d['tiles']:
        nd9_read_at[t[0]].add(f)
    for r in d['rois']:
        for x in r[6]:
            nd9_read_at[x[0]].add(f)
    fl = [r for r in d['rois'] if not r[6]]
    if not fl:
        continue
    box = np.array([r[:4] for r in fl], float)
    cen = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, tracks[tid]['label']) for tid, b, src in li.idx.get(f, [])]
    cov = [{lab for cx, cy, lab in cen if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]} for r in fl]
    F[f] = dict(box=box, score=np.array([r[5] for r in fl]), cov=cov)
first_read = {t: min(v) for t, v in nd9_read_at.items()}
ks = sorted(F)
BOOKS = set(R.TARGET10 + R.C1)
good = defaultdict(set)
for t in tracks:
    for s, fl in t['reads'].items():
        good[s].update(fl)


XS = defaultdict(list)


def edge(b):
    return bool(b[0] <= 0 or b[1] <= 0 or b[2] >= 1920 or b[3] >= 1080)


def iou_many(b, S):
    iw = np.minimum(b[2], S[:, 2]) - np.maximum(b[0], S[:, 0])
    ih = np.minimum(b[3], S[:, 3]) - np.maximum(b[1], S[:, 1])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (S[:, 2] - S[:, 0]) * (S[:, 3] - S[:, 1]) - inter)


def already(f, cb):
    return bool(cb) and any(b is not None and b in first_read and first_read[b] < f for b in cb)


def simulate(rule, k, seed=0, update_box=True, excl_read=False, lag=False, inner=False):
    rng = np.random.default_rng(seed)
    S = np.zeros((0, 4))
    last_try, last_seen, read = [], [], []
    tried = defaultdict(list)
    st = Counter()
    for f in ks:
        x = F[f]
        n = len(x['cov'])
        if rule == 'rank':
            order = sorted(range(n), key=lambda i: (-x['score'][i], i))
        elif rule == 'rand':
            cand0 = [i for i in range(n) if not (inner and edge(x["box"][i]))]
            order = [cand0[j] for j in rng.permutation(len(cand0))]
        else:
            if lag:
                pf = f - 1 if f - 1 in PX else f
                ppf = pf - 1 if pf - 1 in PX else pf
                ox, oy = 2 * PX[pf] - PX[ppf], 2 * PY[pf] - PY[ppf]
            else:
                ox, oy = PX[f], PY[f]
            W = x['box'] - np.array([ox, oy, ox, oy])
            alive = np.array([f - s <= 300 for s in last_seen], bool) if last_seen else np.zeros(0, bool)
            pairs = []
            if len(S):
                for i in range(n):
                    v = iou_many(W[i], S)
                    v[~alive] = 0
                    for j in np.nonzero(v >= 0.3)[0]:
                        pairs.append((v[j], i, int(j)))
            pairs.sort(reverse=True)
            ui, uj, m = set(), set(), {}
            for v, i, j in pairs:
                if i in ui or j in uj:
                    continue
                ui.add(i); uj.add(j); m[i] = j
            new = [i for i in range(n) if i not in m]
            for i in new:
                m[i] = len(last_try)
                last_try.append(None); last_seen.append(f); read.append(False)
                st['new_sites'] += 1
            if new:
                S = np.vstack([S, W[new]])
            for i in range(n):
                last_seen[m[i]] = f
                if update_box:
                    S[m[i]] = W[i]
                if excl_read and already(f, x['cov'][i]) and all(b is not None for b in x['cov'][i]):
                    read[m[i]] = True
            cand = [i for i in range(n) if not read[m[i]] and not (inner and edge(x['box'][i]))]
            order = sorted(cand, key=lambda i: (last_try[m[i]] is not None, last_try[m[i]] or 0, -x['score'][i], i))
        chosen = order[:k]
        for i in chosen:
            if rule == 'lru':
                last_try[m[i]] = f
            cb = x['cov'][i]
            st['tries'] += 1
            st['border'] += edge(x['box'][i])
            for b in cb:
                if b in BOOKS:
                    XS[(rule, k, inner)].append((b, f, (x['box'][i][0] + x['box'][i][2]) / 2))
            if not cb:
                st['nolab'] += 1
            elif already(f, cb):
                st['already'] += 1
            for b in cb:
                if b in BOOKS:
                    tried[b].append(f)
    return tried, st


def report(name, tried, st):
    t10 = [b for b in R.TARGET10 if tried.get(b)]
    c1 = [b for b in R.C1 if tried.get(b)]
    g10 = [b for b in R.TARGET10 if set(tried.get(b, [])) & good[b]]
    per = ' '.join(f'{b[-3:]}:{len(tried.get(b, []))}/{len(set(tried.get(b, [])) & good[b])}' for b in R.TARGET10)
    print(f'{name:22s} reach10={len(t10):2d} C1={len(c1)} goodf10={len(g10):2d} | tries={st["tries"]} already={st["already"]/max(1,st["tries"]):.0%} nolab={st["nolab"]/max(1,st["tries"]):.0%} border={st["border"]/max(1,st["tries"]):.0%} sites={st.get("new_sites", "-")} | {per}', flush=True)


if __name__ == '__main__':
    for k in (1, 2, 4):
        report(f'rank k={k}', *simulate('rank', k))
        report(f'lru k={k}', *simulate('lru', k))
        report(f'lru k={k} inner', *simulate('lru', k, inner=True))
        st = Counter()
        for sd in range(5):
            st += simulate('rand', k, seed=sd)[1]
        print(f'rand k={k} border share (5 seeds) {st["border"]/st["tries"]:.0%}', flush=True)
    # label-center x of target books at good frames vs at lru k=2 tried frames
    cx = {}
    for f, ents in li.idx.items():
        for tid, b, src in ents:
            lab = tracks[tid]['label']
            if lab in R.TARGET10:
                cx[(lab, f)] = (b[0] + b[2]) / 2
    for b in R.TARGET10:
        g = sorted(round(cx[(b, f)]) for f in good[b] if (b, f) in cx)
        t2 = [(f, round(x)) for bb, f, x in XS[('lru', 2, False)] if bb == b]
        ti = [(f, round(x)) for bb, f, x in XS[('lru', 2, True)] if bb == b]
        print(b, 'good-frame label x:', g[:12], '| lru2 tried (f, roi x):', t2, '| lru2 inner:', ti, flush=True)
