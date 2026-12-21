import json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, '/home/jetson/cho/bench/plans/reviews')
L = __import__('critic_sim_10-5_d_base')
R = L.R
loc = json.load(open(R.ROOT / 'results/e12/location_check.json'))
d2 = defaultdict(set)
for f, t, roi, v, *rest in loc:
    if v == '맞음' and t in L.BOOKS:
        d2[t].add(f)
e0 = {b: set(L.good[b]) for b in L.BOOKS}
print('D2 located frames per target:', {b[-3:]: len(d2[b]) for b in R.TARGET10})
def gf(tried, G):
    return sorted(b for b in R.TARGET10 if set(tried.get(b, [])) & G[b])
U = {b: e0[b] | d2[b] for b in L.BOOKS}
for k in (1, 2, 4):
    tr, st = L.simulate('lru', k, inner=True)
    print(f'lru inner k={k}: reach {sum(1 for b in R.TARGET10 if tr.get(b))}, goodE0 {len(gf(tr, e0))}, goodD2 {len(gf(tr, d2))}, goodUnion {len(gf(tr, U))} {[b[-3:] for b in gf(tr, U)]}', flush=True)
    ru = []
    for s in range(10):
        tr, st = L.simulate('rand', k, seed=20261216 + s, inner=True)
        ru.append((len(gf(tr, e0)), len(gf(tr, d2)), len(gf(tr, U))))
    a = np.array(ru)
    print(f'rand inner k={k} 10 seeds: goodE0 {a[:,0].min()}-{np.median(a[:,0])}-{a[:,0].max()}  goodD2 {a[:,1].min()}-{np.median(a[:,1])}-{a[:,1].max()}  goodUnion {a[:,2].min()}-{np.median(a[:,2])}-{a[:,2].max()}', flush=True)
