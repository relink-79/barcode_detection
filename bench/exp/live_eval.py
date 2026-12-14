"""E8: 라이브 판정 이벤트(events.jsonl)를 사후 결과(order.json, shelf.json)와 비교한다. 8b(재생)와 8c 기준 6(라이브 실행)이 같이 쓴다. 기준은 계획서 plans/E8_live_judge_20261213.md 8b 표.
사용: venv-lab/bin/python exp/live_eval.py --events E.jsonl --post results/e7/live/<rep> --obs <rep>/obs.json [--json OUT]
"""
import argparse
import json
import statistics as st

FPS = 30
p = argparse.ArgumentParser()
p.add_argument('--events', required=True)
p.add_argument('--post', required=True, help='order.json, shelf.json 이 있는 폴더(results/e7/live/<rep>)')
p.add_argument('--obs', required=True, help='그 실행의 obs.json (마지막 관측 프레임 계산용)')
p.add_argument('--json', default='')
a = p.parse_args()

ev = [json.loads(l) for l in open(a.events) if l.strip()]
shelf = json.load(open(f'{a.post}/shelf.json'))
order = json.load(open(f'{a.post}/order.json'))
obs = json.load(open(a.obs))
last_k = {c: max(r[0] for r in v) for c, v in obs.items()}

# close 이벤트(쪼개진 것은 seq 로 이어 붙임)
closes = {}
for e in ev:
    if e['ev'] != 'close':
        continue
    c = closes.setdefault(e['shelf'], dict(k=e['k'], order=[], cands=[], cross=[], unlisted=[], missing=[], parts=0))
    c['parts'] += 1
    for f in ('order', 'cands', 'cross', 'unlisted', 'missing'):
        c[f] += e.get(f, [])
labels = [e for e in ev if e['ev'] == 'label']
cand_ev = [e for e in ev if e['ev'] == 'cand']

# 사후 정답
post_c = {c for s in order["shelves"] for c in s["obs"]}
post_books = shelf['books']
post_missing = {m['code'] for m in shelf['missing']}

# 1 후보
live_c = {c for r in closes.values() for c in r['cands']}
# 2 배정·분류
live_shelf, live_cls = {}, {}
for S, r in closes.items():
    for c in r['order']:
        live_shelf[c] = S
        live_cls[c] = '미등록' if c in r['unlisted'] else '타서가' if c in r['cross'] else '정위치'
bad_shelf = sorted(c for c, b in post_books.items() if live_shelf.get(c) != b['shelf'].upper())
bad_cls = sorted(c for c, b in post_books.items() if live_cls.get(c) != b['cls'])
extra = sorted(set(live_shelf) - set(post_books))
cnt = {}
for v in live_cls.values():
    cnt[v] = cnt.get(v, 0) + 1
# 4, 5 잠정 표시
first_on = {}
for e in cand_ev:
    if e['on']:
        first_on.setdefault(e['code'], e['k'])
late = sorted(c for c in post_c if c not in first_on or first_on[c] > last_k[c])
spurious = sorted(c for c in first_on if c not in post_c)
# 6 미확인
live_missing = [c for r in closes.values() for c in r['missing']]
# 보고만
delay = [(closes[S]['k'] - last_k[c]) / FPS for S, r in closes.items() for c in r['cands']]
res = dict(
    c1_cands=dict(ok=live_c == post_c, live=len(live_c), post=len(post_c), only_live=sorted(live_c - post_c), only_post=sorted(post_c - live_c)),
    c2_assign=dict(ok=not bad_shelf and not bad_cls and not extra, bad_shelf=bad_shelf, bad_cls=bad_cls, extra=extra, counts=cnt, books=len(live_shelf)),
    c3_labels=dict(ok=len(labels) == 12 and len(closes) == 12, labels=len(labels), closes=len(closes), close_events=sum(r['parts'] for r in closes.values())),
    c4_first_on_before_last_obs=dict(ok=not late, ok_n=len(post_c) - len(late), of=len(post_c), late=late),
    c5_spurious=dict(ok=len(spurious) <= 2, n=len(spurious), books=spurious),
    c6_missing=dict(ok=len(live_missing) == 17 and set(live_missing) == post_missing, live=len(live_missing), post=len(post_missing),
                    only_live=sorted(set(live_missing) - post_missing), only_post=sorted(post_missing - set(live_missing))),
    report=dict(delay_median_s=round(st.median(delay), 1) if delay else None, delay_max_s=round(max(delay), 1) if delay else None,
                events=len(ev), bytes=sum(len(json.dumps(e, ensure_ascii=False, separators=(',', ':')).encode()) for e in ev),
                by_ev={k: sum(1 for e in ev if e['ev'] == k) for k in sorted({e['ev'] for e in ev})},
                cand_on=sum(1 for e in cand_ev if e['on']), cand_off=sum(1 for e in cand_ev if not e['on']),
                close_k={S: r['k'] for S, r in sorted(closes.items())}),
)
res['pass_1_2_3_6'] = all(res[k]['ok'] for k in ('c1_cands', 'c2_assign', 'c3_labels', 'c6_missing'))
res['pass_all_8b'] = all(res[k]['ok'] for k in ('c1_cands', 'c2_assign', 'c3_labels', 'c4_first_on_before_last_obs', 'c5_spurious', 'c6_missing'))
if a.json:
    open(a.json, 'w').write(json.dumps(res, ensure_ascii=False, indent=1))
for k, v in res.items():
    print(k, json.dumps(v, ensure_ascii=False))
