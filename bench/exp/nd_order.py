"""E7 변환기: nd 의 바코드 관측(obs.json: {텍스트: [[k, cx, cy], ...]})과 화면 이동량으로 순서·서가 평가용 입력 두 개를 만든다.
  world-x = cx - cum[k]   (E0 캐시/E3 와 같은 정의: 박스 중심 x - 누적 화면 이동량. 여기서는 박스 중심 대신 zxing 바코드 중심 cx)
  가장자리 필터(EDGE)는 쓰지 않는다: zxing 은 잘린 바코드를 못 읽으므로 프레임 가장자리에서 읽힌 코드는 온전한 바코드다.
이동량 출처
  --motion cache      E0 캐시(dump_cache.py)의 frames.jsonl 의 dx 누적 (order_eval.py 와 같은 cum)
  --motion FILE       라이브 motion.csv (expbench.py --motion thread; 열 k,dx,dy,resp,cum)
출력 (--out 접두사)
  <접두사>_codes.json  {텍스트: {wx_med, wx_n, first_k}}   → order_eval.py --codes 의 입력(wx_med 만 쓴다)
  <접두사>_obs.json    {텍스트: [[k, wx], ...]}             → shelf_assign.py --obs 의 입력(라벨 포함)
진단(--diag-cache DIR, 합격 기준 아님): 두 경로가 모두 읽은 책에서 nd world-x 와 YOLO 캐시 world-x(order_eval.py 의 own-code 규칙)의 차이를 서가별로 보고한다.
사용: venv-lab/bin/python exp/nd_order.py --obs results/e7/offline/obs.json --motion cache --cache results/slot_cache/<video> --out results/e7/offline/nd [--diag-cache DIR]
"""
import argparse
import csv
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--obs', required=True)
ap.add_argument('--motion', required=True, help="'cache' 또는 motion.csv 경로")
ap.add_argument('--cache', help="--motion cache 일 때 E0 캐시 폴더")
ap.add_argument('--out', required=True, help='출력 접두사')
ap.add_argument('--diag-cache', help='진단: YOLO 캐시와 world-x 비교')
args = ap.parse_args()

# ---- 누적 이동량 cum[k]
cum = {}
if args.motion == 'cache':
    assert args.cache, "--motion cache 는 --cache 가 필요하다"
    c = 0.0
    for line in open(Path(args.cache) / 'frames.jsonl'):
        r = json.loads(line)
        c += r['dx'] if r['k'] > 0 else 0.0
        cum[r['k']] = c
else:
    for row in csv.DictReader(open(args.motion)):
        cum[int(row['k'])] = float(row['cum'])

# ---- world-x
obs = json.load(open(args.obs))
codes, wxobs, missing_k = {}, {}, 0
for t, v in obs.items():
    pts = []
    for k, cx, _cy in v:
        if k not in cum:
            missing_k += 1
            continue
        pts.append((k, cx - cum[k]))
    if pts:
        wxobs[t] = pts
        codes[t] = dict(wx_med=float(np.median([w for _, w in pts])), wx_n=len(pts), first_k=min(k for k, _ in pts))
Path(args.out + '_codes.json').write_text(json.dumps(codes, ensure_ascii=False))
Path(args.out + '_obs.json').write_text(json.dumps({t: [[k, round(w, 2)] for k, w in v] for t, v in wxobs.items()}, ensure_ascii=False))
print(f'코드 {len(codes)}개, 관측 {sum(len(v) for v in wxobs.values())}개 → {args.out}_codes.json, {args.out}_obs.json' + (f' (이동량이 없는 프레임의 관측 {missing_k}개 제외)' if missing_k else ''))

# ---- 진단: YOLO 캐시 world-x 와 비교
if args.diag_cache:
    SHELF = re.compile(r'[0-9]+F(?:-[A-Z0-9]+){2,}', re.I)
    OWN_TOL, EDGE = 5, 10
    GT = json.load(open(HERE / 'gt_books.json'))['gt']
    yo, c = defaultdict(list), 0.0
    for line in open(Path(args.diag_cache) / 'frames.jsonl'):
        r = json.loads(line)
        c += r['dx'] if r['k'] > 0 else 0.0
        for b in r['boxes']:
            x1, y1, x2, y2 = b['b']
            if 'v' not in b or x1 < EDGE or x2 > 1920 - EDGE:
                continue
            own = set()
            for v in b['v'].values():
                for t, _, pl in v['r']:
                    px, py = sum(pl[0::2]) / 4, sum(pl[1::2]) / 4
                    if x1 - OWN_TOL <= px <= x2 + OWN_TOL and y1 - OWN_TOL <= py <= y2 + OWN_TOL:
                        own.add(t)
            if len(own) == 1 and not SHELF.fullmatch(next(iter(own))):
                yo[next(iter(own))].append((x1 + x2) / 2 - c)
    ywx = {t: float(np.median(v)) for t, v in yo.items()}
    both = [t for t in codes if t in ywx and t in GT]
    diff = {t: codes[t]['wx_med'] - ywx[t] for t in both}
    print(f'\n[진단] 두 경로가 모두 읽은 책 {len(both)}권 (nd {sum(t in GT for t in codes)}권, YOLO {sum(t in GT for t in ywx)}권)')
    print(f'{"서가":11} {"권수":>4} {"차이 중앙값(px)":>14} {"|차이| 중앙값":>12} {"|차이| 최대":>11}')
    for sh in sorted(set(GT[t] for t in both)):
        d = [diff[t] for t in both if GT[t] == sh]
        print(f'{sh:11} {len(d):4d} {st.median(d):14.1f} {st.median(abs(x) for x in d):12.1f} {max(abs(x) for x in d):11.1f}')
    ad = [abs(x) for x in diff.values()]
    print(f'{"전체":11} {len(ad):4d} {st.median(diff.values()):14.1f} {st.median(ad):12.1f} {max(ad):11.1f}   (|차이| 95백분위 {np.percentile(ad, 95):.1f}px)')
    worst = sorted(diff, key=lambda t: -abs(diff[t]))[:5]
    print('차이가 큰 책 5권: ' + ', '.join(f'{t}({GT[t]}, {diff[t]:+.0f}px)' for t in worst))
