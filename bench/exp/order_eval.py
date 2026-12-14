"""E3 순서 평가: 읽은 책들을 world-x(박스 중심 x - 누적 화면 이동량)로 줄 세우고 (1) 목록 연번 순서와 얼마나 맞는지, (2) 청구기호 LIS 로 오배열 후보를 얼마나 찾는지 본다.

입력 둘 중 하나
  --cache DIR      E0 캐시(dump_cache.py): 모든 프레임·모든 박스의 own 코드(폴리곤 중심이 박스 안)가 1개인 관측을 쓴다 = 오프라인 상한, 전 프레임 이동량 누적
  --codes FILE     slotlive.py 결과 codes.json: 그 실행(정책·이동량 방식 그대로)이 얻은 책별 world-x 중앙값 = 실제 시스템의 순서
평가는 정답 서가(gt_books.json) 12개 안의 책 중 읽힌 책만 대상으로 한다.
(1) 순서 일치 = 연번 순서와 world-x 순서의 쌍별 일치율(같은 서가 안 모든 쌍). 연번을 '목록 작성 당시 실제 순서'로 가정한다(미확인).
(2) 오배열 후보 = 관측 순서의 청구기호 순위열에서 최장 증가 부분수열(LIS)에 속하지 않는 책. 정답이 따로 없으므로 대리 기준을 쓴다:
    같은 책들을 연번 순서로 놓고 같은 방식으로 구한 후보 = '목록 시점에 이미 청구기호와 어긋난 책'. 두 후보 집합의 일치(TP/FP/FN)를 본다.
    확인된 실제 오배열 0372674(307.3 ㅇ878ㅈ c.2, 4F-1-A-3-f 끝)가 후보에 드는지도 따로 표시한다. 청구기호 키(ckey)는 단순화한 규칙이라 두 집합 모두에 같은 오차가 들어간다.
사용: venv-lab/bin/python exp/order_eval.py (--cache DIR | --codes FILE) [--out FILE.json]
"""
import argparse
import bisect
import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--cache')
ap.add_argument('--codes')
ap.add_argument('--out', default='')
args = ap.parse_args()
assert bool(args.cache) != bool(args.codes), '--cache 와 --codes 중 하나만'
SHELF = re.compile(r'[0-9]+F(?:-[A-Z0-9]+){2,}', re.I)
CONS = 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ'
OWN_TOL, EDGE, KNOWN = 5, 10, '0372674'
GT = json.load(open(HERE / 'gt_books.json'))['gt']  # 책 코드 → 서가
cat = {}
for r in load_workbook(HERE.parent.parent / 'barcode-reader/csv/4층 책 리스트.xlsx', read_only=True, data_only=True).worksheets[0].iter_rows(min_row=2, values_only=True):
    if r[1]:
        cat[str(r[1]).strip()] = dict(seq=r[0], shelf=r[2], call=str(r[8] or ''))


def ckey(call):
    """단순화한 청구기호 키: 분류(소수) / 저자 첫 글자 / 저자번호(소수 자리) / 서명 기호 + 숫자 / 연도 / v. / c."""
    t = call.split()
    cls = float(re.match(r'[\d.]+', t[0]).group()) if t and re.match(r'[\d.]+', t[0]) else 1e9
    rest = ' '.join(t[1:])
    m = re.match(r'([^\d\s])(\d+)([^\s\d]*)(\d*)', rest)
    letter = CONS.find(m.group(1)) if m and m.group(1) in CONS else (100 + ord(m.group(1)[0]) if m else 999)
    num = float('0.' + m.group(2)) if m else 0
    v, c, yr = re.search(r'v\.\s*(\d+)(?:-(\d+))?', rest), re.search(r'c\.\s*(\d+)', rest), re.search(r'\b(1[89]\d\d|20\d\d)\b', rest)
    return (cls, letter, num, m.group(3) if m else '', int(m.group(4)) if m and m.group(4) else 0, int(yr.group(1)) if yr else 0,
            int(v.group(1)) if v else 0, int(v.group(2) or 0) if v else 0, int(c.group(1)) if c else 1)


def lis_keep(seq):
    tails, tidx, prev = [], [], [-1] * len(seq)
    for i, v in enumerate(seq):
        j = bisect.bisect_left(tails, v)
        if j == len(tails):
            tails.append(v); tidx.append(i)
        else:
            tails[j] = v; tidx[j] = i
        prev[i] = tidx[j - 1] if j else -1
    keep, i = set(), tidx[-1] if tidx else -1
    while i >= 0:
        keep.add(i); i = prev[i]
    return keep


def positions():
    if args.codes:
        return {c: e['wx_med'] for c, e in json.load(open(args.codes)).items() if 'wx_med' in e}
    obs, cum, k = defaultdict(list), 0.0, 0
    for line in open(Path(args.cache) / 'frames.jsonl'):
        r = json.loads(line)
        cum += r['dx'] if r['k'] > 0 else 0.0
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
            if len(own) == 1:
                t = next(iter(own))
                if not SHELF.fullmatch(t):
                    obs[t].append((x1 + x2) / 2 - cum)
    return {c: float(np.median(v)) for c, v in obs.items()}


pos = positions()
dec = {c: x for c, x in pos.items() if c in GT and c in cat}
print(f'읽혀서 world-x 가 있는 책 {len(pos)}권 | 그중 정답 서가 책 {len(dec)}권 (정답 {len(GT)}권)')
concord = discord = 0
rows = []
shelves = sorted(set(GT.values()))
for flip in (False, True):
    concord = discord = 0
    for sh in shelves:
        b = [c for c in dec if GT[c] == sh]
        for x, y in itertools.combinations(b, 2):
            d = (dec[x] - dec[y]) * (cat[x]['seq'] - cat[y]['seq'])
            if flip:
                d = -d
            concord += d > 0; discord += d < 0
    if concord >= discord:
        break
if flip:
    print('주의: 진행 방향이 반대라 world-x 부호를 뒤집어 평가함')
sign = -1 if flip else 1
tp = fp = fn = 0
cand_obs_all, cand_cat_all = [], []
print(f'\n{"서가":11} {"읽힌":>4} {"역전쌍":>6} {"쌍일치":>7} | 후보(관측) 후보(목록) 일치 관측만 목록만')
for sh in shelves:
    b = [c for c in dec if GT[c] == sh]
    if len(b) < 2:
        continue
    by_pos = sorted(b, key=lambda c: sign * dec[c])
    by_seq = sorted(b, key=lambda c: cat[c]['seq'])
    rank = {c: i for i, c in enumerate(sorted(b, key=lambda c: ckey(cat[c]['call'])))}
    inv = sum(1 for x, y in itertools.combinations(by_pos, 2) if cat[x]['seq'] > cat[y]['seq'])
    pairs = len(b) * (len(b) - 1) // 2
    s_obs, s_cat = [rank[c] for c in by_pos], [rank[c] for c in by_seq]
    k_obs, k_cat = lis_keep(s_obs), lis_keep(s_cat)
    c_obs, c_cat = {by_pos[i] for i in range(len(b)) if i not in k_obs}, {by_seq[i] for i in range(len(b)) if i not in k_cat}
    tp += len(c_obs & c_cat); fp += len(c_obs - c_cat); fn += len(c_cat - c_obs)
    cand_obs_all += sorted(c_obs); cand_cat_all += sorted(c_cat)
    rows.append(dict(shelf=sh, read=len(b), inversions=inv, pair_agree=1 - inv / pairs, obs=sorted(c_obs), cat=sorted(c_cat)))
    print(f'{sh:11} {len(b):4d} {inv:6d} {100 * (1 - inv / pairs):6.2f}% | {len(c_obs):9d} {len(c_cat):9d} {len(c_obs & c_cat):4d} {len(c_obs - c_cat):6d} {len(c_cat - c_obs):6d}')
tot_pairs = concord + discord
prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
print(f'\n쌍별 순서 일치(연번 기준): {concord}/{tot_pairs} = {100 * concord / tot_pairs:.2f}%  (역전 {discord}쌍)')
print(f'오배열 후보: 관측 {len(cand_obs_all)}권 / 목록 시점 {len(cand_cat_all)}권 | 일치 {tp}, 관측만 {fp}, 목록만 {fn} → 정밀도 {100 * prec:.0f}% 재현율 {100 * rec:.0f}%')
print(f'확인된 오배열 {KNOWN}: 읽힘 {KNOWN in dec} | 관측 후보 {KNOWN in cand_obs_all} | 목록 시점 후보 {KNOWN in cand_cat_all}')
if args.out:
    Path(args.out).write_text(json.dumps(dict(source=args.cache or args.codes, books_ordered=len(dec), pair_agree=concord / tot_pairs, inversions=discord, candidates_obs=len(cand_obs_all),
                                              candidates_cat=len(cand_cat_all), tp=tp, fp=fp, fn=fn, known_in_obs=KNOWN in cand_obs_all, shelves=rows), ensure_ascii=False, indent=1))
    print('saved', args.out)
