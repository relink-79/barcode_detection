"""E4 서가 배정: 책장 라벨(4F-1-A-1-f 형식 바코드)을 '서가 구간의 시작점'으로 써서, 읽은 책마다 실제로 꽂힌 서가(관측 서가)를 정하고 목록과 대조한다.

배경: E3(order_eval.py)는 책의 서가를 목록의 서가위치로 정해서 다른 서가에 꽂힌 책·없는 책·목록에 없는 책을 볼 수 없다.
방법: E0 캐시에서 책과 라벨의 (프레임 k, world-x) 를 구한다(박스 중심 x - 누적 화면 이동량, 관측마다의 중앙값). 라벨은 서가 구간의 시작점에 있고 책은 그 뒤에서 다음 라벨 앞까지 이어진다.
      world-x 만으로는 안 된다: 로봇이 A 열 끝에서 돌아 B 열로 들어가므로 A-6 끝과 B-1 시작이 같은 world-x 대를 쓴다(미등록 0810276 등이 B-1 로 잘못 배정됨).
      그래서 라벨을 시간(k) 순으로 놓고 '책보다 앞선 마지막 라벨'을 고른다. 라벨이 책보다 앞선다는 판정: 라벨 k 가 책 k 보다 tau 프레임 넘게 앞이면 앞,
      tau 프레임 이내(같은 시야)면 world-x 로 가른다(같은 시야 안에서는 이동량 오차가 무시할 만하다).
분류(책 코드 7자리마다):
  정위치      목록에 있고 목록 서가 == 관측 서가
  타서가      목록에 있고 목록 서가 != 관측 서가  (서가 간 오배가)
  미등록      목록에 없는 7자리 코드 (청구기호가 없어 순서 검사 불가)
  미확인      목록 서가가 영상에서 라벨이 읽힌 서가인데 책이 한 번도 '자기 코드'로 읽히지 않음. 분실·대출로 실제로 없는 것과 해독 실패는 코드만으로는 구분 못 하므로
          (a) 다른 박스에서라도 코드가 해독된 적이 있는지, (b) 이웃 책 사이의 빈 틈이 빠진 책 수만큼 넓은지(틈 분석)를 같이 본다.
순서 평가는 관측 서가별로: (1) 정위치 책의 world-x 순서 vs 연번 쌍별 일치율, (2) 그 서가에 실제로 꽂힌 목록 책 전부(정위치+타서가)의 청구기호 LIS 후보.
사용: venv-lab/bin/python exp/shelf_assign.py (--cache results/slot_cache/<video> | --obs FILE) [--out results/slot_live/shelf_assign_cache.json]
"""
import argparse
import bisect
import itertools
import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--cache', help='E0 캐시 폴더(YOLO 경로)')
ap.add_argument('--obs', help='E7: nd 관측 파일 {텍스트: [[k, world-x], ...]} (nd_order.py 가 만듦). --cache 대신 쓴다')
ap.add_argument('--out', default='')
ap.add_argument('--tau', type=int, default=60, help='라벨과 이 프레임 수 이내에 관측된 책은 world-x 로 앞뒤를 가른다')
ap.add_argument('--near', type=float, default=60, help='같은 시야의 라벨과 이 px 이내에 있는 책은 경계 근처로 표시')
args = ap.parse_args()
assert bool(args.cache) != bool(args.obs), '--cache 와 --obs 중 하나만'

SHELF = re.compile(r'[0-9]+F(?:-[A-Z0-9]+){2,}', re.I)
BOOK = re.compile(r'\d{7}')
CONS = 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ'
OWN_TOL, EDGE = 5, 10
cat = {}
for r in load_workbook(HERE.parent.parent / 'barcode-reader/csv/4층 책 리스트.xlsx', read_only=True, data_only=True).worksheets[0].iter_rows(min_row=2, values_only=True):
    if r[1]:
        cat[str(r[1]).strip()] = dict(seq=r[0], shelf=str(r[2]).strip().upper(), title=str(r[3] or ''), call=str(r[8] or ''))


def ckey(call):  # order_eval.py 와 같은 규칙(그 파일은 import 시 인자를 파싱해서 복사함)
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


# ---- 1. 캐시에서 관측 모으기 (E3 와 같은 own-code 규칙)
obs, anyseen, cum = defaultdict(list), Counter(), 0.0
if args.obs:  # E7: nd 는 박스가 없어 own 코드 규칙을 쓰지 않는다. anyseen = 그 코드의 관측 수
    for t, v in json.load(open(args.obs)).items():
        obs[t] = [(k_, w_) for k_, w_ in v]
        anyseen[t] = len(v)
for line in (open(Path(args.cache) / 'frames.jsonl') if args.cache else ()):
    r = json.loads(line)
    cum += r['dx'] if r['k'] > 0 else 0.0
    for b in r['boxes']:
        if 'v' not in b:
            continue
        x1, y1, x2, y2 = b['b']
        own, every = set(), set()
        for v in b['v'].values():
            for t, _, pl in v['r']:
                every.add(t)
                px, py = sum(pl[0::2]) / 4, sum(pl[1::2]) / 4
                if x1 - OWN_TOL <= px <= x2 + OWN_TOL and y1 - OWN_TOL <= py <= y2 + OWN_TOL:
                    own.add(t)
        anyseen.update(every)
        if len(own) == 1 and x1 >= EDGE and x2 <= 1920 - EDGE:
            obs[next(iter(own))].append((r['k'], (x1 + x2) / 2 - cum))
wx = {c: st.median(o[1] for o in v) for c, v in obs.items()}
kk = {c: st.median(o[0] for o in v) for c, v in obs.items()}

# ---- 2. 라벨: 시간(k) 순
labels = sorted((kk[c], wx[c], c.upper()) for c in obs if SHELF.fullmatch(c))  # (k, world-x, 코드)
print('서가 라벨(시간 순):', ', '.join(f'{c}[k={k:.0f}, x={x:.0f}]' for k, x, c in labels))
kgaps = [b[0] - a[0] for a, b in zip(labels, labels[1:])]
kspan = st.median(kgaps)
print(f'라벨 간 프레임 간격 중앙값 {kspan:.0f} (가장 긴 간격 {max(kgaps):.0f} = 열을 바꾸는 구간), 마지막 서가는 라벨 뒤 {1.5 * kspan:.0f}프레임까지만 인정\n')


def label_before(L, kb, xb):
    """라벨 L 이 책(kb, xb)보다 진행 방향으로 앞에 있는가"""
    if kb - L[0] > args.tau:
        return True
    if kb - L[0] < -args.tau:
        return False
    return xb >= L[1]


def locate(kb, xb):
    idx = -1
    for i, L in enumerate(labels):
        if label_before(L, kb, xb):
            idx = i
    if idx < 0:
        return None
    L, N = labels[idx], (labels[idx + 1] if idx + 1 < len(labels) else None)
    info = dict(shelf=L[2], dk=kb - L[0], dx=xb - L[1], dk_next=(N[0] - kb) if N else None, dx_next=(N[1] - xb) if N else None)
    info['near'] = (abs(info['dk']) <= args.tau and abs(info['dx']) <= args.near) or (N is not None and abs(info['dk_next']) <= args.tau and abs(info['dx_next']) <= args.near)
    info['beyond'] = N is None and info['dk'] > 1.5 * kspan
    return info


def locate_wx_only(xb):
    xs = sorted((x, c) for _, x, c in labels)
    i = bisect.bisect_right([x for x, _ in xs], xb) - 1
    return xs[i][1] if i >= 0 else None


books = {}
for c in obs:
    if not BOOK.fullmatch(c):
        continue
    b = dict(wx=wx[c], k=kk[c], n=len(obs[c]), cat_shelf=cat[c]['shelf'] if c in cat else None)
    loc = locate(b['k'], b['wx'])
    b['wx_only_shelf'] = locate_wx_only(b['wx'])
    if loc is None:
        b.update(shelf=None, cls='라벨 이전', near=False, beyond=False)
    else:
        b.update(loc)
        b['cls'] = '미등록' if c not in cat else '정위치' if cat[c]['shelf'] == loc['shelf'] else '타서가'
    books[c] = b

cnt = Counter(b['cls'] for b in books.values())
lab_set = {c for _, _, c in labels}
gt_like = [c for c in books if c in cat and cat[c]['shelf'] in lab_set]
ok = sum(books[c]['cls'] == '정위치' for c in gt_like)
diff_wx = [c for c, b in books.items() if b['shelf'] != b['wx_only_shelf']]
print('읽힌 7자리 책 코드', len(books), '|', dict(cnt))
print(f'목록 서가가 라벨이 읽힌 서가인 책 {len(gt_like)}권 중 관측 서가가 목록과 같은 책 {ok}권 ({100 * ok / max(len(gt_like), 1):.1f}%)')
print(f'같은 시야에서 world-x 로 앞뒤를 가른 경계 근처 책(라벨 ±{args.near:.0f}px) {sum(b["near"] for b in books.values())}권, 마지막 구간 범위 밖 {sum(b["beyond"] for b in books.values())}권')
print(f'참고: world-x 만으로 배정하면 달라지는 책 {len(diff_wx)}권 → ' + ', '.join(f'{c}({books[c]["wx_only_shelf"]}≠{books[c]["shelf"]})' for c in diff_wx) + '\n')


def line(c):
    b, m = books[c], cat.get(c)
    return (f'{c} {("[" + m["call"] + "] " + m["title"][:26]) if m else "(목록 없음)"} | 목록 {b["cat_shelf"] or "-"} → 관측 {b["shelf"]} | '
            f'k={b["k"]:.0f} (라벨에서 {b["dk"]:.0f}프레임, {b["dx"]:.0f}px) wx={b["wx"]:.0f} n={b["n"]}')


for cls in ('타서가', '미등록', '라벨 이전'):
    rows = sorted((c for c, b in books.items() if b['cls'] == cls), key=lambda c: books[c]['k'])
    print(f'== {cls} {len(rows)}권')
    for c in rows:
        print('  ' + line(c) + (' ★경계 근처' if books[c]['near'] else ''))
near_ok = [c for c, b in books.items() if b['near'] and b['cls'] == '정위치']
if near_ok:
    print(f'== 경계 근처인데 정위치로 배정된 책 {len(near_ok)}권 (참고)')
    for c in sorted(near_ok, key=lambda c: books[c]['k']):
        print('  ' + line(c))

# ---- 3. 미확인 + 틈 분석
shelf_books = defaultdict(list)
for c, b in books.items():
    if b['shelf'] and c in cat:
        shelf_books[b['shelf']].append(c)
missing = sorted((c for c, m in cat.items() if m['shelf'] in lab_set and c not in books), key=lambda c: (cat[c]['shelf'], cat[c]['seq']))
print(f'\n== 미확인 {len(missing)}권 (목록 서가가 라벨이 읽힌 서가인데 자기 코드로 읽히지 않음)')
for c in missing:
    m = cat[c]
    print(f'  {c} {m["shelf"]} 연번 {m["seq"]} [{m["call"]}] {m["title"][:26]} | 다른 박스에서 해독된 기록 {"있음(" + str(anyseen[c]) + "박스)" if anyseen[c] else "없음"}')

gap = []
for sh in sorted({cat[c]['shelf'] for c in missing}):
    read = sorted((cat[c]['seq'], books[c]['wx'], c) for c in shelf_books.get(sh, []) if books[c]['cls'] == '정위치')
    sp = [abs(b[1] - a[1]) for a, b in zip(read, read[1:]) if b[0] - a[0] == 1]
    ms = sorted(cat[c]['seq'] for c in missing if cat[c]['shelf'] == sh)
    unl = [c for c, b in books.items() if b['cls'] == '미등록' and b['shelf'] == sh]
    if not read or not sp:
        print(f'  [{sh}] 읽힌 이웃 책이 없어 틈 분석 불가 | 같은 구간의 미등록 책 {len(unl)}권({", ".join(unl)})')
        continue
    spacing = st.median(sp)
    runs, cur = [], [ms[0]]
    for s in ms[1:]:
        if s == cur[-1] + 1:
            cur.append(s)
        else:
            runs.append(cur); cur = [s]
    runs.append(cur)
    for run in runs:
        left = [r for r in read if r[0] < run[0]][-1:]
        right = [r for r in read if r[0] > run[-1]][:1]
        if not left or not right:
            print(f'  [{sh}] 연번 {run[0]}~{run[-1]}: 한쪽 이웃이 없어 틈 분석 불가')
            continue
        m_between = right[0][0] - left[0][0] - 1
        g = abs(right[0][1] - left[0][1])
        ratio = g / spacing
        verdict = '자리 있음(책이 있는데 못 읽었을 가능성)' if ratio >= (1 + (m_between + 1)) / 2 else '자리 없음(실제로 없을 가능성)'
        gap.append(dict(shelf=sh, seq=run, between=m_between, gap_px=g, ratio=ratio, verdict=verdict))
        print(f'  [{sh}] 연번 {run[0]}~{run[-1]} ({len(run)}권): 이웃 {left[0][2]}(연번 {left[0][0]}) ~ {right[0][2]}(연번 {right[0][0]}) 사이 {g:.0f}px = 일반 간격 {spacing:.0f}px의 {ratio:.1f}배 '
              f'(빠진 책이 모두 있으면 약 {m_between + 1}배, 없으면 약 1배) → {verdict} | 같은 서가의 미등록 책 {len(unl)}권')

# ---- 4. 관측 서가별 순서 평가
for flip in (False, True):
    con = dis = 0
    for sh, bs in shelf_books.items():
        good = [c for c in bs if books[c]['cls'] == '정위치']
        for x, y in itertools.combinations(good, 2):
            d = (books[x]['wx'] - books[y]['wx']) * (cat[x]['seq'] - cat[y]['seq'])
            d = -d if flip else d
            con += d > 0; dis += d < 0
    if con >= dis:
        break
sign = -1 if flip else 1
print(f'\n== 관측 서가별 순서 평가{" (진행 방향이 반대라 부호 반전)" if flip else ""}')
print(f'{"서가":11} {"읽힌":>4} {"정위치":>5} {"타서가":>5} {"역전쌍":>5} {"쌍일치":>7} | LIS 후보(관측 서가 기준)')
rep, tot_c, tot_d = {}, 0, 0
for sh in sorted(shelf_books):
    bs = sorted(shelf_books[sh], key=lambda c: sign * books[c]['wx'])
    good = [c for c in bs if books[c]['cls'] == '정위치']
    inv = sum(1 for x, y in itertools.combinations(sorted(good, key=lambda c: sign * books[c]['wx']), 2) if cat[x]['seq'] > cat[y]['seq'])
    pairs = len(good) * (len(good) - 1) // 2
    rank = {c: i for i, c in enumerate(sorted(bs, key=lambda c: ckey(cat[c]['call'])))}
    keep = lis_keep([rank[c] for c in bs])
    cand = [bs[i] for i in range(len(bs)) if i not in keep]
    tot_c += pairs - inv; tot_d += inv
    rep[sh] = dict(read=len(bs), ok=len(good), cross=len(bs) - len(good), inversions=inv, pairs=pairs, candidates=cand)
    print(f'{sh:11} {len(bs):4d} {len(good):5d} {len(bs) - len(good):5d} {inv:5d} {100 * (1 - inv / pairs) if pairs else 100:6.2f}% | {len(cand)}권: ' + ', '.join(f'{c}{"(타서가)" if books[c]["cls"] == "타서가" else ""}' for c in cand))
print(f'쌍별 순서 일치(연번): {tot_c}/{tot_c + tot_d} = {100 * tot_c / max(tot_c + tot_d, 1):.2f}%')
allc = [c for r in rep.values() for c in r['candidates']]
print(f'LIS 오배가 후보 합계 {len(allc)}권 (이 중 타서가 {sum(books[c]["cls"] == "타서가" for c in allc)}권)')

if args.out:
    Path(args.out).write_text(json.dumps(dict(
        labels=[dict(code=c, k=k, wx=x) for k, x, c in labels], books=books, counts=dict(cnt), assigned_ok=ok, assigned_total=len(gt_like),
        wx_only_differs=diff_wx, gap_analysis=gap,
        missing=[dict(code=c, shelf=cat[c]['shelf'], seq=cat[c]['seq'], call=cat[c]['call'], decoded_elsewhere=anyseen[c]) for c in missing], shelves=rep),
        ensure_ascii=False, indent=1, default=float))
    print('saved', args.out)
