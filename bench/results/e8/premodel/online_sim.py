"""온라인(라이브) 오배가 판정 모의: e7_mot 라이브 관측을 프레임 순서로 흘리며
(1) 서가 마감 방식: 다음 서가 라벨 + 60프레임에 그 서가의 LIS 후보 확정
(2) 잠정 방식: 새 책이 들어올 때마다 지금까지 본 책으로 LIS 후보 계산(화면에 바로 표시한다고 가정)"""
import ast, bisect, json, re, statistics as st, sys
from pathlib import Path
from openpyxl import load_workbook
src = Path('exp/order_eval.py').read_text()
mod = ast.parse(src)
ns = {'re': re, 'bisect': bisect, 'CONS': 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ'}
for n in mod.body:
    if isinstance(n, ast.FunctionDef) and n.name in ('ckey', 'lis_keep'):
        exec(compile(ast.Module([n], []), 'x', 'exec'), ns)
ckey, lis_keep = ns['ckey'], ns['lis_keep']
cat = {}
for r in load_workbook('../barcode-reader/csv/4층 책 리스트.xlsx', read_only=True, data_only=True).worksheets[0].iter_rows(min_row=2, values_only=True):
    if r[1]: cat[str(r[1]).strip()] = dict(seq=r[0], shelf=r[2], call=str(r[8] or ''))
rep = sys.argv[1]
L = Path('results/e7/live') / rep
obs = json.load(open(L / 'nd_obs.json'))          # 텍스트 -> [[k, wx], ...]
shelf = json.load(open(L / 'shelf.json'))
labels = shelf['labels']                          # 시간 순
final = json.load(open(L / 'order.json'))
final_c = {c for r in final['shelves'] for c in r['obs']}
NF, TAU, FPS = 4337, 60, 30.0
books = {c: b for c, b in shelf['books'].items() if b['cls'] == '정위치'}
# 서가 마감 프레임
close = {}
for i, lb in enumerate(labels):
    sh = lb['code'].upper()
    close[sh] = int(labels[i + 1]['k']) + TAU if i + 1 < len(labels) else NF - 1
# 관측을 프레임 순으로
ev = sorted((k, c, wx) for c, lst in obs.items() if c in books for k, wx in lst)
def cands(cs, upto):
    if len(cs) < 2: return set()
    wx = {c: st.median([w for k, w in obs[c] if k <= upto]) for c in cs}
    by_pos = sorted(cs, key=lambda c: wx[c])
    rank = {c: i for i, c in enumerate(sorted(cs, key=lambda c: ckey(cat[c]['call'])))}
    keep = lis_keep([rank[c] for c in by_pos])
    return {by_pos[i] for i in range(len(by_pos)) if i not in keep}
# (1) 서가 마감 방식
print(f'== {rep} (1) 서가 마감 방식: 다음 라벨 + {TAU}프레임에 확정')
got = set(); delays = []
for sh, kc in close.items():
    cs = [c for c, b in books.items() if b['shelf'] == sh and min(k for k, _ in obs[c]) <= kc]
    cc = cands(cs, kc); got |= cc
    for c in sorted(cc):
        last = max(k for k, _ in obs[c]); delays.append((kc - last) / FPS)
        print(f'  {sh} 확정 k={kc} ({kc/FPS:.1f}s) 후보 {c} [{cat[c]["call"]}] 마지막으로 화면에 보인 뒤 {(kc-last)/FPS:.1f}s')
print(f'  확정 후보 {len(got)}권, 사후 계산과 같음: {got == final_c}; 화면을 벗어난 뒤 확정까지 중앙값 {st.median(delays):.1f}s, 최대 {max(delays):.1f}s')
# (2) 잠정 방식
seen = {}; cur = {}; ever = set(); first_flag = {}; flips = 0
for k, c, wx in ev:
    sh = books[c]['shelf']
    if c in seen: continue
    seen[c] = k
    cs = [x for x in seen if books[x]['shelf'] == sh]
    cc = cands(cs, k)
    prev = cur.get(sh, set())
    flips += len(prev ^ cc)
    for x in cc - prev: first_flag.setdefault(x, k)
    ever |= cc; cur[sh] = cc
onscreen = sum(1 for c in final_c if c in first_flag and first_flag[c] <= max(kk for kk, _ in obs[c]))
print(f'== (2) 잠정 방식: 새 책이 읽힐 때마다 그 서가의 LIS 다시 계산')
print(f'  한 번이라도 후보로 표시된 책 {len(ever)}권 (최종 후보 {len(final_c)}권, 최종에 없는데 잠깐 표시된 책 {len(ever - final_c)}권: {sorted(ever - final_c)})')
print(f'  후보 표시 변화(켜짐·꺼짐) 총 {flips}회; 최종 후보 중 처음 표시될 때 책이 아직 화면에 있던 책 {onscreen}/{len(final_c)}')
