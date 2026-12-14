"""E7 7b/7c 기준표: order_eval.py --out JSON, shelf_assign.py --out JSON, nd_order 의 codes JSON 으로 계획서 §5 단계 2의 '7b 성공 기준' 표를 채운다.
기준값은 계획서(plans/E7_nd9_order_20261211.md)에 실행 전에 고정된 값을 그대로 쓴다. 이 스크립트는 값과 기준의 기계적 비교만 하며, 최종 판정은 계획 세션이 한다.
사용: venv-lab/bin/python exp/e7_table.py --order ORDER.json --shelf SHELF.json --codes CODES.json
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument('--order', required=True)
ap.add_argument('--shelf', required=True)
ap.add_argument('--codes', required=True)
args = ap.parse_args()
o, s, codes = json.load(open(args.order)), json.load(open(args.shelf)), json.load(open(args.codes))
E4_UNLISTED = {'0630666', '0727331', '0810276', '0810281', '0810284', '0810285'}
KNOWN = '0372674'
unl = {c for c, b in s['books'].items() if b['cls'] == '미등록'}
new_unl = sorted(unl - E4_UNLISTED)
cross = sorted(c for c, b in s['books'].items() if b['cls'] == '타서가')
fp_cands = sorted(set(c for r in o['shelves'] for c in r['obs']) - set(c for r in o['shelves'] for c in r['cat']))
fn_cands = sorted(set(c for r in o['shelves'] for c in r['cat']) - set(c for r in o['shelves'] for c in r['obs']))
rows = [
    ('쌍별 순서 일치(연번 기준)', '≥ 99.5%', f'{100 * o["pair_agree"]:.2f}% ({o["books_ordered"]}권 중 역전 {o["inversions"]}쌍)', o['pair_agree'] >= 0.995),
    (f'{KNOWN} 읽힘 + 관측 후보', '읽힘, 후보에 듦', f'읽힘 {KNOWN in codes}, 관측 후보 {o["known_in_obs"]}', KNOWN in codes and bool(o['known_in_obs'])),
    ('관측에만 있는 후보', '≤ 2권 (0372674 포함)', f'{len(fp_cands)}권 {fp_cands}', len(fp_cands) <= 2),
    ('목록 시점에만 있는 후보', '≤ 1권', f'{len(fn_cands)}권 {fn_cands}', len(fn_cands) <= 1),
    ('라벨 읽힘', '12/12', f'{len(s["labels"])}/12', len(s['labels']) == 12),
    ('목록 책 중 관측 서가 ≠ 목록 서가', '0권', f'{len(cross)}권 {cross}', len(cross) == 0),
    ('미등록 7자리 코드', 'E4의 6권과 같거나 부분집합 (새 코드는 전부 목록으로 보고)', f'{len(unl)}권 {sorted(unl)}' + (f' | 새 코드 {new_unl}' if new_unl else ' | 새 코드 없음'), not new_unl),
]
print(f'{"항목":28} {"기준":34} {"값":70} 기준 충족')
for name, crit, val, ok in rows:
    print(f'{name:28} {crit:34} {val:70} {"예" if ok else "아니오"}')
print(f'\n참고: 후보 합계 관측 {o["candidates_obs"]}권 / 목록 시점 {o["candidates_cat"]}권, 일치 {o["tp"]}, 관측만 {o["fp"]}, 목록만 {o["fn"]} | 서가 배정 일치 {s["assigned_ok"]}/{s["assigned_total"]} | 분류 {s["counts"]}')
print(f'참고: 읽힌 책 중 목록 정답 서가 책 {o["books_ordered"]}권')
