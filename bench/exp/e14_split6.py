#!/usr/bin/env python3
"""E14 14e 전 오프라인 집계 (계획서 8-14절 "꼭 적을 해석" 1, 8-16절 3번, 8-18절 14e 지시 1번, Codex 권고 2). 14c 자료(results/e14/offline/*.json)만 쓴다. 보드 측정이 아니다.
·c 뒤 책이 갈린 6권(T3·c 에만 남은 4권, Zr·c 에만 남은 2권)마다, **떨어진 쪽**(그 책이 ·c 뒤 안 남은 안)의 대체 해독 원 출력을 본다.
  분류(결과를 보기 전에 정한 규칙): 위치 있는 원 출력의 서로 다른 프레임 수가
    0         = "위치 있는 원 출력 없음"(원 출력이 아예 없는 경우와 위치 없는 출력만 있는 경우를 따로 센다. 반복이 부족했다고도 못 하고 못 읽었다고도 못 한다)
    1         = "반복 부족"
    2 이상    = 관측 쌍(서로 다른 프레임)마다 프레임 간격(≤ 15)과 움직임 보정 거리(≤ 25 px)를 **같은 쌍에서 함께** 판정한다. 둘 다 충족한 쌍이 없으면(모든 쌍이 간격이나 거리로 떨어짐) "합의 조건", 그 밖은 "가설".
                (떨어진 쪽에 둘 다 충족한 쌍이 있는데 ·c 뒤 책이 아니라면 점검 실패로 따로 적는다.)
  위치 없는 출력(c = None)은 따로 센다. 이 분류는 관찰된 원 출력에 대한 설명이고 기법의 인과 효과로 쓰지 않는다.
  같은 표를 반대쪽 안(그 책이 ·c 뒤 남은 쪽)에도 적는다(참고).
사용: venv-lab/bin/python -I exp/e14_split6.py   -> results/e14/split6.md, split6.json
"""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e13_motion  # noqa: E402
import e14_report as R14  # noqa: E402
import recall  # noqa: E402

OUT = ROOT / 'results/e14'
WIN, DIST = R14.WIN, R14.DIST
T3, ZR = 'T3randf_4', 'Zrrandf_4'
BOOKS = [('0125775', ZR), ('0212787', ZR), ('0250932', ZR), ('0250937', ZR), ('0248921', T3), ('0395349', T3)]   # (책, 떨어진 쪽 안)


def obs_of(res, book, PX, PY):
    rows = [e for e in res['fb_log'] if e['text'] == book]
    pos = [dict(k=int(e['k']), roi=e['roi'], c=e['c'], wx=e['c'][0] - float(PX[int(e['k'])]), wy=e['c'][1] - float(PY[int(e['k'])])) for e in rows if e['c'] is not None]
    return rows, pos


def pairs_of(pos):
    """서로 다른 프레임 관측 쌍 전부: (k1, k2, 간격, 거리, 간격 충족, 거리 충족)"""
    out = []
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            a, b = pos[i], pos[j]
            if a['k'] == b['k']:
                continue
            x, y = (a, b) if a['k'] < b['k'] else (b, a)
            dk = y['k'] - x['k']
            d = float(np.hypot(x['wx'] - y['wx'], x['wy'] - y['wy']))
            out.append((x['k'], y['k'], dk, d, dk <= WIN, d <= DIST))
    return sorted(out)


def classify(rows, pos):
    nf = len({o['k'] for o in pos})
    if nf == 0:
        return '위치 있는 원 출력 없음' + (' (원 출력 자체가 없음)' if not rows else f' (위치 없는 원 출력 {len(rows)}건만 있음)'), []
    if nf == 1:
        return '반복 부족', []
    ps = pairs_of(pos)
    if all((not p[4]) or (not p[5]) for p in ps):      # 간격과 거리를 함께 만족하는 쌍이 없다
        return '합의 조건', ps
    return '가설', ps      # 그 밖(떨어진 쪽에 합의를 지날 쌍이 있는데도 ·c 뒤 없다면 아래 점검에서 걸린다)


def main():
    PX, PY = e13_motion.load()
    arms = {n: json.loads((OUT / f'offline/{n}.json').read_text(encoding='utf-8')) for n in (T3, ZR)}
    cs = {n: R14.make_c(arms[n], PX, PY) for n in arms}
    r0 = json.loads((OUT / 'offline/R0n.json').read_text(encoding='utf-8'))
    r0b = {t for t in r0['texts'] if t in recall.GT}
    keep = {n: {t for t in cs[n]['texts'] if t in recall.GT} - r0b for n in arms}       # ·c 뒤 새 책(기준선 R0n 대비 정답 책)
    only_t3, only_zr, both = sorted(keep[T3] - keep[ZR]), sorted(keep[ZR] - keep[T3]), sorted(keep[T3] & keep[ZR])
    want = {'0125775', '0212787', '0250932', '0250937'}, {'0248921', '0395349'}
    L = ['# E14 14e 전 오프라인 집계: ·c 뒤 갈린 6권 분류 (14c 자료만, 보드 측정 아님)', '',
         '계획서 8-14절 "꼭 적을 해석" 1, 8-16절 3번, 8-18절 14e 지시 1번, Codex 권고 2. 입력: `results/e14/offline/{T3randf_4,Zrrandf_4,R0n}.json`의 대체 해독 원 출력(fb_log)과 `results/e13/motion_full.npz`(14c ·c와 같은 움직임). '
         f'합의 규칙은 14c ·c와 같다(같은 문자열, 서로 다른 프레임, |Δ프레임| ≤ {WIN}, 움직임 보정 뒤 거리 ≤ {DIST:.0f} px). `exp/e14_split6.py` sha256 `{hashlib.sha256((HERE / "e14_split6.py").read_bytes()).hexdigest()}`.', '',
         f'- ·c 뒤 새 책(기준선 R0n 정답 {len(r0b)}권 대비): T3·c {len(keep[T3])}권, Zr·c {len(keep[ZR])}권. 공통 {len(both)}권 {both}, T3 에만 {len(only_t3)}권 {only_t3}, Zr 에만 {len(only_zr)}권 {only_zr}.',
         f'- 8-14절의 대상 6권과 같은가: T3 에만 = {"같음" if set(only_t3) == want[0] else "**다름**"}, Zr 에만 = {"같음" if set(only_zr) == want[1] else "**다름**"}.', '',
         '분류 규칙(결과 전에 정함): 떨어진 쪽의 **위치 있는 원 출력의 서로 다른 프레임 수** 0 = "위치 있는 원 출력 없음"(원 출력 자체가 없는 경우와 위치 없는 출력만 있는 경우를 따로 센다), 1 = "반복 부족", 2 이상 = 모든 관측 쌍을 간격(≤ 15)과 거리(≤ 25 px)로 **같은 쌍에서 함께** 판정해 모든 쌍이 떨어졌으면 "합의 조건", 그 밖은 "가설". 위치 없는 출력은 따로 센다. '
         '이 분류는 관찰된 원 출력에 대한 설명이고 기법의 인과 효과가 아니다.', '']
    same_sel = arms[T3]['sel_log'] == arms[ZR]['sel_log']
    sel_set = {n: {tuple(x) for x in arms[n]['sel_log']} for n in arms}
    L += [f'- 두 안이 고른 ROI(sel_log: 프레임·박스·순서)는 {"**완전히 같다**" if same_sel else "**다르다**"}(T3randf_4 {len(arms[T3]["sel_log"])}줄, Zrrandf_4 {len(arms[ZR]["sel_log"])}줄). 그래서 한 안이 읽고 다른 안이 못 읽은 프레임은 "고르기에서 안 뽑힘"이 아니라 같은 ROI 를 시도해 한 쪽만 읽은 경우다(아래 "시도했으나 못 읽음" 열).', '']
    res_json = []
    L += ['## 1. 요약표 (떨어진 쪽 기준)', '', '| 책 | ·c 뒤 남은 쪽 | 떨어진 쪽 | 떨어진 쪽 원 출력 건수 / 위치 있음 / 위치 없음 | 위치 있는 서로 다른 프레임 수 | 관측 쌍 수 | 간격 ≤ 15 쌍 | 거리 ≤ 25 쌍 | 둘 다 충족 쌍 | 남은 쪽이 읽은 (프레임, ROI) 수 / 그중 떨어진 쪽도 시도 / 시도했으나 못 읽음 | 분류 |', '|---|---|---|---|---|---|---|---|---|---|---|']
    detail = []
    for book, lost in BOOKS:
        kept = ZR if lost == T3 else T3
        # 떨어진 쪽 안(lost)의 원 출력으로 분류, 남은 쪽(kept)은 참고
        r_l, p_l = obs_of(arms[lost], book, PX, PY)
        cl, ps = classify(r_l, p_l)
        r_k, p_k = obs_of(arms[kept], book, PX, PY)
        ck, ps_k = classify(r_k, p_k)
        nf_l = len({o['k'] for o in p_l})
        kr = {(int(e['k']), tuple(e['roi'])) for e in r_k}
        tried = {x for x in kr if (x[0], *x[1]) in sel_set[lost]}
        lread = {(int(e['k']), tuple(e['roi'])) for e in r_l}
        failed = tried - lread
        L.append(f'| {book} | {kept} | {lost} | {len(r_l)} / {len(p_l)} / {len(r_l) - len(p_l)} | {nf_l} | {len(ps)} | {sum(1 for p in ps if p[4])} | {sum(1 for p in ps if p[5])} | {sum(1 for p in ps if p[4] and p[5])} | {len(kr)} / {len(tried)} / {len(failed)} | **{cl}** |')
        detail.append((book, lost, kept, r_l, p_l, ps, cl, r_k, p_k, ps_k))
        res_json.append(dict(book=book, lost=lost, kept=kept, cls=cl, kept_roi_frames=len(kr), lost_tried=len(tried), lost_tried_failed=len(failed), lost_raw=len(r_l), lost_pos=len(p_l), lost_nopos=len(r_l) - len(p_l), lost_frames=sorted({o['k'] for o in p_l}),
                             pairs=[dict(k1=p[0], k2=p[1], dk=p[2], dist=round(p[3], 1), gap_ok=p[4], dist_ok=p[5]) for p in ps], kept_raw=len(r_k), kept_pos=len(p_k), kept_frames=sorted({o['k'] for o in p_k})))
    L += ['', '## 2. 책마다 (떨어진 쪽 / 남은 쪽 참고)', '']
    for book, lost, kept, r_l, p_l, ps, cl, r_k, p_k, ps_k in detail:
        L += [f'### {book}: 떨어진 쪽 {lost} → **{cl}**', '',
              f'- 떨어진 쪽({lost}) 원 출력 {len(r_l)}건: 위치 있음 {len(p_l)}건(프레임 {sorted({o["k"] for o in p_l}) or "-"}), 위치 없음 {len(r_l) - len(p_l)}건.']
        if len(p_l):
            L += ['', '| 프레임 | ROI | 화면 중심 c | 세계 좌표(c − 누적 이동량) |', '|---|---|---|---|']
            L += [f'| {o["k"]} | {o["roi"]} | {o["c"]} | ({o["wx"]:.1f}, {o["wy"]:.1f}) |' for o in sorted(p_l, key=lambda z: z['k'])]
        if ps:
            L += ['', f'관측 쌍(서로 다른 프레임) {len(ps)}개 — 간격과 거리를 같은 쌍에서:', '', '| 쌍(프레임) | 간격 | 간격 ≤ 15 | 보정 거리 px | 거리 ≤ 25 | 둘 다 |', '|---|---|---|---|---|---|']
            L += [f'| {p[0]} – {p[1]} | {p[2]} | {"O" if p[4] else "X"} | {p[3]:.1f} | {"O" if p[5] else "X"} | {"O" if p[4] and p[5] else "X"} |' for p in ps[:40]]
            if len(ps) > 40:
                L.append(f'(앞 40개만. 전체 {len(ps)}개, 둘 다 충족 {sum(1 for p in ps if p[4] and p[5])}개)')
            if len(p_l) >= 2:
                nb = sorted({o['k'] for o in p_l})
                L += ['', f'이웃 프레임 사이 간격(정렬한 서로 다른 프레임): {[b - a for a, b in zip(nb, nb[1:])]}']
        L += ['', f'- 참고(남은 쪽 {kept}): 원 출력 {len(r_k)}건, 위치 있음 {len(p_k)}건, 서로 다른 프레임 {len({o["k"] for o in p_k})}개 {sorted({o["k"] for o in p_k})[:12]}, 둘 다 충족한 쌍 {sum(1 for p in ps_k if p[4] and p[5])}개.', '']
    ok = all(not any(p[4] and p[5] for p in c[5]) for c in detail)
    L += ['## 3. 읽는 법과 한계', '',
          '- 점검: 떨어진 쪽에 "간격과 거리를 둘 다 충족한 쌍"이 하나도 없어야 한다(있다면 ·c 가 그 책을 남겼을 것이다). ' + ('**점검 통과.**' if ok else '**점검 실패: 위 표 참고.**'),
          '- "시도" = 그 (프레임, ROI)가 고른 ROI 줄(sel_log)에 있다는 뜻이다. T3 의 "시도 안 함"(few_runs, too_small; 호출의 88%)도 시도로 센다. 두 안의 고른 ROI 줄이 같으므로 "남은 쪽이 읽은 (프레임, ROI)"는 떨어진 쪽도 모두 시도했고, 시도했으나 못 읽은 수가 두 안의 읽기 차이다. 못 읽은 이유(해독 실패인지 시도 안 함인지)는 이 집계가 가르지 않는다.',
          '- "반복 부족" = 위치 있는 서로 다른 프레임이 1개라 합의 쌍을 만들 수 없었다는 관찰이다. 그 프레임에서 다시 읽히지 않은 이유(고르기에서 안 뽑힘, 해독 실패 등)는 이 집계가 가르지 않는다.',
          '- "위치 있는 원 출력 없음" = 반복이 부족했는지, 아예 해독하지 못했는지 가를 수 없다. 이 책의 ROI 를 randf 가 뽑았는지는 sel_log 로 따로 볼 수 있으나 이 표에 넣지 않았다.',
          '- "합의 조건" = 위치 있는 서로 다른 프레임이 2개 이상인데 모든 쌍이 간격이나 거리로 떨어졌다는 관찰이다. 합의 규칙(15프레임, 25 px)의 문턱이 원인이라는 말이 아니라, 같은 문자열이 서로 먼 자리·시점에서만 읽혔다는 뜻이다.',
          '- 원 출력 수나 프레임 수가 많은 쪽이 남았다는 사실만으로 원인을 정하지 않는다. 6권이라는 작은 수의 책 단위 관찰이고, 영상은 1개이며 randf 시드 1개다(승자 편향과 시드 변동을 가르지 못한다).', '']
    (OUT / 'split6.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    (OUT / 'split6.json').write_text(json.dumps(dict(only_t3=only_t3, only_zr=only_zr, both=both, books=res_json), ensure_ascii=False, indent=1), encoding='utf-8')
    print('\n'.join(L))
    if not ok or set(only_t3) != want[0] or set(only_zr) != want[1]:
        sys.exit(6)


if __name__ == '__main__':
    main()
