#!/usr/bin/env python3
"""E14 14b-5 crop 단위 (Q1, 계획서 14b 5번). E13 13c 와 **같은 crop 집합**(results/e13/crop.json 의 recs: E0 7변형 zxing 이 못 읽은 crop 6,444개 + 읽은 crop 1,000개, 시드 20261220, crop = YOLO 상자 ±10 px)에
기법 T1·T2·T3·T4 와 참고 행 T0·T4o·T2any 를 돌린다. 한 스레드, **단계 0 통과 뒤**(crop 하나당 시간을 함께 재므로).

  run      results/e14/board/crop.json (crop 마다 기법별 읽힌 문자열·시도 안 함 사유·시간(ms: 방향 + 여백 확장 + 읽기)·T3 σ·T2 상태, 방향 불일치 표시)
  report   results/e14/board/crop_14b5.md : 13c 와 같은 표 + 책별 표 + T3·T1 대 T0 부호 검정(결과 전에 정한 "디블러 덕" 문턱, 8-5절)
13c 의 G1·Zr 행은 results/e13/crop.json 에서 그대로 나란히 적는다(다른 날 잰 시간이라 시간은 참고).

부호 검정 정의(결과를 보기 전에 정함): "읽음" = 그 crop 에서 기법이 낸 문자열(정렬한 첫 번째)이 약한 라벨과 같음. 같은 실패 crop 에서 X 만 읽은 수 b, T0 만 읽은 수 c 로 한쪽 이항 검정 P(Y ≥ b | n = b + c, p = 0.5) < 0.05 이고
책 단위로도 "X 만 읽은 책"(X 가 읽은 crop 이 1개 이상이고 T0 는 0개인 책) 수 > "T0 만 읽은 책" 수 여야 "X 가 T0 보다 읽는다"로 쓴다. 약한 라벨이 없는 crop 은 세지 않는다.
사용: venv-dbr/bin/python exp/tech_b_crop.py run|report
"""
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import tech_common as tc  # noqa: E402
import tech_b_lib as B  # noqa: E402

OUT = ROOT / 'results/e14/board'
E13 = ROOT / 'results/e13'
NAMES = ('T0', 'T1', 'T2', 'T2any', 'T3', 'T4', 'T4o')


def cmd_run(lim=None):
    cv2.setNumThreads(1)
    nd9 = B.get_nd9()
    from tech_t1_signal import T1Reader
    from tech_t2_vote import T2Reader
    from tech_t3_deblur import T3Reader
    rds = dict(T0=B.T0Reader(), T1=T1Reader(), T2=T2Reader('vote'), T2any=T2Reader('any'), T3=T3Reader(), T4=B.T4Reader(True), T4o=B.T4Reader(False))
    cj = json.loads((E13 / 'crop.json').read_text(encoding='utf-8'))
    recs = cj['recs']
    if lim:                                   # 점검용(결과 파일 crop_smoke.json, 측정으로 세지 않는다)
        recs = [r for r in recs if r['k'] < lim]
    want = defaultdict(list)
    for idx, r in enumerate(recs):
        want[r['k']].append(idx)
    cap = cv2.VideoCapture(B.VIDEO)
    t0 = time.time()
    out = [None] * len(recs)
    for k in range(max(want) + 1):
        ok, f = cap.read()
        assert ok
        if k not in want:
            continue
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        for idx in want[k]:
            r = recs[idx]
            roi = tuple(r['roi'])
            res = {}
            for nm, rd in rds.items():
                t = time.perf_counter()
                o_list, o_nd = B.run_real(rd, gray, roi, nd9)
                ms = (time.perf_counter() - t) * 1000
                res[nm] = dict(texts=sorted({tx for _f, tx, _c in o_list}), skip=rd.last_skip, ms=ms)
                if nm == 'T3':
                    res[nm]['sigma_k'] = rd.last_info.get('sigma_k')
                elif nm == 'T2':
                    res[nm]['status'] = rd.last_info.get('status')
            ext, _ = B.ext_crop(gray, roi, o_nd)
            res['orient_diff'] = int(tc.orient(ext) != o_nd)          # 시간 밖: 리더가 정한 방향이 nd9(ROI 만 본 것)와 다른가
            out[idx] = dict(k=r['k'], di=r['di'], kind=r['kind'], res=res)
        if k % 500 == 0:
            print(f'  k={k} {time.time() - t0:.0f}s', flush=True)
    (OUT / ('crop_smoke.json' if lim else 'crop.json')).write_text(json.dumps(dict(recs=out, t_start=t0, t_end=time.time(), nd_sha256=B.sha_of(HERE / 'nd.py')), ensure_ascii=False), encoding='utf-8')
    print(f'끝 {time.time() - t0:.0f}s')


def binom_p(b, n):
    from scipy.stats import binom
    return float(binom.sf(b - 1, n, 0.5)) if n > 0 else 1.0


def cmd_report():
    import recall
    import roi_sets as RS
    e13 = json.loads((E13 / 'crop.json').read_text(encoding='utf-8'))
    tau = {int(k): v for k, v in e13['tau'].items()}
    mine = json.loads((OUT / 'crop.json').read_text(encoding='utf-8'))
    base = {(r['k'], r['di']): r for r in e13['recs']}
    R = []
    for m in mine['recs']:
        b = base[(m['k'], m['di'])]
        R.append(dict(b, m=m['res'], kind=m['kind']))
    F = [r for r in R if r['kind'] == 'fail']
    O = [r for r in R if r['kind'] == 'ok']
    GT = recall.GT
    cat_other = set(recall._GT['catalog_other'])

    def first(r, nm):
        t = r['m'][nm]['texts']
        return t[0] if t else None

    def accg(r, k):
        g = r['g'][str(k)]
        return bool(g['att'] and g['ck'] and g['gap'] >= tau[k])
    fns = {nm: (lambda r, nm=nm: first(r, nm)) for nm in NAMES}
    fns['Zr (E13 13c)'] = lambda r: r['zr'][0] if r['zr'] else None
    for k in (1, 2, 4):
        fns[f'G1 τ_{k} (E13 13c)'] = (lambda r, k=k: r['g'][str(k)]['text'] if accg(r, k) else None)
    order = ['Zr (E13 13c)', 'G1 τ_1 (E13 13c)', 'G1 τ_2 (E13 13c)', 'G1 τ_4 (E13 13c)', 'T0', 'T1', 'T2', 'T2any', 'T3', 'T4', 'T4o']
    tag = {'T0': ' (참고 행)', 'T4o': ' (참고 행)', 'T2any': ' (참고 행)'}
    L = ['# E14 14b-5 crop 단위 (보드, 한 스레드, E13 13c 와 같은 crop 집합)', '',
         f'- crop {len(R):,}개 = 실패 crop(E0 7변형 zxing 이 아무것도 못 읽음) {len(F):,}개 + 읽은 crop {len(O):,}개(시드 20261220). crop = YOLO 상자 ±10 px, 그 위에 여백 12모듈 확장(Gallo.prep_roi, 방향은 nd9._orient) 뒤 리더가 방향·소각도를 다시 정한다.',
         f'- 13c 의 G1·Zr 행은 results/e13/crop.json 값(E13 13c, 다른 날 측정)이다. T4 = 같은 crop -> up4,clahe -> ZBar, T4o = 준비 없이 ZBar, T2any = 보기 하나라도 읽으면 받아들임(참고).',
         f'- 방향 불일치(리더가 여백 확장 crop 에서 다시 잰 방향 != nd9 가 ROI 만 보고 정한 방향): {sum(r["m"]["orient_diff"] for r in R)}개 / {len(R)}개.', '',
         '## 실패 crop (E0 7변형이 못 읽음)', '', '| 해독 | 받아들인 crop | 약한 라벨과 같음 | 라벨과 다름 | 라벨 없음·충돌(확인 불가) | 목록 안 | 목록 밖 | 시도 안 함 |', '|---|---|---|---|---|---|---|---|']
    for nm in order:
        fn = fns[nm]
        outs = [(r, fn(r)) for r in F]
        outs = [(r, t) for r, t in outs if t]
        same = sum(1 for r, t in outs if r['label'] == t)
        diff = sum(1 for r, t in outs if r['label'] is not None and r['label'] != t)
        unk = sum(1 for r, t in outs if r['label'] is None)
        inc = sum(1 for r, t in outs if t in GT or t in cat_other)
        if nm in NAMES:
            sk = sum(1 for r in F if r['m'][nm]['skip'])
        elif nm.startswith('G1 τ_1'):
            sk = sum(1 for r in F if not r['g']['1']['att'])
        else:
            sk = '-'
        L.append(f'| {nm}{tag.get(nm, "")} | {len(outs)} | {same} | {diff} | {unk} | {inc} | {len(outs) - inc} | {sk} |')
    L += ['', '## 읽은 crop (오독 확인)', '', '| 해독 | 받아들인 crop | E0 가 읽은 번호와 같음 | 다름(오독) |', '|---|---|---|---|']
    for nm in order:
        fn = fns[nm]
        outs = [(r, fn(r)) for r in O]
        outs = [(r, t) for r, t in outs if t]
        L.append(f'| {nm}{tag.get(nm, "")} | {len(outs)} | {sum(1 for r, t in outs if t in r["e0"])} | {sum(1 for r, t in outs if t not in r["e0"])} |')
    L += ['', '## 시도 안 함 사유 (실패 crop / 읽은 crop)', '', '| 기법 | 실패 crop | 읽은 crop |', '|---|---|---|']
    for nm in NAMES:
        L.append(f'| {nm} | {dict(Counter(r["m"][nm]["skip"] for r in F if r["m"][nm]["skip"]))} | {dict(Counter(r["m"][nm]["skip"] for r in O if r["m"][nm]["skip"]))} |')
    L += ['', '## 시간 (crop 하나당 ms, 한 스레드, 단계 0 통과 뒤; 전체 crop = 실패 + 읽은 crop. 방향 + 여백 확장 + 읽기)', '', '| 해독 | 평균 | 중앙값 | P95 | 시도한 crop 평균 |', '|---|---|---|---|---|']
    for nm in NAMES:
        ts = np.array([r['m'][nm]['ms'] for r in R])
        ta = np.array([r['m'][nm]['ms'] for r in R if not r['m'][nm]['skip']])
        L.append(f'| {nm} | {ts.mean():.1f} | {np.median(ts):.1f} | {np.percentile(ts, 95):.1f} | {ta.mean():.1f} ({len(ta)}개) |')
    L += [f'| Zr (E13 13c) | {np.mean([r["zr_ms"] for r in R]):.1f} | {np.median([r["zr_ms"] for r in R]):.1f} | {np.percentile([r["zr_ms"] for r in R], 95):.1f} | - |', '']
    # 14권 책별
    miss14 = RS.TARGET10 + RS.C1
    cols = ['Zr (E13 13c)', 'G1 τ_1 (E13 13c)'] + list(NAMES)
    L += ['## 놓친 14권 (목표 10권 + C1 4권): 실패 crop 에서 약한 라벨과 같은 번호를 읽은 crop 수 (그 책 실패 crop 수 대비 %)', '', '| 책 | 라벨 트랙 실패 crop 수 | ' + ' | '.join(cols) + ' |', '|---|---|' + '---|' * len(cols)]
    for bk in miss14:
        rs = [r for r in F if r['label'] == bk]
        cells = []
        for nm in cols:
            n_ = sum(1 for r in rs if fns[nm](r) == bk)
            cells.append(f'{n_} ({100 * n_ / max(1, len(rs)):.0f}%)')
        L.append(f'| {bk} ({"목표" if bk in RS.TARGET10 else "C1"}) | {len(rs)} | ' + ' | '.join(cells) + ' |')
    # 부호 검정
    L += ['', '## "디블러 덕" 문턱: X 대 T0 (실패 crop, 약한 라벨과 같음 기준, 결과 전에 정한 규칙)', '',
          '| X | X 만 읽은 crop (b) | T0 만 읽은 crop (c) | 한쪽 p (b ≥ 관측) | X 만 읽은 책 수 | T0 만 읽은 책 수 | 문턱(p < 0.05 ∧ 책 수 X > T0) |', '|---|---|---|---|---|---|---|']
    lab = [r for r in F if r['label'] is not None]
    byb = defaultdict(list)
    for r in lab:
        byb[r['label']].append(r)
    detail = {}
    for X in ('T3', 'T1'):
        b = sum(1 for r in lab if first(r, X) == r['label'] and first(r, 'T0') != r['label'])
        c = sum(1 for r in lab if first(r, X) != r['label'] and first(r, 'T0') == r['label'])
        p = binom_p(b, b + c)
        bx, b0, rows = 0, 0, []
        for bk, rs in sorted(byb.items()):
            nx = sum(1 for r in rs if first(r, X) == bk)
            n0 = sum(1 for r in rs if first(r, 'T0') == bk)
            ox = sum(1 for r in rs if first(r, X) == bk and first(r, 'T0') != bk)
            o0 = sum(1 for r in rs if first(r, X) != bk and first(r, 'T0') == bk)
            bx += (nx >= 1 and n0 == 0)
            b0 += (n0 >= 1 and nx == 0)
            if ox or o0:
                rows.append((bk, len(rs), nx, n0, ox, o0))
        ok = (p < 0.05) and (bx > b0)
        L.append(f'| {X} | {b} | {c} | {p:.3g} | {bx} | {b0} | **{"충족" if ok else "미충족"}** |')
        detail[X] = rows
    for X in ('T3', 'T1'):
        L += ['', f'### 책별 ({X} 대 T0, X 와 T0 가 서로 다르게 읽은 crop 이 있는 책만)', '', f'| 책 | 라벨 트랙 실패 crop | {X} 가 읽음 | T0 가 읽음 | {X} 만 | T0 만 |', '|---|---|---|---|---|---|']
        for bk, n, nx, n0, ox, o0 in detail[X]:
            L.append(f'| {bk} | {n} | {nx} | {n0} | {ox} | {o0} |')
    # T3 σ, T2 상태
    sg = Counter(r['m']['T3'].get('sigma_k') for r in F + O if r['m']['T3'].get('sigma_k') is not None)
    tot = sum(sg.values()) or 1
    st = Counter(r['m']['T2'].get('status') for r in F + O if not r['m']['T2']['skip'])
    L += ['', f'- T3 가 고른 σ(0.4·m / 0.7·m / 1.0·m / 1.4·m, 시도한 crop {tot:,}개): ' + ' / '.join(f'{100 * sg[k] / tot:.0f}%' for k in range(4)) + ' ("추정 m 의 배수"이며 블러 크기가 아니다)',
          f'- T2 상태(시도한 crop): {dict(st)}',
          '- T2·any 의 "음성 수락 수": 실패·읽은 crop 에서 약한 라벨과 다른 번호·목록 밖 번호를 낸 수(위 표 "라벨과 다름", "목록 밖", 읽은 crop "다름")를 본다. 합성 음성 이미지에는 T2·any 를 돌리지 않았다(14b-3 은 T2 본안).',
          '- 14c 생략 규칙(8-4절 6번): 받아들인 crop(같음 + 확인 불가)이 실패 crop 에서 하나도 없는 기법은 14c 안을 돌리지 않는다: ' + ', '.join(
              f'{nm} {sum(1 for r in F if fns[nm](r) and (r["label"] is None or r["label"] == fns[nm](r)))}개 -> ' + ('생략' if not sum(1 for r in F if fns[nm](r) and (r["label"] is None or r["label"] == fns[nm](r))) else '진행') for nm in ('T1', 'T2', 'T3', 'T4')), '']
    (OUT / 'crop_14b5.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    cmd_run(int(sys.argv[2]) if len(sys.argv) > 2 else None) if sys.argv[1] == 'run' else cmd_report()
