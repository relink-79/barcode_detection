#!/usr/bin/env python3
"""E13 13b 분석(τ_k, 구현 확인, 조건별 표)과 시간 관문. e13_synth.py 의 tau·time 부분. 계획서 13b-3~5

τ_k 규칙(계획서 13b-3, 결과 전에 고정):
- N_k = k × 4,337, 목표 오수락률 FA_k = 0.5 / N_k.
- τ_k = 아래 두 조건을 모두 만족하는 가장 작은 τ (격자 0.001 간격). 둘 다 Clopper-Pearson 한쪽 95% 상한 ≤ FA_k.
  (가) 양성(108,000장)에서 다른 번호로 받아들인 비율  (나) 음성(120,000장)에서 무엇이든 받아들인 비율. 받아들임 = 체크섬 맞음 ∧ 상대 비용 차 ≥ τ.
  TWO(나란한 책 바코드 둘)에서 그 두 번호 중 하나를 낸 것은 (나)에서 빼고 따로 센다.
- 안: 'full' = 프로필 3개 × σ 4개에서 비용이 가장 낮은 것(본안). 'cfirst' = 가운데 프로필에서 받아들여지면 그것, 아니면 full (계획 13b-5 대책 2).
구현 확인(13b-4): 블러 0.5(가장 약한 블러), 모듈 폭 ≥ 2.0 px 양성에서 G1(체크섬만, τ = 0)이 95% 이상 정독해야 한다(95% 는 결과 전에 정한 '거의 다'의 기준).
"""
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e13_synth as E  # noqa: E402
import synth_gen as sg  # noqa: E402
from gallo import Gallo  # noqa: E402

OUT = E.OUT
FRAMES = 4337


def cp_upper(x, n, conf=0.95):
    from scipy.stats import beta
    if x >= n:
        return 1.0
    if x == 0:
        return 1 - (1 - conf) ** (1.0 / n)
    return float(beta.ppf(conf, x + 1, n - x))


def x_max(n, fa):
    x = -1
    while cp_upper(x + 1, n) <= fa:
        x += 1
        if x > 10 ** 6:
            break
    return x    # -1: x = 0 도 못 만족


def build(recs):
    N = len(recs)
    kind = np.array([r['kind'] for r in recs])
    pos = kind == 'POS'

    def own(r):
        if r['kind'] == 'POS':
            return None
        return r['kind'] == 'TWO'

    def a_full(r):
        t = r['text']
        return (bool(r['att'] and r['ck']), r['gap'] if r['gap'] is not None else -1.0, t)

    def a_c(r):
        v = r['pp'].get('c')
        if v is None or v[6] is not None:
            return (False, -1.0, None)
        return (bool(v[1]), v[2] if v[2] is not None else -1.0, v[0])
    A = {}
    for name, fn in (('full', a_full), ('c', a_c)):
        ck = np.zeros(N, bool)
        gap = np.zeros(N)
        eq = np.zeros(N, bool)      # 양성: 정답 번호, 음성 TWO: 두 번호 중 하나
        for i, r in enumerate(recs):
            c, g, t = fn(r)
            ck[i], gap[i] = c, g
            if t is not None:
                eq[i] = (t == r['truth'][0]) if r['kind'] == 'POS' else (r['kind'] == 'TWO' and t in r['truth'])
        A[name] = (ck, gap, eq)
    return kind, pos, A


def outcome(A, variant, tau):
    """-> (acc, eq) 배열"""
    ckf, gf, eqf = A['full']
    if variant == 'full':
        return ckf & (gf >= tau), eqf
    ckc, gc, eqc = A['c']
    ac = ckc & (gc >= tau)
    af = ckf & (gf >= tau)
    return ac | af, np.where(ac, eqc, eqf)


def counts(kind, pos, A, variant, tau):
    acc, eq = outcome(A, variant, tau)
    neg = ~pos
    return dict(pos_ok=int((acc & eq & pos).sum()), pos_wrong=int((acc & ~eq & pos).sum()), neg_false=int((acc & ~eq & neg).sum()), neg_own=int((acc & eq & neg).sum()))


def pick_tau(kind, pos, A, variant, fa, npos, nneg):
    xp, xn = x_max(npos, fa), x_max(nneg, fa)
    if xp < 0 or xn < 0:
        return None, dict(xp=xp, xn=xn)
    gmax = max(float(np.max(A['full'][1])), float(np.max(A['c'][1])))
    for tau in np.round(np.arange(0.0, max(gmax, 1.0) + 0.002, 0.001), 3):
        c = counts(kind, pos, A, variant, tau)
        if c['pos_wrong'] <= xp and c['neg_false'] <= xn:
            return float(tau), dict(xp=xp, xn=xn, **c)
    return None, dict(xp=xp, xn=xn)


def cmd_tau(a):
    recs = E.load_all()
    kind, pos, A = build(recs)
    npos, nneg = int(pos.sum()), int((~pos).sum())
    kc = Counter(kind)
    L = ['# E13 13b 합성 검증 결과 (해독 시간은 여기서 쓰지 않음)', '',
         f'- 양성 {npos}장(540조건 × 200), 음성 {nneg}장: ' + ', '.join(f'{k} {kc[k]}' for k in ['SHELF', 'LEN', 'EAN', 'TEXT', 'STRIPE', 'CUT', 'TWO']),
         '- 규칙은 `exp/e13_synth_report.py` 머리말(결과 전에 고정). 합성 번호는 무작위 7자리, 시드 양성 20261216·음성 20261217.',
         '- 양성 격자: 모듈 폭 9 × 블러 4 × 잡음 3 × 회전 5(0, ±2, ±4) = 540조건 × 200장 = 108,000장.', '']
    taus = {}
    for variant in ('full', 'cfirst'):
        taus[variant] = {}
        L += [f'## τ_k ({variant})', '', '| k | N_k | FA_k | 허용 오수락(양성/음성) | τ_k | 양성 정독 | 양성 오수락 | 음성 오수락 | 음성 TWO 자기 번호 |', '|---|---|---|---|---|---|---|---|---|']
        for k in (1, 2, 4):
            fa = 0.5 / (k * 4337)
            tau, info = pick_tau(kind, pos, A, variant, fa, npos, nneg)
            taus[variant][k] = tau
            if tau is None:
                L.append(f'| {k} | {k * 4337} | {fa:.2e} | {info["xp"]}/{info["xn"]} | **없음** | - | - | - | - |')
            else:
                L.append(f'| {k} | {k * 4337} | {fa:.2e} | {info["xp"]}/{info["xn"]} | **{tau}** | {info["pos_ok"]} ({info["pos_ok"] / npos:.1%}) | {info["pos_wrong"]} | {info["neg_false"]} | {info["neg_own"]} |')
        L.append('')
    (OUT / 'synth_tau.json').write_text(json.dumps(taus), encoding='utf-8')
    tau_ref = taus['full'][4] if taus['full'][4] is not None else 0.0
    # 체크섬만(τ=0)과 τ_k 에서의 음성 종류별
    L += ['## 음성 종류별 (full)', '', '| 종류 | 장수 | 시도 | 체크섬 통과(τ=0) | ' + ' | '.join(f'τ_{k} 통과' for k in (1, 2, 4)) + ' | TWO 자기 번호(τ_4) | zxing nd9식 읽음 | zxing up4,clahe 읽음 |', '|---|---|---|---|---|---|---|---|---|---|']
    for kd in ['SHELF', 'LEN', 'EAN', 'TEXT', 'STRIPE', 'CUT', 'TWO']:
        m = kind == kd
        sub = [r for r in recs if r['kind'] == kd]
        att = sum(r['att'] for r in sub)
        row = [kd, str(int(m.sum())), str(att)]
        acc0, eq0 = outcome(A, 'full', 0.0)
        row.append(str(int((acc0 & ~eq0 & m).sum())))
        for k in (1, 2, 4):
            t = taus['full'][k]
            if t is None:
                row.append('-')
            else:
                acc, eq = outcome(A, 'full', t)
                row.append(str(int((acc & ~eq & m).sum())))
        acc, eq = outcome(A, 'full', tau_ref)
        row.append(str(int((acc & eq & m).sum())))
        zn = sum(1 for r in sub if r['zn'] and not (kd == 'TWO' and set(r['zn']) <= set(r['truth'])))
        zz = sum(1 for r in sub if r['zz'] and not (kd == 'TWO' and set(r['zz']) <= set(r['truth'])))
        row += [str(zn), str(zz)]
        L.append('| ' + ' | '.join(row) + ' |')
    # 시도 안 함 사유
    L += ['', '## 시도 안 함 사유 (G1, 전체 프로필에서 시도 못 함)', '', '| 집합 | 장수 | 시도 안 함 | 사유 |', '|---|---|---|---|']
    for kd in ['POS', 'SHELF', 'LEN', 'EAN', 'TEXT', 'STRIPE', 'CUT', 'TWO']:
        sub = [r for r in recs if r['kind'] == kd]
        na = [r for r in sub if not r['att']]
        L.append(f'| {kd} | {len(sub)} | {len(na)} | {dict(Counter(r["reason"] for r in na))} |')
    # 구현 확인
    P = [r for r in recs if r['kind'] == 'POS']
    chk = [r for r in P if r['cond'][1] == 0.5 and r['cond'][0] >= 2.0]
    ok0 = sum(1 for r in chk if r['att'] and r['ck'] and r['text'] == r['truth'][0])
    chk2 = [r for r in chk if r['cond'][2] == 2 and r['cond'][3] == 0]
    ok2 = sum(1 for r in chk2 if r['att'] and r['ck'] and r['text'] == r['truth'][0])
    L += ['', '## 13b-4 구현 확인', '',
          f'- 블러 0.5, 모듈 폭 ≥ 2.0 px (잡음·회전 전체) 양성 {len(chk)}장에서 G1(체크섬만) 정독 {ok0} ({ok0 / max(len(chk), 1):.1%}). 기준 95%: **{"통과" if ok0 / max(len(chk), 1) >= 0.95 else "미달(버그로 보고 고친다)"}**',
          f'- 같은 조건에서 잡음 2·회전 0 만: {ok2}/{len(chk2)} ({ok2 / max(len(chk2), 1):.1%})', '']
    # 조건별 정독표 (τ_4, τ_1)
    for k in (4, 1):
        t = taus['full'][k]
        if t is None:
            continue
        acc, eq = outcome(A, 'full', t)
        good = acc & eq
        L += [f'## 양성 정독률 (full, τ_{k} = {t}): 모듈 폭 × 블러 (잡음·회전 평균, 칸당 3,000장)', '', '| 모듈 폭 \\ 블러 | ' + ' | '.join(str(b) for b in sg.BLUR_GRID) + ' |', '|---|' + '---|' * len(sg.BLUR_GRID)]
        idx = [i for i, r in enumerate(recs) if r['kind'] == 'POS']
        cond = np.array([recs[i]['cond'] for i in idx])
        g = good[idx]
        for m in sg.M_GRID:
            row = []
            for b in sg.BLUR_GRID:
                sel = (cond[:, 0] == m) & (cond[:, 1] == b)
                row.append(f'{g[sel].mean():.1%}')
            L.append(f'| {m}{" **" if 1.5 <= m <= 1.8 else ""} | ' + ' | '.join(row) + ' |')
        sel = (cond[:, 0] >= 1.5) & (cond[:, 0] <= 1.8)
        L += ['', f'- 목표 책 모듈 폭 1.5~1.8 px 칸 전체: 정독 {g[sel].mean():.1%} ({int(g[sel].sum())}/{int(sel.sum())})']
        for nm, col, vals in (('잡음', 2, sg.NOISE_GRID), ('회전', 3, sg.ROT_GRID)):
            L.append(f'- 1.5~1.8 px 칸, {nm}별: ' + ', '.join(f'{v}: {g[sel & (cond[:, col] == v)].mean():.1%}' for v in vals))
        L.append('')
    # 비교: zxing, G2
    idx = np.array([i for i, r in enumerate(recs) if r['kind'] == 'POS'])
    cond = np.array([recs[i]['cond'] for i in idx])
    zn = np.array([recs[i]['zn'] == recs[i]['truth'] for i in idx])
    zz = np.array([recs[i]['zz'] == recs[i]['truth'] for i in idx])
    znw = np.array([bool(recs[i]['zn']) and recs[i]['zn'] != recs[i]['truth'] for i in idx])
    zzw = np.array([bool(recs[i]['zz']) and recs[i]['zz'] != recs[i]['truth'] for i in idx])
    acc, eq = outcome(A, 'full', tau_ref)
    g1 = (acc & eq)[idx]
    g1_0 = np.array([bool(recs[i]['att'] and recs[i]['ck'] and recs[i]['text'] == recs[i]['truth'][0]) for i in idx])
    sel = (cond[:, 0] >= 1.5) & (cond[:, 0] <= 1.8)
    L += ['## 해독기 비교 (양성 정독률)', '', f'G1 은 τ_4 = {tau_ref} 적용. 오독 = 다른 번호를 낸 것.', '', '| 집합 | G1(τ_4) | G1(체크섬만) | zxing nd9식(up2) | zxing up4,clahe | zxing 오독 nd9식 | zxing 오독 up4,clahe |', '|---|---|---|---|---|---|---|']
    for nm, s in (('양성 전체', np.ones(len(idx), bool)), ('1.5~1.8 px', sel), ('모듈 폭 ≥ 2.0', cond[:, 0] >= 2.0), ('모듈 폭 ≤ 1.25', cond[:, 0] <= 1.25)):
        L.append(f'| {nm} ({int(s.sum())}) | {g1[s].mean():.1%} | {g1_0[s].mean():.1%} | {zn[s].mean():.1%} | {zz[s].mean():.1%} | {int(znw[s].sum())} | {int(zzw[s].sum())} |')
    g2i = [i for i in idx if recs[i]['g2'] is not None]
    if g2i:
        n2 = len(g2i)
        g2ok = sum(1 for i in g2i if recs[i]['g2'][1] and recs[i]['g2'][2] >= tau_ref and recs[i]['g2'][0] == recs[i]['truth'][0])
        g2w = sum(1 for i in g2i if recs[i]['g2'][1] and recs[i]['g2'][2] >= tau_ref and recs[i]['g2'][0] != recs[i]['truth'][0])
        g1ok = sum(1 for i in g2i if outcome(A, 'full', tau_ref)[0][i] and outcome(A, 'full', tau_ref)[1][i])
        ng = [i for i, r in enumerate(recs) if r['kind'] != 'POS' and r['g2'] is not None]
        ng2f = sum(1 for i in ng if recs[i]['g2'][1] and recs[i]['g2'][2] >= tau_ref and not (recs[i]['kind'] == 'TWO' and recs[i]['g2'][0] in recs[i]['truth']))
        ng1f = sum(1 for i in ng if outcome(A, 'full', tau_ref)[0][i] and not outcome(A, 'full', tau_ref)[1][i])
        L += ['', f'G2(참고, 이미지의 1/4: 양성 {n2}장, 음성 {len(ng)}장), 같은 τ_4 = {tau_ref}: G2 정독 {g2ok} ({g2ok / n2:.1%}) / 같은 장에서 G1 {g1ok} ({g1ok / n2:.1%}); G2 양성 오수락 {g2w}, 음성 오수락 {ng2f} (같은 장에서 G1 음성 오수락 {ng1f})', '']
    (OUT / 'synth_report.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


# ------------------------------------------------------------------ 시간 관문
def cmd_time(a):
    import cv2
    from nd import NDPipeline
    taus = json.loads((OUT / 'synth_tau.json').read_text(encoding='utf-8'))
    tau1 = taus['full'].get('1') or 0.0
    rng = np.random.default_rng(20261218)
    # (1) 합성 m 1.5~1.8 양성 crop 600장 (블러·잡음·회전은 격자에서 무작위)
    syn = []
    for _ in range(600):
        m = float(rng.choice([1.5, 1.6, 1.7, 1.8]))
        bl, nz, rt = float(rng.choice(sg.BLUR_GRID)), float(rng.choice(sg.NOISE_GRID)), float(rng.choice(sg.ROT_GRID))
        syn.append(sg.make_positive(rng, sg.rand_number(rng), m, bl, nz, rt))
    # (2) 실제 실패 ROI 무작위 N개(시드 고정)
    rois = []
    for ln in open(OUT / 'nd9_rois.jsonl', encoding='utf-8'):
        d = json.loads(ln)
        for r in d['rois']:
            if not r[6]:
                rois.append((d['k'], r[0], r[1], r[2], r[3]))
    pick = sorted(rng.choice(len(rois), size=min(a.ref_rois, len(rois)), replace=False))
    want = defaultdict(list)
    for i in pick:
        want[rois[i][0]].append(rois[i][1:])
    cap = cv2.VideoCapture(E.ROOT.parent.joinpath('barcode-reader/video/camera-20261126-204150-617198.avi').as_posix())
    real = []   # (gray 프레임, ROI 상자) — 프레임 읽기는 시간 밖
    frames = {}
    for k in range(FRAMES):
        ok, f = cap.read()
        if k in want:
            frames[k] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    nd = NDPipeline
    variants = {'full': (Gallo(), None), 'cascade_tau1': (Gallo(), lambda r: bool(r['ck']) and r['gap'] >= tau1), 'central_only': (Gallo(profiles='c'), None)}
    res = {}
    for name, (g, acc) in variants.items():
        ts = []
        for im in syn:
            t = time.perf_counter()
            g.decode_crop(im, accept=acc)
            ts.append((time.perf_counter() - t) * 1000)
        tr, att = [], 0
        for k, boxes in want.items():
            gray = frames[k]
            for (x1, y1, x2, y2) in boxes:
                t = time.perf_counter()
                o = nd._orient(gray[y1:y2, x1:x2])
                r = g.decode_roi(gray, (x1, y1, x2, y2), o, accept=acc)
                tr.append((time.perf_counter() - t) * 1000)
                att += bool(r['attempted'])      # 해독 출력(text 등)은 저장하지도 보지도 않는다. 시도했는지만 센다
        res[name] = dict(syn_med=float(np.median(ts)), syn_p95=float(np.percentile(ts, 95)), real_med=float(np.median(tr)), real_p95=float(np.percentile(tr, 95)),
                         real_attempted=att, real_n=len(tr))
    L = ['# E13 13b-5 시간 관문 (한 스레드, BLAS 한 스레드)', '',
         f'- 합성: 모듈 폭 1.5~1.8 px 양성 crop 600장. 실제: B0 실패 ROI 무작위 {res["full"]["real_n"]}개(시드 20261218, 여백 확장·방향·기울기 보정 포함). 프레임 읽기는 시간 밖. 해독 출력은 저장하지도 보지도 않았다(시도했는지만 셈).',
         '- t = max(합성 중앙값, 실제 중앙값). 관문: k × t ≤ 25 ms 인 k 만 13d 로 간다.', '',
         '| 안 | 합성 중앙값 ms | 합성 P95 | 실제 실패 ROI 중앙값 ms | 실제 P95 | 시도한 ROI | t (ms) | k=1 | k=2 | k=4 |', '|---|---|---|---|---|---|---|---|---|---|']
    for name, r in res.items():
        t = max(r['syn_med'], r['real_med'])
        L.append(f'| {name} | {r["syn_med"]:.1f} | {r["syn_p95"]:.1f} | {r["real_med"]:.1f} | {r["real_p95"]:.1f} | {r["real_attempted"]}/{r["real_n"]} | {t:.1f} | '
                 + ' | '.join('통과' if k * t <= 25 else '넘음' for k in (1, 2, 4)) + ' |')
    L += ['', f'(cascade_tau1 의 받아들임 기준은 합성에서 정한 τ_1 = {tau1} 이다. central_only 는 계획 13b-5 대책이 아니라 참고다.)']
    (OUT / 'time_gate.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    (OUT / 'time_gate.json').write_text(json.dumps(res), encoding='utf-8')
    print('\n'.join(L))
