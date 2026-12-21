#!/usr/bin/env python3
"""E14 단계별 명세 시험 (지시서 3절, 계획서 14a). 정해진 답이 있는 입력으로 단계마다 확인한다.

  [반드시] 실패 = 버그, 고친다.  [보고] 고정 규칙의 성질이라 고치지 않고 숫자만 적는다.
결과는 화면과 results/e14/desktop/step_tests.md 에 남는다. 합성 시드는 20261501 부터(SEED_BASE).
실행: python -I test_tech.py [--out 결과폴더]   (데스크탑 참고 수치. 보드에서도 다시 돌린다. 기본 결과 폴더 results/e14/desktop 을 덮어쓰지 않으려면 --out 을 준다)
"""
import itertools
import os
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import code128 as c128  # noqa: E402
import synth_gen as sg  # noqa: E402
import tech_common as tc  # noqa: E402
import tech_t1_signal as t1  # noqa: E402
import tech_t2_vote as t2  # noqa: E402
import tech_t3_deblur as t3  # noqa: E402
from gallo import Gallo  # noqa: E402
from zbar_reader import ZBarReader  # noqa: E402

SEED_BASE = 20261501          # 시험 전용 시드(보드 실험 시드와 겹치지 않게 20261501 부터)
DEFAULT_OUT = os.path.normpath(os.path.join(HERE, '..', 'results', 'e14', 'desktop'))

MUST, REPORT = [], []         # (이름, 통과 여부, 자세히) / (이름, 자세히)


def must(name, ok, detail=''):
    MUST.append((name, bool(ok), detail))
    print(('PASS ' if ok else 'FAIL ') + name + (f'  : {detail}' if detail else ''))


def report(name, detail):
    REPORT.append((name, detail))
    print('보고 ' + name + f'  : {detail}')


def rng_for(tag):
    return np.random.default_rng([SEED_BASE, tag])


def numbers(rng, n):
    return [sg.rand_number(rng) for _ in range(n)]


# ------------------------------------------------------------- 이상 신호(블러·잡음 없음, 면적 평균 렌더)
LIGHT, DARK = 200.0, 40.0


def ideal_row(num, m_px, x0=0.0):
    bits = [0] * 12 + c128.modules(c128.book7(num, 'C')) + [0] * 12
    prof = c128.render_profile(bits, m_px, quiet=0, x0=x0)
    return LIGHT - (LIGHT - DARK) * prof


def ideal_img(num, m_px, x0=0.0, h=48):
    return np.tile(np.clip(np.rint(ideal_row(num, m_px, x0)), 0, 255).astype(np.uint8), (h, 1))


# ------------------------------------------------------------- 독립 기준 구현(일부러 다른 방식으로 짠 것)
def ref_upsample3(p):
    """Keys 3차 합성곱(a = -0.75, OpenCV 와 같은 값)을 직접 푼다. 가장자리는 복제. 출력 i 는 입력 좌표 (i+0.5)/3-0.5."""
    a = -0.75

    def k(x):
        x = abs(x)
        if x <= 1:
            return ((a + 2) * x - (a + 3)) * x * x + 1
        if x < 2:
            return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a
        return 0.0
    n = len(p)
    out = []
    for i in range(3 * n):
        s = (i + 0.5) / 3 - 0.5
        i0 = int(np.floor(s))
        out.append(sum(float(p[min(max(i0 + j, 0), n - 1)]) * k(s - (i0 + j)) for j in range(-1, 3)))
    return np.array(out)


def ref_runs(b):
    return [(bool(v), len(list(g))) for v, g in itertools.groupby(list(b))]


def ref_m(bar):
    """run 목록(itertools.groupby) -> m. 중앙값 이하의 최빈값(동점은 작은 값)"""
    ln = [l for _, l in ref_runs(bar)]
    if len(ln) < 20:
        return None
    med = float(np.median(ln))
    small = sorted(l for l in ln if l <= med)
    best = max(set(small), key=lambda v: (small.count(v), -v))
    return best


def ref_binarize(p, m):
    """창 안 평균·최대·최소를 인덱스 반복문으로 직접 구한다(가장자리 복제)."""
    w = 2 * int(np.floor(50.0 * m / 7.0 / 2.0)) + 1
    w = max(3, w)
    r = w // 2
    n = len(p)
    out = []
    for i in range(n):
        win = [float(p[min(max(j, 0), n - 1)]) for j in range(i - r, i + r + 1)]
        mu, mx, mn = sum(win) / w, max(win), min(win)
        out.append(((p[i] < mu - 15 and mx - mn >= 50) or p[i] < 20))
    return np.array(out, bool)


# ============================================================= 시험
def test_otsu():
    rng = rng_for(1)
    bad = 0
    for _ in range(40):
        n = 400
        v = np.where(rng.random(n) < 0.5, rng.normal(60, 15, n), rng.normal(190, 15, n))
        v = np.clip(np.rint(v), 0, 255)
        v[0], v[1] = 0, 255                               # 범위가 0~255 가 되게
        v8 = v.astype(np.uint8)
        t_cv, _ = cv2.threshold(v8.reshape(1, -1), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        bad += not np.array_equal(v8 < tc.otsu(v8), v8 <= t_cv)
    must('Otsu: cv2 Otsu 와 같은 분할(0~255 값 40 신호)', bad == 0, f'다른 것 {bad}/40')


def test_orient():
    rng = rng_for(2)
    for m in (1.6, 2.0, 3.0):
        ok0 = ok1 = ok3 = 0
        ns = numbers(rng, 30)
        for n in ns:
            img = sg.make_positive(rng, n, m, 0.5, 2, 0)
            ok0 += tc.orient(img) == 0
            ok1 += tc.orient(np.ascontiguousarray(np.rot90(img))) == 1
            ok3 += tc.orient(np.ascontiguousarray(np.rot90(img, 3))) == 1
        must(f'방향: 모듈 폭 {m} 세로 막대 → 0, 90° 돌린 것(두 방향) → 1', ok0 == ok1 == ok3 == 30, f'{ok0}/{ok1}/{ok3} (각 30)')


def test_x3_stretch():
    rng = rng_for(3)
    p = rng.uniform(0, 255, 12).astype(np.float32)
    u = tc.upsample3(p)
    ref = ref_upsample3(p)
    must('×3: 길이 3n, 독립 3차 합성곱(a=-0.75, 복제)과 같다', len(u) == 36 and np.max(np.abs(u - ref)) < 1e-3,
         f'길이 {len(u)}, 최대 차 {np.max(np.abs(u - ref)):.2e}')
    must('×3: 원래 표본 위치(3k+1)에서 값이 그대로', np.max(np.abs(u[1::3] - p)) < 1e-4, f'최대 차 {np.max(np.abs(u[1::3] - p)):.2e}')
    must('×3: 출력 i 의 좌표 (i+0.5)/3-0.5 (x3_to_crop)', abs(tc.x3_to_crop(1) - 0.0) < 1e-12 and abs(tc.x3_to_crop(4) - 1.0) < 1e-12)
    # VPP: 막대 행 범위의 열 평균(양 끝 포함)
    c = np.arange(6 * 5, dtype=np.uint8).reshape(6, 5) * 7
    want = tc.upsample3(c[2:5].astype(np.float32).mean(0))
    must('VPP: 막대 행 범위 [y0, y1] 를 포함해 열 평균 후 ×3', np.allclose(tc.vpp3(c, (2, 4)), want, atol=1e-5))
    # 밝기 늘리기: 0..100 이면 p1 = 1, p99 = 99
    q = np.arange(101, dtype=np.float32)
    s = tc.stretch(q)
    want = np.clip((q - 1) / 98 * 255, 0, 255)
    must('밝기 늘리기: 0..100 신호에서 (P−1)/98×255, 0~255 로 자름', s is not None and np.allclose(s, want, atol=1e-3)
         and abs(float(s[50]) - 127.5) < 1e-3 and s[0] == 0 and s[100] == 255)
    r = 7.99 / 98
    must('밝기 늘리기: p99−p1 = 7.99 → 시도 안 함(None)', tc.stretch(np.arange(101, dtype=np.float32) * np.float32(r)) is None)
    r = 8.01 / 98
    must('밝기 늘리기: p99−p1 = 8.01 → 시도함', tc.stretch(np.arange(101, dtype=np.float32) * np.float32(r)) is not None)
    must('밝기 늘리기: 평평한 신호 → None', tc.stretch(np.full(50, 100.0, np.float32)) is None)


def test_m():
    rng = rng_for(4)
    # (a) run·중앙값·최빈값 논리: 독립 구현(groupby)과 같다. 이진 신호를 ×3 신호처럼 직접 만든다.
    bad = 0
    n_tot = 0
    for _ in range(60):
        n = 600
        seg = rng.integers(3, 30, 40)
        bits = np.concatenate([np.full(l, i % 2, bool) for i, l in enumerate(seg)])[:n]
        ps = np.where(bits, 20.0, 230.0).astype(np.float32)        # True = 어두움
        got, _ = tc.estimate_m(ps)
        want = ref_m(ps < tc.otsu(ps))
        n_tot += 1
        bad += (got != want)
    must('m 추정: run·중앙값 이하 최빈값 논리가 독립 구현(groupby)과 같다', bad == 0, f'다른 것 {bad}/{n_tot}')
    # (b) 구성을 아는 이상 신호: 1 모듈 막대·공백이 번갈아 나오는 신호는 m = 모듈 폭 ×3 (정수일 때 정확히)
    for m_px in (2.0, 3.0):
        mm = int(round(3 * m_px))
        ps = np.tile(np.concatenate([np.full(mm, 20.0), np.full(mm, 230.0)]), 15).astype(np.float32)
        got, why = tc.estimate_m(ps)
        must(f'm 추정: 1 모듈 막대·공백 교대 신호(모듈 {m_px} px) → 정확히 {mm}', got == mm, f'얻은 값 {got} ({why})')
    for m_px in (1.6,):
        mm = int(np.floor(3 * m_px))                          # 4.8 -> 4, 5
        ps = np.tile(np.concatenate([np.full(5, 20.0), np.full(5, 230.0)]), 15).astype(np.float32)
        got, _ = tc.estimate_m(ps)
        must(f'm 추정: 1 모듈 교대 신호(모듈 {m_px} px = ×3 단위 4.8) → 4 또는 5', got in (4, 5), f'얻은 값 {got}')
    ps = np.full(300, 120.0, np.float32)
    ps[::2] = 30.0
    got, why = tc.estimate_m(ps[:15])
    must('m 추정: run 20 개 미만 → 시도 안 함(run 부족)', got is None and why == 'few_runs')
    # (c) Code128 7자리 이상 신호(블러 없음). 규칙이 정확값을 내는 비율은 보고, 독립 구현과의 일치는 반드시.
    for m_px in (1.6, 2.0, 3.0):
        ns = numbers(rng, 200)
        hit = near = 0
        dist = {}
        bad_ref = 0
        for n in ns:
            x0 = float(rng.uniform(0, 1))
            img = ideal_img(n, m_px, x0)
            fe, why = tc.front_end(img)
            m = fe['m']
            true3 = 3 * m_px
            ok = (m == int(round(true3))) if abs(true3 - round(true3)) < 1e-9 else (m in (int(np.floor(true3)), int(np.ceil(true3))))
            hit += ok
            near += (m is not None and abs(m - true3) <= 1.0)
            if m is not None:
                dist[m] = dist.get(m, 0) + 1
            ps = fe['ps']
            bad_ref += (m != ref_m(ps < tc.otsu(ps)))
        must(f'm 추정: Code128 이상 신호(모듈 {m_px} px) 구현 = 독립 구현', bad_ref == 0, f'다른 것 {bad_ref}/200')
        report(f'm 추정 정확값 비율(규칙의 성질): Code128 7자리 이상 신호, 모듈 {m_px} px(×3 단위 {3 * m_px:g})',
               f'정확 {hit}/200, ±1 안 {near}/200, 얻은 m 분포 {dict(sorted(dist.items()))}')


def test_t1():
    # δ·세기·전역 최소를 각각(binarize_parts): m = 1 → w = 7
    m = 1
    w = t1.window_w(m)
    must('T1: m=1 → 창 폭 w = 7, m=6 → 43, m=7 → 51(50 의 가장 가까운 홀수는 두 개라 위로), m=5 → 35', (w, t1.window_w(6), t1.window_w(7), t1.window_w(5)) == (7, 43, 51, 35),
         f'{w}, {t1.window_w(6)}, {t1.window_w(7)}, {t1.window_w(5)}')
    base = np.full(31, 200.0)

    def dip(d):
        p = base.copy()
        p[15] = 200.0 - d
        return p
    # 창 안에 점 하나가 d 만큼 어두우면 μ = 200 − d/7, 막대 ⇔ d·6/7 > 15 ⇔ d > 17.5
    a17, _, _, _ = t1.binarize_parts(dip(17), m)
    a18, _, _, _ = t1.binarize_parts(dip(18), m)
    must('T1 δ=15: 7 창에서 점 하나가 17 어두우면 공백, 18 어두우면 막대(손 계산 d > 17.5)', (not a17[15]) and a18[15] and a17.sum() == 0 and a18.sum() == 1)
    _, s49, _, _ = t1.binarize_parts(dip(49), m)
    _, s50, _, _ = t1.binarize_parts(dip(50), m)
    must('T1 최소 신호 세기 50: 창 최대−최소 49 → 부족, 50 → 충분(점 주변 7 칸)', s49.sum() == 0 and s50.sum() == 7 and s50[12:19].all(), f'{int(s49.sum())}/{int(s50.sum())}')
    g = np.array([19.0, 19.99, 20.0, 20.01, 300.0])
    _, _, gg, _ = t1.binarize_parts(np.concatenate([g, np.full(9, 150.0)]), m)
    must('T1 전역 최소 20: 19, 19.99 → 막대, 20, 20.01 → 아님', list(gg[:5]) == [True, True, False, False, False])
    # 합침: (적응 ∧ 세기) ∨ 전역 최소
    b60 = t1.binarize(dip(60), m)           # 140: 적응 ✓ 세기 ✓ → 막대
    b30 = t1.binarize(dip(30), m)           # 170: 적응 ✓ 세기 ✗ → 공백
    b190 = t1.binarize(dip(190), m)         # 10: 전역 최소 → 막대
    must('T1 합침: 깊이 60 → 막대, 깊이 30 → 공백(세기 부족), 깊이 190(밝기 10) → 막대', b60[15] and b60.sum() == 1 and not b30.any() and b190[15])
    flat10 = t1.binarize(np.full(31, 10.0), m)
    must('T1 합침: 밝기 10 의 평평한 신호 → 전부 막대(전역 최소가 가장 강함)', flat10.all())
    # 독립 구현(반복문)과 무작위 신호에서 같다
    rng = rng_for(5)
    bad = 0
    for _ in range(50):
        mm = int(rng.integers(3, 12))
        p = rng.uniform(0, 255, 200)
        p[rng.integers(0, 200, 30)] = rng.uniform(0, 30, 30)
        bad += not np.array_equal(t1.binarize(p, mm), ref_binarize(p, mm))
    must('T1: 이진화가 독립 구현(반복문)과 같다(무작위 50 신호)', bad == 0, f'다른 것 {bad}/50')
    # 모폴로지 (m = 6: m/2 = 3, 메울 공백 round(18/7) = 3)
    m = 6

    def mk(n, bars):
        b = np.zeros(n, bool)
        for a, e in bars:
            b[a:e] = True
        return b
    w2 = t1.widen_narrow(mk(40, [(10, 12)]), m)
    must('T1 모폴로지: 폭 2 < m/2=3 인 막대는 가운데 기준 폭 6 으로(8~13)', np.array_equal(np.flatnonzero(w2), np.arange(8, 14)))
    w1 = t1.widen_narrow(mk(40, [(10, 11)]), m)
    must('T1 모폴로지: 폭 1 막대 → 폭 6(8~13, 홀수 차이는 오른쪽이 더)', np.array_equal(np.flatnonzero(w1), np.arange(8, 14)))
    w3 = t1.widen_narrow(mk(40, [(10, 13)]), m)
    must('T1 모폴로지: 폭 3(= m/2, 좁지 않음)은 그대로', np.array_equal(np.flatnonzero(w3), np.arange(10, 13)))
    f3 = t1.fill_gaps(mk(40, [(5, 10), (13, 18)]), m)
    must('T1 모폴로지: 공백 3(≤ round(18/7)=3)은 메워 막대를 잇는다', f3[5:18].all() and f3.sum() == 13)
    f4 = t1.fill_gaps(mk(40, [(5, 10), (14, 18)]), m)
    must('T1 모폴로지: 공백 4 는 그대로', f4.sum() == 9)
    fe_ = t1.fill_gaps(mk(40, [(3, 10), (20, 27)]), m)
    must('T1 모폴로지: 신호 양 끝의 공백(여백)은 메우지 않는다', not fe_[:3].any() and not fe_[27:].any() and not fe_[10:20].any())
    fm1 = t1.fill_gaps(mk(40, [(5, 10), (11, 16)]), 1)
    must('T1 모폴로지: round(3m/7) 최소 1 (m=1 → 공백 1 은 메움)', fm1[5:16].all())
    ordr = t1.morphology(mk(40, [(10, 12), (16, 20)]), m)
    must('T1 순서: 넓히기 → 메우기 (좁은 막대를 넓혀 공백이 4 → 2 가 된 뒤 메워 8~19 가 한 막대)', np.array_equal(np.flatnonzero(ordr), np.arange(8, 20)))


class _Pt:
    def __init__(self, x, y):
        self.x, self.y = x, y


def _fake_bc(text, x0=0.0, x1=10.0, y0=0.0, y1=4.0):
    return SimpleNamespace(text=text, position=SimpleNamespace(top_left=_Pt(x0, y0), top_right=_Pt(x1, y0), bottom_right=_Pt(x1, y1), bottom_left=_Pt(x0, y1)))


def test_t2():
    rng = rng_for(6)
    img = sg.make_positive(rng, '1234567', 2.0, 0.5, 2, 0)
    c, aux, why = tc.upright(img)
    views = t2.make_views(c)
    order = [(v['rot'], v['zoom']) for v in views]
    must('T2: 보기 6개, 순서 (−3,×2) (−3,×3) (0,×2) (0,×3) (+3,×2) (+3,×3)', order == [(-3.0, 2), (-3.0, 3), (0.0, 2), (0.0, 3), (3.0, 2), (3.0, 3)], str(order))
    must('T2: 보기 크기 = crop × 확대', all(v['img'].shape == (c.shape[0] * v['zoom'], c.shape[1] * v['zoom']) for v in views))
    must('T2: 회전 0° 보기 = 회전 없는 INTER_CUBIC 확대', all(np.array_equal(v['img'], cv2.resize(c, None, fx=v['zoom'], fy=v['zoom'], interpolation=cv2.INTER_CUBIC)) for v in views if v['rot'] == 0))
    t0 = abs(Gallo.tilt_deg(views[2]['img']))
    tp = Gallo.tilt_deg(views[4]['img'])
    tm = Gallo.tilt_deg(views[0]['img'])
    must('T2: ±3° 보기의 막대 기울기가 0° 보기보다 약 3° 크다(부호 반대)', abs(abs(tp) - t0 - 3.0) < 1.0 and abs(abs(tm) - t0 - 3.0) < 1.0 and tp * tm < 0, f'0°: {t0:.2f}, +3°: {tp:.2f}, −3°: {tm:.2f}')
    must('T2: 회전 행렬 = getRotationMatrix2D(중심((w−1)/2,(h−1)/2), ±3°, 1)', all(np.allclose(v['M'], cv2.getRotationMatrix2D(((c.shape[1] - 1) / 2.0, (c.shape[0] - 1) / 2.0), v['rot'], 1.0)) for v in views if v['rot'] != 0))
    # 투표·충돌: 가짜 zxing 출력(호출 순서 = 보기 순서)
    cases = [
        ('A 2표 → 받아들임', [['A'], ['A'], [], [], [], []], 'accept', ['A']),
        ('A 1표 → 못 받아들임', [['A'], [], [], [], [], []], 'none', []),
        ('A 3표 B 1표 → A', [['A'], ['A'], ['A'], ['B'], [], []], 'accept', ['A']),
        ('A 2표 B 2표 → 충돌, 거부', [['A'], ['A'], ['B'], ['B'], [], []], 'conflict', []),
        ('한 보기가 같은 문자열을 두 번 내도 1표', [['A', 'A'], [], [], [], [], []], 'none', []),
        ('한 보기가 A·B 를 모두 내고 두 보기가 그러면 충돌', [['A', 'B'], ['A', 'B'], [], [], [], []], 'conflict', []),
        ('아무것도 못 읽음', [[], [], [], [], [], []], 'none', []),
        ('A 6표', [['A']] * 6, 'accept', ['A']),
    ]
    for name, script, st, want in cases:
        it = iter(script)
        rd = t2.T2Reader('vote', zx=lambda im, it=it: [_fake_bc(t) for t in next(it)])
        out = rd.read(img)
        must(f'T2 투표: {name}', rd.last_info['status'] == st and [t for _, t, _ in out] == want, f"status={rd.last_info['status']} out={[t for _, t, _ in out]}")
    it = iter([['A'], [], ['B'], [], [], []])
    rd = t2.T2Reader('any', zx=lambda im, it=it: [_fake_bc(t) for t in next(it)])
    must('T2·any: 보기 하나라도 읽으면 받아들임(읽힌 문자열 모두)', [t for _, t, _ in rd.read(img)] == ['A', 'B'])
    it = iter([[]] * 6)
    rd = t2.T2Reader('any', zx=lambda im, it=it: [_fake_bc(t) for t in next(it)])
    must('T2·any: 아무것도 못 읽으면 빈 결과', rd.read(img) == [])
    # 시도 안 함
    rd = t2.T2Reader('vote', zx=lambda im: [])
    rd.read(np.full((40, 200), 128, np.uint8))
    must('T2: 막대 없는 이미지는 시도 안 함(각도 초과)', rd.last_skip == 'tilt_large', str(rd.last_skip))


def test_t3():
    rng = rng_for(7)
    # 기준식 손 계산
    v = np.array([0.0, 2.0, 8.0, 10.0])
    must('T3 기준식: [0,2,8,10] 을 5 로 나누면 (클래스 안 분산 1) ÷ (전체 분산 17) = 1/17', abs(t3.structure_ratio(v, 5.0) - 1 / 17) < 1e-12, f'{t3.structure_ratio(v, 5.0):.6f}')
    must('T3 기준식: 두 값뿐인 신호 → 0', abs(t3.structure_ratio(np.array([0, 0, 9, 9, 0, 9.0]), 5.0)) < 1e-12)
    must('T3 기준식: Otsu 가 [0,2,8,10] 을 {0,2} {8,10} 으로 나눈다', 2.0 < tc.otsu(v) <= 8.0 and abs(t3.structure_ratio(v, tc.otsu(v)) - 1 / 17) < 1e-12)
    must('T3 기준식: 한쪽 클래스가 비면 1.0', t3.structure_ratio(np.array([1.0, 2.0, 3.0]), 0.5) == 1.0)
    # 위너: 직류 보존(G(0) = 1/1.01)
    c0 = t3.wiener_1d(np.full(100, 100.0), 5.0)
    must('T3 위너: 평평한 신호는 100/1.01 로(직류 응답 1/(1+NSR))', np.allclose(c0, 100.0 / 1.01, atol=1e-3), f'{c0[50]:.4f}')
    # 격자 σ 로 흐린 신호에서 역필터가 되살린다 (잡음 없음). 신호는 ×3 격자 위 이상 신호(모듈 m 샘플)
    # (a) 연산 자체의 올바름(버그 검사): 대역이 제한된 매끈한 신호(날카로운 직사각형은 대역이 무한이라 NSR 을 줄여도 고주파가 복원되지 않는다)를
    #     σ 로 흐린 뒤 NSR 1e-9 로 되돌리면 안쪽 구간이 정확히 돌아와야 한다. 그리고 σ 눈금(표본 단위)이 맞다는 것은 참 σ 로 푼 오차가
    #     σ×0.67, σ×1.5 로 푼 오차보다 작다는 것으로 본다.
    # (b) 규칙의 NSR = 0.01 에서는 정규화 때문에 완전 복원이 안 된다(고정값의 성질). 오차가 흐린 입력보다 줄고 이진화 어긋남이 늘지 않음만 반드시로 보고, 크기는 보고한다.
    #     (처음 실행에서 '오차 절반 이하'를 반드시로 잡았다가 NSR 0.01 의 성질로 어긋났고, (a)를 직사각형 신호로 잡았다가 대역 한계로 어긋나 기준을 이렇게 바로잡았다: notes.md 3절)
    # 신호 = 양 끝이 평평한(바코드 여백처럼) 가우시안 봉우리 셋. 끝이 평평하지 않으면 복제 패딩의 꺾임이 NSR→0 의 큰 이득으로 번진다.
    n = 450
    xs_ = np.arange(n)
    smooth = 120.0 + sum(a_ * np.exp(-0.5 * ((xs_ - c_) / s_) ** 2) for a_, c_, s_ in ((80, 150, 10), (-60, 230, 12), (50, 300, 9)))
    for sig in (2.4, 4.2, 6.0, 8.4):
        r = int(np.ceil(5 * sig))
        ker = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
        ker /= ker.sum()
        bl = np.convolve(np.pad(smooth, r, mode='edge'), ker, mode='valid')
        cut = int(np.ceil(7 * sig))
        e = {s: float(np.sqrt(np.mean((t3.wiener_1d(bl, s, nsr=1e-9)[cut:-cut] - smooth[cut:-cut]) ** 2))) for s in (sig, sig * 0.67, sig * 1.5)}
        must(f'T3 위너(a): σ={sig} 표본, 매끈한 신호를 NSR→0 으로 되돌리면 안쪽이 정확히 돌아오고(RMSE ≤ 0.5) 참 σ 가 σ×0.67·σ×1.5 보다 정확하다',
             e[sig] <= 0.5 and e[sig] < e[sig * 0.67] and e[sig] < e[sig * 1.5], f'RMSE 참 σ {e[sig]:.3f}, ×0.67 {e[sig * 0.67]:.2f}, ×1.5 {e[sig * 1.5]:.2f}')
    rep = ['모듈 ×3 단위 / σ / 흐린 입력 RMSE → 위너(NSR 0.01) RMSE / 이진화 어긋남 입력 → 위너']
    for m in (6, 9):
        for a in t3.SIGMA_GRID:
            sig = a * m
            rows = []
            for num in numbers(rng, 10):
                bits = [0] * 12 + c128.modules(c128.book7(num, 'C')) + [0] * 12
                truth = np.repeat(np.array(bits, np.float32), m)                       # 1 = 막대(어두움)
                clean = LIGHT - (LIGHT - DARK) * truth
                r = int(np.ceil(4 * sig))
                ker = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
                ker /= ker.sum()
                blurred = np.convolve(np.pad(clean, r, mode='edge'), ker, mode='valid').astype(np.float32)
                sb, sc = tc.stretch(blurred), tc.stretch(clean)
                x = t3.wiener_1d(sb, sig)
                rows.append((float(np.sqrt(np.mean((sb - sc) ** 2))), float(np.sqrt(np.mean((x - sc) ** 2))),
                             float(np.mean((sb < tc.otsu(sb)) != (truth > 0))), float(np.mean((x < tc.otsu(x)) != (truth > 0)))))
            a_ = np.array(rows)
            must(f'T3 위너(b): σ={a}·m (m={m}) 규칙의 NSR 0.01 에서 오차가 흐린 입력보다 작고 이진화 어긋남은 늘지 않는다',
                 bool(np.all(a_[:, 1] < a_[:, 0]) and np.all(a_[:, 3] <= a_[:, 2] + 1e-12)),
                 f'RMSE {a_[:, 0].mean():.1f} → {a_[:, 1].mean():.1f}, 이진화 어긋남 {100 * a_[:, 2].mean():.2f}% → {100 * a_[:, 3].mean():.2f}%')
            rep.append(f'{m} / {a}·m / {a_[:, 0].mean():.1f} → {a_[:, 1].mean():.1f} ({a_[:, 1].mean() / a_[:, 0].mean():.2f}배) / {100 * a_[:, 2].mean():.2f}% → {100 * a_[:, 3].mean():.2f}%')
    report('T3 위너 복원 정도(규칙의 NSR 0.01, 잡음 없는 격자 σ 흐림, 각 10장)', '\n    ' + '\n    '.join(rep))


def test_t4():
    rng = rng_for(8)
    rd = ZBarReader()
    ok = 0
    for n in numbers(rng, 20):
        out = rd.read(sg.make_positive(rng, n, 3.0, 0.5, 2, 0))
        ok += (len(out) == 1 and out[0][1] == n and out[0][0] == 'Code 128')
    must('T4: 깨끗한 바코드(모듈 3 px)를 ZBar 로 읽는다', ok == 20, f'{ok}/20')
    ok = 0
    for n in numbers(rng, 20):
        out = rd.read(np.ascontiguousarray(np.rot90(sg.make_positive(rng, n, 3.0, 0.5, 2, 0))))
        ok += (len(out) == 1 and out[0][1] == n)
    must('T4: 90° 돌린 바코드도 읽는다(ZBar 는 가로·세로 주사)', ok == 20, f'{ok}/20')
    must('T4: 빈 이미지는 아무것도 읽지 않는다', rd.read(np.full((60, 300), 180, np.uint8)) == [])


def test_positions():
    """출력 위치: 읽는 축 좌표의 중심이 바코드 중심(합성은 앞뒤 여백이 같아 이미지 가운데 ±1 px)과 가깝다. 보드의 위치 확인이 쓴다."""
    rng = rng_for(9)
    readers = dict(T1=t1.T1Reader(), T2=t2.T2Reader(), T3=t3.T3Reader(), T4=ZBarReader())
    for name, rd in readers.items():
        errs = {False: [], True: []}
        n_read = {False: 0, True: 0}
        for flip in (False, True):
            for n in numbers(rng, 20):
                img = sg.make_positive(rng, n, 3.0, 0.5, 2, 0)
                if flip:
                    img = np.ascontiguousarray(np.rot90(img))
                out = rd.read(img)
                if out and out[0][1] == n:
                    n_read[flip] += 1
                    pts = np.array(out[0][2])            # 열 0 = x, 열 1 = y
                    axis = 1 if flip else 0              # 눕힌 것은 y 방향으로 읽는다
                    cen = (img.shape[0 if flip else 1] - 1) / 2.0   # y 의 길이는 shape[0], x 의 길이는 shape[1]
                    errs[flip].append(float(pts[:, axis].mean() - cen))   # 꼭짓점 평균(보드가 평균을 써도 맞아야 한다)
        worst = max((abs(e) for fl in errs for e in errs[fl]), default=float('nan'))
        # 읽은 장이 하나도 없으면 값이 없다 → 실패로 센다(NaN 비교는 False)
        must(f'위치: {name} 출력 꼭짓점의 읽는 축 중심이 바코드 중심에서 3 px 안', worst <= 3.0 and min(n_read.values()) >= 10,
             f'읽은 장 {n_read[False]}/{n_read[True]} (세로/눕힘, 각 20), 최대 어긋남 {worst:.2f} px')


# ------------------------------------------------------------- 보고만 할 것
def report_tilt():
    rng = rng_for(10)
    rows = []
    for m in (1.6, 2.0, 3.0):
        for rot in (4, -4):
            meas, resid = [], []
            for n in numbers(rng, 100):
                img = sg.make_positive(rng, n, m, 0.5, 2, rot)
                a = Gallo.tilt_deg(img)
                meas.append(a)
                if abs(a) >= 0.3 and abs(a) <= 25:
                    g2, _ = Gallo.rotate(img, a)
                    resid.append(Gallo.tilt_deg(g2))
            meas = np.array(meas)
            err = meas + rot        # 부호 규칙 가설: 측정각 ≈ −rot (cv2 양의 회전 = 반시계)
            rows.append((m, rot, meas.mean(), meas.std(), np.abs(err).max(), np.mean(np.abs(err) <= 0.5), np.mean(np.abs(resid)) if resid else float('nan')))
    lines = ['모듈폭 / 합성 회전 / 측정각 평균 / 표준편차 / |측정 − (−회전)| 최대 / ±0.5° 안 비율 / 보정 뒤 남은 각 평균'] + [
        f'{m} px / {r:+d}° / {a:+.2f}° / {s:.2f} / {mx:.2f}° / {100 * f:.0f}% / {rs:.2f}°' for m, r, a, s, mx, f, rs in rows]
    report('소각도 오차(동결 Gallo.tilt_deg 그대로, ±4° 합성, 각 100장)', '\n    ' + '\n    '.join(lines))


def report_m_blur():
    rng = rng_for(11)
    lines = ['모듈폭 / 블러 / 시도함 / 참 ×3 값 / m 평균 / 최빈 / ±1 안 / m 이 참의 2배 근처']
    for m_px in (1.6, 2.0, 3.0):
        for blur in (0.5, 1.0):
            ms = []
            tried = 0
            for n in numbers(rng, 100):
                img = sg.make_positive(rng, n, m_px, blur, 2, 0)
                fe, why = tc.front_end(img)
                if why is None:
                    tried += 1
                    ms.append(fe['m'])
            ms = np.array(ms)
            true3 = 3 * m_px
            vals, cnt = np.unique(ms, return_counts=True) if len(ms) else (np.array([]), np.array([]))
            lines.append(f'{m_px} px / {blur} / {tried}/100 / {true3:g} / {ms.mean() if len(ms) else float("nan"):.2f} / '
                         f'{int(vals[cnt.argmax()]) if len(ms) else "-"} / {100 * np.mean(np.abs(ms - true3) <= 1):.0f}% / {100 * np.mean(ms >= 1.7 * true3):.0f}%')
    report('흐린 신호의 m 오차(합성 블러 0.5·1.0 px, 잡음 2, 각 100장)', '\n    ' + '\n    '.join(lines))


def report_sigma_match():
    rng = rng_for(12)
    lines = ['모듈 ×3 단위 / 참 σ 격자 / 일치 / 고른 격자 분포(0.4,0.7,1.0,1.4)']
    for m in (6, 9):
        for ki, a in enumerate(t3.SIGMA_GRID):
            sig = a * m
            hit, pick = 0, [0, 0, 0, 0]
            N = 100
            for num in numbers(rng, N):
                bits = [0] * 12 + c128.modules(c128.book7(num, 'C')) + [0] * 12
                clean = LIGHT - (LIGHT - DARK) * np.repeat(np.array(bits, np.float32), m)
                r = int(np.ceil(4 * sig))
                ker = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
                ker /= ker.sum()
                blurred = np.convolve(np.pad(clean, r, mode='edge'), ker, mode='valid').astype(np.float32)
                ps = tc.stretch(blurred)
                k, _, _, _ = t3.choose_sigma(ps, m)          # 참 m 을 준다(m 추정 오차와 분리)
                hit += (k == ki)
                pick[k] += 1
            lines.append(f'{m} / {a}·m / {hit}/{N} / {pick}')
    report('T3 σ 선택 일치율(알려진 σ, 잡음 없음, 참 m 을 줌)', '\n    ' + '\n    '.join(lines))


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')          # 콘솔 코드 페이지(cp949)에 없는 문자가 있어도 멈추지 않는다
    t0 = time.time()
    print('== 반드시 지나야 할 것 ==')
    for f in (test_otsu, test_orient, test_x3_stretch, test_m, test_t1, test_t2, test_t3, test_t4, test_positions):
        f()
    print('\n== 보고만 할 것 ==')
    for f in (report_tilt, report_m_blur, report_sigma_match):
        f()
    n_fail = sum(1 for _, ok, _ in MUST if not ok)
    print(f'\n반드시 {len(MUST) - n_fail}/{len(MUST)} 통과, 실패 {n_fail}, 보고 {len(REPORT)}건, {time.time() - t0:.1f}초')
    out_dir = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else DEFAULT_OUT
    OUT_MD = os.path.join(out_dir, 'step_tests.md')
    os.makedirs(out_dir, exist_ok=True)
    with open(OUT_MD, 'w', encoding='utf-8') as fp:
        fp.write('# 단계별 명세 시험 결과 (데스크탑 참고)\n\n')
        fp.write(f'- 시험 코드 `exp/test_tech.py`, 합성 시드 {SEED_BASE}~(시험 번호별 rng_for 태그), 실행 {time.strftime("%Y-%m-%d %H:%M")}\n')
        fp.write(f'- 반드시 지나야 할 것: **{len(MUST) - n_fail}/{len(MUST)} 통과**, 실패 {n_fail}\n\n')
        fp.write('## 반드시 지나야 할 것 (실패 = 버그)\n\n| 결과 | 시험 | 자세히 |\n|---|---|---|\n')
        for name, ok, d in MUST:
            fp.write(f'| {"통과" if ok else "**실패**"} | {name} | {d.replace("|", "/")} |\n')
        fp.write('\n## 보고만 할 것 (고정 규칙의 성질, 고치지 않음)\n\n')
        for name, d in REPORT:
            fp.write(f'- **{name}**: {d}\n')
    print('쓴 파일:', OUT_MD)
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
