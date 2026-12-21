#!/usr/bin/env python3
"""E14 T1 1D 신호 복원 (Paper A 4단계에서 딴 자체 구현, 계획서 1-2절 T1). 재현 아님.

흐름: 앞단(tech_common.front_end: 방향·소각도·막대 행·VPP ×3·밝기 늘리기·m) → 1D 적응 이진화(논문 식 2) → 1D 모폴로지 → 다시 그리기 → zxing-cpp.
이 사슬 하나만 쓰고 조합 탐색은 하지 않는다. 고정값(×3 px 단위)은 계획서 그대로다.

  적응 이진화  P'(x) < μ_w(x) − δ 이면 막대. μ_w = x 가운데 폭 w 이동 평균, w = 50·m/7 (가장 가까운 홀수), δ = 15
  최소 신호 세기 50 (정의는 자체 결정): 폭 w 창 안 P' 의 최대 − 최소가 50 미만인 위치는 공백
  전역 최소 밝기 20 (정의는 자체 결정): P' < 20 인 위치는 늘 막대
  모폴로지    폭이 m/2 보다 좁은 막대는 가운데 기준으로 m 까지 넓힌다. 폭이 round(3m/7)(최소 1) 이하인 안쪽 공백은 메워 막대를 잇는다. 이 순서.

자체 결정(계획서에 없는 세부):
  - '가장 가까운 홀수' = 2·floor(w/2) + 1 (w 가 짝수 정수면 +1, 즉 50 → 51). 최소 3.
  - 이동 평균·창 최대·최소는 가장자리를 복제로 채운다.
  - 세 규칙의 합침: 막대 = (적응 ∧ 최소 신호 세기 이상) ∨ 전역 최소 미만. 전역 최소가 가장 강하다.
  - 모폴로지는 이진화 결과의 run 목록 하나를 보고 한꺼번에 적용한다(되풀이하지 않음). 넓힌 막대끼리 겹치면 합친다.
  - 공백 메우기는 두 막대 사이의 안쪽 공백만(신호 양 끝의 공백은 메우지 않는다).
  - round 는 반올림(0.5 는 올림).
"""
import os
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tech_common import BaseReader, front_end, redraw_read, runs_of  # noqa: E402

W_PAPER = 50.0     # w = 50·m/7 의 50
M_PAPER = 7.0
DELTA = 15.0
MIN_SIGNAL = 50.0
GLOBAL_MIN = 20.0


def rnd(x):
    return int(np.floor(x + 0.5))


def nearest_odd(x):
    return max(3, 2 * int(np.floor(x / 2.0)) + 1)


def window_w(m):
    return nearest_odd(W_PAPER * m / M_PAPER)


def window_stats(p, w):
    """폭 w(홀수) 창의 (평균, 최대, 최소). 가장자리는 복제로 채운다."""
    r = w // 2
    win = sliding_window_view(np.pad(np.asarray(p, np.float64), r, mode='edge'), w)
    return win.mean(1), win.max(1), win.min(1)


def binarize_parts(p, m):
    """-> (적응, 세기 충분, 전역 최소) 세 bool 배열과 w. 세 규칙을 따로 볼 수 있게 나눠 둔다."""
    w = window_w(m)
    mu, mx, mn = window_stats(p, w)
    p = np.asarray(p, np.float64)
    return p < mu - DELTA, (mx - mn) >= MIN_SIGNAL, p < GLOBAL_MIN, w


def binarize(p, m):
    adapt, strong, glob, _ = binarize_parts(p, m)
    return (adapt & strong) | glob


def widen_narrow(bar, m):
    """폭이 m/2 보다 좁은 막대를 가운데 기준으로 폭 m 까지 넓힌다."""
    bar = np.asarray(bar, bool)
    n = len(bar)
    out = bar.copy()
    val, st, ln = runs_of(bar)
    for v, s, l in zip(val, st, ln):
        if v and l < m / 2.0:
            a = int(s) - (m - int(l)) // 2
            out[max(a, 0):min(a + m, n)] = True
    return out


def fill_gaps(bar, m):
    """폭이 round(3m/7)(최소 1) 이하인 안쪽 공백을 메운다."""
    bar = np.asarray(bar, bool)
    g = max(1, rnd(3.0 * m / 7.0))
    out = bar.copy()
    val, st, ln = runs_of(bar)
    for k in range(1, len(val) - 1):
        if (not val[k]) and ln[k] <= g:
            out[st[k]:st[k] + ln[k]] = True
    return out


def morphology(bar, m):
    return fill_gaps(widen_narrow(bar, m), m)


def restore(ps, m):
    """밝기를 늘린 ×3 신호 -> 이진 신호(True = 막대)"""
    return morphology(binarize(ps, m), m)


class T1Reader(BaseReader):
    name = 'T1'

    def _read(self, gray):
        fe, why = front_end(gray)
        if why:
            self.last_skip = why
            return []
        m = fe['m']
        self.last_info = dict(m=m, tilt=fe['aux']['tilt'])
        return redraw_read(restore(fe['ps'], m), m, fe)
