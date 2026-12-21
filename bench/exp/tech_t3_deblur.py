#!/usr/bin/env python3
"""E14 T3 구조 이용 1D 디블러 (Blind Deblurring TPAMI 2021 의 바코드 구조 사전에서 딴 자체 구현, 계획서 1-2절 T3). 재현 아님.
논문의 KL 발산 복원은 구현하지 않는다. "바코드는 두 값이다"라는 사전만 딴 것이다.

흐름: 앞단(tech_common.front_end, ×3 신호 P' 와 모듈 폭 m) → σ 후보 {0.4, 0.7, 1.0, 1.4}×m(×3 px) 마다 1D 위너 역필터(주파수 영역, 잡음 대 신호 비 0.01)
      → 결과를 Otsu 로 둘로 나눴을 때 (클래스 안 분산 ÷ 전체 분산)이 가장 작은 σ 를 고른다 → 그 결과를 Otsu 로 이진화 → 다시 그리기 → zxing-cpp.
모폴로지는 쓰지 않는다. 고른 σ(격자 번호)는 last_info['sigma_k'] 에 남긴다.

자체 결정:
  - 흐림 모델은 가우시안이고 주파수 응답은 해석식 H(f) = exp(−2π²σ²f²)(f = 표본당 주기)다. 위너 G = conj(H) / (|H|² + 0.01).
  - FFT 의 원형 이어짐을 막으려고 신호 양끝을 복제로 6σ 만큼 늘려 처리하고 잘라낸다.
  - 위너 결과는 0~255 로 자르지 않는다(구조 기준이 고리 모양 잔물결을 그대로 본다).
  - 둘로 나눈 두 클래스 중 한쪽이 비면 기준값은 1.0(가장 나쁨).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tech_common import BaseReader, front_end, otsu, redraw_read  # noqa: E402

SIGMA_GRID = (0.4, 0.7, 1.0, 1.4)   # m 의 배수
NSR = 0.01


def wiener_1d(y, sigma, nsr=NSR):
    """가우시안 σ(표본 단위)로 흐려진 1D 신호의 위너 역필터"""
    y = np.asarray(y, np.float64)
    n = len(y)
    pad = int(np.ceil(6.0 * sigma)) + 1
    yp = np.pad(y, pad, mode='edge')
    f = np.fft.rfftfreq(len(yp))
    H = np.exp(-2.0 * (np.pi * sigma * f) ** 2)
    x = np.fft.irfft(np.fft.rfft(yp) * H / (H * H + nsr), n=len(yp))
    return x[pad:pad + n].astype(np.float32)


def structure_ratio(v, t):
    """구조 사전 기준: Otsu 문턱 t 로 둘로 나눈(v < t 와 v ≥ t) 클래스 안 분산 ÷ 전체 분산. 작을수록 '두 값'에 가깝다."""
    v = np.asarray(v, np.float64)
    lo, hi = v[v < t], v[v >= t]
    tot = v.var()
    if len(lo) == 0 or len(hi) == 0 or tot <= 0:
        return 1.0
    return float((len(lo) * lo.var() + len(hi) * hi.var()) / len(v) / tot)


def choose_sigma(ps, m):
    """-> (고른 격자 번호, 그 복원 신호, Otsu 문턱, 격자별 기준값 목록)"""
    best, ratios = None, []
    for k, a in enumerate(SIGMA_GRID):
        x = wiener_1d(ps, a * m)
        t = otsu(x)
        r = structure_ratio(x, t)
        ratios.append(r)
        if best is None or r < best[0]:
            best = (r, k, x, t)
    return best[1], best[2], best[3], ratios


class T3Reader(BaseReader):
    name = 'T3'

    def _read(self, gray):
        fe, why = front_end(gray)
        if why:
            self.last_skip = why
            return []
        m = fe['m']
        k, x, t, ratios = choose_sigma(fe['ps'], m)
        self.last_info = dict(m=m, sigma_k=k, sigma=SIGMA_GRID[k], ratios=ratios, tilt=fe['aux']['tilt'])
        return redraw_read(x < t, m, fe)
