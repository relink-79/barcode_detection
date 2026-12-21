#!/usr/bin/env python3
"""E14 기법 모듈 공통 부품 (계획서 E14_technique_bench_20261217.md 1-1절 2~9). 모두 "논문 기법에서 딴 자체 구현"이다(재현 아님).

보드가 해서 넘기는 것: 입력 crop 의 여백 확장(1-1 의 1), T4 의 up4,clahe 준비. 여기서는 받은 회색조(2차원 uint8)에서 시작한다.
소각도·회전·막대 행 범위는 동결본 gallo.py(sha256 29aa380f…)의 Gallo.tilt_deg / rotate / _bar_rows / to_frame 을 그대로 쓴다(읽기만, 고치지 않음).

단계(1-1):
  2 방향      orient(g)             0 = 세로 막대, 1 = 가로 막대(90° 돌려 세운다)
  3 소각도    upright(gray)         orient → 막대 세로 → Gallo.tilt_deg(0.3° 이상이면 Gallo.rotate, |기울기| > 25° 면 시도 안 함)
  4 막대 행   Gallo._bar_rows
  5 VPP ×3    vpp3(c, rows)         막대 행 범위의 열 평균 P(x) 를 1D 3차 보간(cv2 INTER_CUBIC)으로 ×3
  6 늘리기    stretch(p3)           (P − p1)/(p99 − p1)×255 를 0~255 로 자른다. p99 − p1 < 8 이면 시도 안 함(신호 없음)
  7 모듈 폭   estimate_m(ps)        Otsu 이진화 run(막대·공백) 중 중앙값 이하의 최빈값(×3 px 정수). run < 20 이면 시도 안 함(run 부족)
  8 다시 그리기 redraw(bar, m)      높이 64 px, 양쪽 흰 여백 10m
  9 시도 안 함 사유  Reader.last_skip, SKIP_LABEL

"자체 결정" 표시가 있는 곳은 계획서에 없는 세부를 가장 단순한 쪽으로 정한 것이다(results/e14/desktop/notes.md 에도 모았다).
"""
import os
import sys
import time

import cv2
import numpy as np
import zxingcpp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gallo import Gallo  # noqa: E402  (동결본, 읽기만)

FMT = 'Code 128'
SCALE = 3                 # VPP 확대 배율(논문 확대값 3)
STRETCH_P = (1, 99)       # 밝기 늘리기 백분위
MIN_STRETCH_RANGE = 8     # p99 - p1 < 8 이면 시도 안 함(신호 없음)
MIN_RUNS = 20             # run 20 개 미만이면 시도 안 함(run 부족)
REDRAW_H = 64             # 다시 그린 이미지 높이(px)
REDRAW_PAD_M = 10         # 양쪽 흰 여백(모듈 수)
MIN_BAR_ROWS = 3          # 자체 결정: 막대 행 범위가 3행 미만이면 시도 안 함(막대 행 없음)

SKIP_LABEL = {
    'too_small': '너무 작음',
    'tilt_large': '각도 초과',
    'no_bar_rows': '막대 행 없음',
    'no_signal': '신호 없음',
    'few_runs': 'run 부족',
}

# zxing-cpp 옵션: 기준선 B0(nd9 + dsc=0) 와 같다. Code128 만, 한 번.
ZX_OPTS = dict(formats=zxingcpp.BarcodeFormat.Code128, try_rotate=True, try_downscale=False, try_invert=True,
               binarizer=zxingcpp.Binarizer.LocalAverage)


def zx_read(img):
    return zxingcpp.read_barcodes(np.ascontiguousarray(img), **ZX_OPTS)


# ----------------------------------------------------------------- 1-1 의 2: 방향
def orient(g):   # 0 = 세로 막대(가로로 읽음), 1 = 가로 막대(90° 돌려야 함)  (지시서 2절 그대로)
    s = 320 / max(g.shape[1], 1)
    small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
    gx, gy = cv2.Sobel(small, cv2.CV_16S, 1, 0), cv2.Sobel(small, cv2.CV_16S, 0, 1)
    return int(np.abs(gy).sum() > np.abs(gx).sum())


# ----------------------------------------------------------------- 1-1 의 2~3: 방향 + 소각도
def upright(gray):
    """받은 회색조 -> (c, aux, reason). c = 막대가 세로로 서고 소각도를 보정한 crop.
    aux = dict(info, M, tilt, orient): to_input() 이 c 의 좌표를 받은 gray 좌표로 되돌릴 때 쓴다. reason 이 None 이 아니면 시도 안 함."""
    g = np.ascontiguousarray(gray)
    if g.ndim != 2 or g.dtype != np.uint8:
        raise ValueError('gray 는 2차원 uint8 이어야 한다')
    o = orient(g)
    info = dict(ex1=0, ey1=0, w0=g.shape[1], orient=o)
    c = np.ascontiguousarray(np.rot90(g)) if o else g        # prep_roi 와 같은 반시계 90°
    aux = dict(info=info, M=None, tilt=0.0, orient=o)
    if c.shape[1] < 60 or c.shape[0] < 6:                      # decode_crop 과 같은 크기 문턱
        return c, aux, 'too_small'
    ang = Gallo.tilt_deg(c)
    aux['tilt'] = ang
    if abs(ang) > 25:
        return c, aux, 'tilt_large'
    if abs(ang) >= 0.3:
        c, M = Gallo.rotate(c, ang)
        aux['M'] = M
    return c, aux, None


def to_input(aux, pts):
    """upright 결과 crop 좌표 [(x, y), ...] -> 받은 gray 좌표"""
    return [Gallo.to_frame(aux['info'], aux['M'], (float(x), float(y))) for x, y in pts]


# ----------------------------------------------------------------- 1-1 의 5: VPP ×3
def upsample3(p):
    """1D 3차 보간 ×3. cv2.resize(INTER_CUBIC), 가장자리는 복제. 출력 i 는 입력 좌표 (i + 0.5)/3 - 0.5 에 놓인다."""
    a = np.ascontiguousarray(p, dtype=np.float32).reshape(1, -1)
    return cv2.resize(a, (SCALE * a.shape[1], 1), interpolation=cv2.INTER_CUBIC)[0]


def x3_to_crop(i):
    """×3 신호 위치 i -> crop 열 좌표"""
    return (i + 0.5) / SCALE - 0.5


def vpp3(c, rows):
    """막대 행 범위(y0, y1 포함)의 열 평균 P(x) 를 ×3 으로 늘린다. 자체 결정: 평균은 float32, 늘리기도 평균 뒤에 한다."""
    y0, y1 = rows
    return upsample3(c[y0:y1 + 1].astype(np.float32).mean(0))


# ----------------------------------------------------------------- 1-1 의 6: 밝기 늘리기
def stretch(p3):
    """P' = clip((P - p1)/(p99 - p1)×255, 0, 255). p99 - p1 < 8 이면 None(신호 없음).
    자체 결정: 백분위는 ×3 으로 늘린 신호에서 구한다(np.percentile 선형 보간)."""
    p1, p99 = np.percentile(p3, STRETCH_P)
    if p99 - p1 < MIN_STRETCH_RANGE:
        return None
    return np.clip((p3 - p1) / (p99 - p1) * 255.0, 0, 255).astype(np.float32)


# ----------------------------------------------------------------- Otsu, run, 모듈 폭
def otsu(v):
    """1D 값 -> 문턱 t. 어두운 쪽(막대) = v < t. 값 범위를 256 칸으로 나눠 클래스 간 분산이 최대인 칸에서 끊는다(동점은 앞쪽)."""
    v = np.asarray(v, np.float64)
    lo, hi = float(v.min()), float(v.max())
    if hi <= lo:
        return hi + 1.0                                   # 모두 한 클래스(모두 어둡다고 본다)
    hist, _ = np.histogram(v, bins=256, range=(lo, hi))
    p = hist / hist.sum()
    ctr = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(p)
    mu = np.cumsum(p * ctr)
    mt = mu[-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        sb = (mt * w0 - mu) ** 2 / (w0 * (1 - w0))
    sb[~np.isfinite(sb)] = -1.0
    k = int(np.argmax(sb))
    return lo + (k + 1) * (hi - lo) / 256.0               # 칸 k 까지 = 클래스 0(v < t)


def runs_of(b):
    """bool 1D -> (값, 시작, 길이) 배열 셋"""
    b = np.asarray(b, bool)
    idx = np.flatnonzero(np.diff(b.astype(np.int8))) + 1
    st = np.concatenate([[0], idx])
    en = np.concatenate([idx, [len(b)]])
    return b[st], st, en - st


def estimate_m(ps):
    """밝기를 늘린 ×3 신호 -> (m, reason). m = Otsu run 길이(막대·공백 모두, 가장자리 run 포함) 중 중앙값 이하인 것들의 최빈값(×3 px 정수).
    자체 결정: 가장자리 run 도 센다. 최빈값이 여럿이면 작은 값. run 이 20 개 미만이면 (None, 'few_runs')."""
    t = otsu(ps)
    _, _, ln = runs_of(ps < t)
    if len(ln) < MIN_RUNS:
        return None, 'few_runs'
    small = ln[ln <= np.median(ln)]
    vals, cnt = np.unique(small, return_counts=True)
    return int(vals[int(np.argmax(cnt))]), None


# ----------------------------------------------------------------- 앞단 전체 (T1·T3 공통)
def front_end(gray):
    """1-1 의 2~7. -> (fe, reason). fe = dict(c, aux, rows, ps(늘린 신호), m). reason 이 None 이 아니면 시도 안 함(fe 는 부분 정보)."""
    c, aux, why = upright(gray)
    fe = dict(c=c, aux=aux, rows=None, ps=None, m=None)
    if why:
        return fe, why
    y0, y1 = Gallo._bar_rows(c)
    fe['rows'] = (y0, y1)
    if y1 - y0 + 1 < MIN_BAR_ROWS:
        return fe, 'no_bar_rows'
    ps = stretch(vpp3(c, (y0, y1)))
    if ps is None:
        return fe, 'no_signal'
    fe['ps'] = ps
    m, why = estimate_m(ps)
    if why:
        return fe, why
    fe['m'] = m
    return fe, None


# ----------------------------------------------------------------- 1-1 의 8: 다시 그리기
def redraw(bar, m):
    """이진 신호(True = 막대, ×3 px) -> (uint8 이미지, 왼쪽 여백 px). 흰 바탕 검은 막대, 높이 64, 양쪽 흰 여백 10m. 더 키우지 않는다."""
    bar = np.asarray(bar, bool)
    pad = REDRAW_PAD_M * int(m)
    row = np.full(len(bar) + 2 * pad, 255, np.uint8)
    row[pad:pad + len(bar)][bar] = 0
    return np.tile(row, (REDRAW_H, 1)), pad


def _corners(b):
    p = b.position
    return [p.top_left, p.top_right, p.bottom_right, p.bottom_left]


def redraw_read(bar, m, fe, zx=None):
    """다시 그린 이미지를 zxing 으로 읽는다 -> [(FMT, text, pts)] (pts 는 받은 gray 좌표 꼭짓점 4개)"""
    img, pad = redraw(bar, m)
    out = []
    y0, y1 = fe['rows']
    for b in (zx or zx_read)(img):
        xs = [pt.x for pt in _corners(b)]
        xl, xr = x3_to_crop(min(xs) - pad), x3_to_crop(max(xs) - pad)
        out.append((FMT, b.text, to_input(fe['aux'], [(xl, y0), (xr, y0), (xr, y1), (xl, y1)])))
    return out


# ----------------------------------------------------------------- 디코더 공통 틀 (보드 dec_alt.py 와 같은 모양)
class BaseReader:
    """read(gray) -> [(fmt, text, pts), ...]. wall_s·cpu_s·calls 는 호출마다 누적, last_skip = 마지막 호출의 시도 안 함 사유(없으면 None).
    자체 결정: cpu_s 는 time.thread_time()(호출한 스레드의 CPU 시간)이다."""
    name = 'base'

    def __init__(self):
        self.wall_s = 0.0
        self.cpu_s = 0.0
        self.calls = 0
        self.last_skip = None
        self.last_info = {}

    def read(self, gray):
        self.last_skip = None
        self.last_info = {}
        t0, c0 = time.perf_counter(), time.thread_time()
        try:
            return self._read(gray)
        finally:
            self.wall_s += time.perf_counter() - t0
            self.cpu_s += time.thread_time() - c0
            self.calls += 1

    def _read(self, gray):
        raise NotImplementedError

    def close(self):
        pass
