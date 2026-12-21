#!/usr/bin/env python3
"""E14 14b 보드 쪽 공용 부품 (계획서 E14_technique_bench_20261217.md 1-2절 T0·T4·T4o, 14b-1). 모두 "논문 기법에서 딴 자체 구현"이다(재현 아님).
데스크탑 모듈(tech_common / tech_t1_signal / tech_t2_vote / tech_t3_deblur / zbar_reader, sha256 은 handoff REPORT 10절과 같음)은 고치지 않고 가져다 쓴다.

여기 있는 것(보드가 새로 만든 작은 부품):
  T0Reader   참고 행 T0 = tech_common.front_end(1-1 의 2~7, T1·T3 와 같은 앞단과 m) -> P' 를 Otsu 로 이진화 -> redraw(1-1 의 8) -> zxing-cpp(B0 옵션).  T3 에서 위너·σ 고르기만 뺀 것
  T4Reader   T4 = 같은 crop(1-1 의 1~3: tech_common.upright = 방향·소각도) -> 보드 nd.py _pre 의 up4,clahe -> ZBar(Code128 만).  prep=False 면 T4o(준비 없이 ZBar, crop 단위 참고 행)
  ext_crop   보드가 하는 입력 crop 만들기 = Gallo.prep_roi 의 여백 확장(읽는 축 12모듈)을 가져다 쓰되 방향 돌리기만 되돌린다(방향은 리더가 upright 로 정한다)
  run_real   실제 ROI 하나를 리더로 읽고 출력 중심을 프레임 좌표로 돌려준다
  ZrBoard    대조군 Zr = e13_offline.zr_crop 과 같은 처리(여백 확장 + nd9._orient + 소각도 + up4,clahe + nd9._decode_one). 시간 관문에서 같은 틀로 시간을 재는 용도
시도 안 함 사유는 리더의 last_skip 으로 남는다(너무 작음, 각도 초과, 막대 행 없음, 신호 없음, run 부족).
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tech_common as tc  # noqa: E402
from gallo import Gallo  # noqa: E402

SPEC = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;dsc=0'   # B0(E13 13d 의 SPEC 과 같다)
VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'

_ND9 = None


def sha_of(path):
    import hashlib
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def get_nd9():
    """보드 nd.py(sha256 743c767e…)의 B0 인스턴스. _orient·_pre·_decode_one·_zx 를 같은 코드로 쓰려고 만든다(영상은 처리하지 않는다)."""
    global _ND9
    if _ND9 is None:
        from nd import NDPipeline
        _ND9 = NDPipeline(SPEC, 1920, 1080)
    return _ND9


def pre_up4_clahe(g):
    """보드 nd.py _pre(g, ['up4', 'clahe']) 그대로(같은 함수를 부른다)"""
    from nd import NDPipeline
    return NDPipeline._pre(None, g, ['up4', 'clahe'])      # _pre 는 self 를 쓰지 않는다


# ----------------------------------------------------------------- T0
class T0Reader(tc.BaseReader):
    name = 'T0'

    def _read(self, gray):
        fe, why = tc.front_end(gray)
        if why:
            self.last_skip = why
            return []
        m, ps = fe['m'], fe['ps']
        self.last_info = dict(m=m, tilt=fe['aux']['tilt'])
        return tc.redraw_read(ps < tc.otsu(ps), m, fe)


# ----------------------------------------------------------------- T4 / T4o
class T4Reader(tc.BaseReader):
    """prep=True: T4(계획서 정의, 같은 crop -> up4,clahe -> ZBar). prep=False: T4o(1-1 의 1~3 만 거친 crop 을 ZBar 로)."""

    def __init__(self, prep=True):
        super().__init__()
        from zbar_reader import ZBarReader
        self.prep = prep
        self.name = 'T4' if prep else 'T4o'
        self._zb = ZBarReader()

    def _read(self, gray):
        c, aux, why = tc.upright(gray)
        if why:
            self.last_skip = why
            return []
        img, s = (pre_up4_clahe(c), 4.0) if self.prep else (c, 1.0)
        out = []
        for fmt, text, pts in self._zb.read(img):
            q = [((x + 0.5) / s - 0.5, (y + 0.5) / s - 0.5) for x, y in pts]       # cv2.resize 정렬의 역(s = 1 이면 그대로)
            out.append((fmt, text, tc.to_input(aux, q)))
        return out


# ----------------------------------------------------------------- 보드의 입력 crop
def ext_crop(gray, roi, orient):
    """ROI 상자 + 읽는 축 양 끝 12모듈 여백(Gallo.prep_roi 와 같은 계산) 을 방향을 돌리지 않은 채로 돌려준다 -> (crop, (ex1, ey1))
    prep_roi 의 반시계 90° 를 되돌린다(np.rot90 k = -1). 방향은 리더의 tech_common.upright 가 정한다(데스크탑 설계)."""
    c, info = Gallo.prep_roi(gray, roi, orient)
    if info['orient']:
        c = np.ascontiguousarray(np.rot90(c, k=-1))
    return c, (info['ex1'], info['ey1'])


def run_real(rd, gray, roi, nd9=None):
    """실제 ROI 하나 -> (출력 [(fmt, text, 프레임 좌표 중심)], nd9 방향 o, 리더 방향). 해독 시간에는 방향 비교(마지막 둘)가 들어가지 않게 맨 뒤에서 센다."""
    nd9 = nd9 or get_nd9()
    x1, y1, x2, y2 = roi
    o = nd9._orient(gray[y1:y2, x1:x2])
    ext, (ex, ey) = ext_crop(gray, roi, o)
    res = rd.read(ext)
    out = []
    for fmt, text, pts in res:
        cx = sum(p[0] for p in pts) / len(pts) + ex
        cy = sum(p[1] for p in pts) / len(pts) + ey
        out.append((fmt, text, (round(float(cx), 1), round(float(cy), 1))))
    return out, o


# ----------------------------------------------------------------- 대조군 Zr(시간 관문과 일치 점검용)
class ZrBoard:
    """e13_offline.zr_crop 과 같은 처리. read(gray, roi) -> 읽힌 문자열 목록"""
    name = 'Zr'

    def __init__(self):
        self.nd9 = get_nd9()

    def read(self, gray, roi):
        x1, y1, x2, y2 = roi
        o = self.nd9._orient(gray[y1:y2, x1:x2])
        c, info = Gallo.prep_roi(gray, roi, o)
        ang = Gallo.tilt_deg(c)
        if 0.3 <= abs(ang) <= 25:
            c, _ = Gallo.rotate(c, ang)
        res = self.nd9._decode_one(self.nd9._pre(c, ['up4', 'clahe']), None)
        return sorted({t for (_f, t) in res})
