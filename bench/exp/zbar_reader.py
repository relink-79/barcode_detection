#!/usr/bin/env python3
"""E14 T4 ZBar 보조 (Paper A 3단계 '여러 라이브러리'에서 딴 자체 구현, 계획서 1-2절 T4). 재현 아님.

받은 이미지를 pyzbar(Code128 만)로 한 번 읽는다. 준비(E13 Zr 과 같은 입력 = 같은 crop 에 up4,clahe)는 보드가 해서 넘긴다. 여기서는 아무것도 가공하지 않는다.
ZBar 는 기본 설정(가로·세로 주사). pyzbar 휠에 묶인 ZBar 라 보드의 시스템 libzbar(0.23.93)와 판이 다를 수 있다: 데스크탑 수치는 동작 확인용이다.
"""
import ctypes
import importlib.metadata as _md
import os
import sys

import numpy as np
from pyzbar import pyzbar
from pyzbar.pyzbar import ZBarSymbol

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tech_common import FMT, BaseReader  # noqa: E402


class ZBarReader(BaseReader):
    name = 'T4'

    def _read(self, gray):
        g = np.ascontiguousarray(gray)
        if g.ndim != 2 or g.dtype != np.uint8:
            raise ValueError('gray 는 2차원 uint8 이어야 한다')
        out = []
        for d in pyzbar.decode(g, symbols=[ZBarSymbol.CODE128]):
            # ZBar 의 polygon 은 주사선들의 볼록 껍질이라 꼭짓점이 5~6 개이고 한쪽에 몰릴 수 있다(꼭짓점 평균이 최대 ~40 px 치우침).
            # 보드가 꼭짓점 평균을 중심으로 써도 맞도록, 바깥 사각형(bbox) 꼭짓점 4 개로 돌려준다(자체 결정, changes.md 1번).
            poly = [(float(p.x), float(p.y)) for p in d.polygon] or [(float(d.rect.left), float(d.rect.top)), (float(d.rect.left + d.rect.width), float(d.rect.top + d.rect.height))]
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            out.append((FMT, d.data.decode('utf-8', 'replace'), [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))
        return out


def zbar_version():
    from pyzbar import zbar_library
    lib = zbar_library.load()[0]
    a, b, c = ctypes.c_uint(0), ctypes.c_uint(0), ctypes.c_uint(0)
    try:
        lib.zbar_version(ctypes.byref(a), ctypes.byref(b), ctypes.byref(c))
    except Exception:
        lib.zbar_version(ctypes.byref(a), ctypes.byref(b))
    return '%d.%d' % (a.value, b.value) + ('.%d' % c.value if c.value else '')


def versions():
    return dict(zbar=zbar_version(), pyzbar=_md.version('pyzbar'))


if __name__ == '__main__':
    print(versions())
