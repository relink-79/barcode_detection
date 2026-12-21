#!/usr/bin/env python3
"""E14 T2 변형 투표 (Smart Inference ICPR 2020 의 test-time augmentation 에서 딴 자체 구현, 계획서 1-2절 T2). 재현 아님.

입력은 1-1 의 1~3(여백 확장은 보드가, 방향·소각도는 tech_common.upright)을 거친 crop 이다.
보기 6개 = 회전 {−3°, 0°, +3°}(warpAffine, INTER_CUBIC, BORDER_REPLICATE) × 확대 {×2, ×3}(INTER_CUBIC).
각 보기를 zxing-cpp(Code128 만, B0 와 같은 옵션)로 읽는다. 순서는 회전 먼저, 확대 나중: (−3,×2) (−3,×3) (0,×2) (0,×3) (+3,×2) (+3,×3).
  받아들임: 같은 문자열이 2 개 이상의 보기에서 나와야 한다(한 보기가 같은 문자열을 여러 번 내도 1 표).
            둘 이상의 문자열이 각각 2 표 이상이면 받아들이지 않고 '충돌'로 센다.
  참고 모드 any: 보기 하나라도 읽으면 받아들인다. 읽힌 문자열마다 한 항목(표가 많은 것 먼저, 같으면 먼저 읽은 것).

자체 결정:
  - 회전은 먼저 원래 해상도에서 하고(보기마다 같은 crop 을 돌린다) 그다음 확대한다. 0° 는 회전 없이 확대만 한다(0° 회전과 같다).
  - 보기 6개를 항상 모두 읽는다(충돌을 알려면 모두 필요하므로 일찍 멈추지 않는다).
  - 받아들인 문자열의 위치(pts)는 그 문자열을 처음 읽은 보기에서 구해 받은 gray 좌표로 되돌린다.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tech_common import FMT, BaseReader, _corners, to_input, upright, zx_read  # noqa: E402

VIEW_ROTS = (-3.0, 0.0, 3.0)
VIEW_ZOOMS = (2, 3)


def rotate_cubic(g, deg):
    h, w = g.shape
    M = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), float(deg), 1.0)
    return cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), M


def make_views(c):
    """crop -> 보기 6개 [dict(rot, zoom, img, M)]. M 은 그 보기의 회전 행렬(0° 는 None)."""
    views = []
    for r in VIEW_ROTS:
        rc, M = (c, None) if r == 0 else rotate_cubic(c, r)
        for s in VIEW_ZOOMS:
            views.append(dict(rot=r, zoom=s, img=cv2.resize(rc, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), M=M))
    return views


def vote(texts_per_view):
    """보기마다 읽힌 문자열 목록 -> dict(status = 'accept' | 'conflict' | 'none', text, votes). 한 보기는 문자열마다 1 표."""
    votes = {}
    for ts in texts_per_view:
        for t in set(ts):
            votes[t] = votes.get(t, 0) + 1
    win = [t for t, n in votes.items() if n >= 2]
    if len(win) == 1:
        return dict(status='accept', text=win[0], votes=votes)
    if len(win) >= 2:
        return dict(status='conflict', text=None, votes=votes)
    return dict(status='none', text=None, votes=votes)


def vote_any(texts_per_view):
    """참고 모드: 읽힌 문자열을 모두(표 많은 것 먼저, 같으면 먼저 읽은 것) 돌려준다."""
    votes, first = {}, {}
    for i, ts in enumerate(texts_per_view):
        for t in dict.fromkeys(ts):
            votes[t] = votes.get(t, 0) + 1
            first.setdefault(t, i)
    return sorted(votes, key=lambda t: (-votes[t], first[t])), votes


class T2Reader(BaseReader):
    """mode = 'vote'(본안) | 'any'(참고, T2·any)"""

    def __init__(self, mode='vote', zx=None):
        super().__init__()
        assert mode in ('vote', 'any')
        self.mode = mode
        self.name = 'T2' if mode == 'vote' else 'T2any'
        self._zx = zx or zx_read           # 시험에서 가짜 출력을 넣을 수 있게 바꿔 끼울 수 있다

    def _view_pts(self, b, v, aux):
        s = v['zoom']
        pts = []
        for p in _corners(b):
            x, y = (p.x + 0.5) / s - 0.5, (p.y + 0.5) / s - 0.5          # cv2.resize 정렬의 역
            if v['M'] is not None:
                x, y = (cv2.invertAffineTransform(v['M']) @ np.array([x, y, 1.0]))[:2]
            pts.append((x, y))
        return to_input(aux, pts)

    def _read(self, gray):
        c, aux, why = upright(gray)
        if why:
            self.last_skip = why
            return []
        views = make_views(c)
        found = [list(self._zx(v['img'])) for v in views]
        texts = [[b.text for b in bs] for bs in found]
        if self.mode == 'vote':
            res = vote(texts)
            self.last_info = dict(votes=res['votes'], status=res['status'], n_read=sum(1 for t in texts if t))
            if res['status'] != 'accept':
                return []
            order = [res['text']]
        else:
            order, votes = vote_any(texts)
            self.last_info = dict(votes=votes, status='any' if order else 'none', n_read=sum(1 for t in texts if t))
        out = []
        for t in order:
            for v, bs in zip(views, found):
                hit = next((b for b in bs if b.text == t), None)
                if hit is not None:
                    out.append((FMT, t, self._view_pts(hit, v, aux)))
                    break
        return out
