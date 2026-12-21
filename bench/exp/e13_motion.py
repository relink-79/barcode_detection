#!/usr/bin/env python3
"""E13 13d·사후 안(S_lru) 오프라인용 화면 이동량. 영상을 다시 읽어 파이프라인(expbench.py mot_step)과 같은 정의로 프레임별 (dx, dy)를 구해 results/e13/motion_full.npz 에 둔다.
정의: 480x270 INTER_AREA 회색조 float32, Hanning 창, cv2.phaseCorrelate, 결과 x4(원본 해상도 px). 박스는 프레임 k-1 -> k 에서 (+dx_k, +dy_k) 만큼 움직인다.
오프라인 nd.py 에는 이동량 추정이 없고 해독 시간에도 넣지 않으려고 미리 계산해 두고 읽는다(13e 실시간은 파이프라인 --motion 값을 쓴다).
  compute   영상 전체 계산 + 캐시 dx·dy 와 대조(최대 차)
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import roi_sets as RS  # noqa: E402

OUT = RS.OUT
WIN = cv2.createHanningWindow((480, 270), cv2.CV_32F)


def gray480(f):
    return cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)


def load():
    """-> (PX, PY): 프레임 f 의 누적 이동량(PX[0] = 0)"""
    z = np.load(OUT / 'motion_full.npz')
    return np.cumsum(z['dx']), np.cumsum(z['dy'])


def compute():
    cap = cv2.VideoCapture(RS.VIDEO)
    prev = None
    dx, dy, rs = [], [], []
    t0 = time.time()
    k = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = gray480(f)
        if prev is None:
            dx.append(0.0); dy.append(0.0); rs.append(0.0)
        else:
            (a, b), r = cv2.phaseCorrelate(prev, g, WIN)
            dx.append(a * 4); dy.append(b * 4); rs.append(r)
        prev = g
        k += 1
        if k % 1000 == 0:
            print(f'  k={k} {time.time() - t0:.0f}s', flush=True)
    np.savez(OUT / 'motion_full.npz', dx=np.array(dx), dy=np.array(dy), resp=np.array(rs))
    fr = RS.load_cache()
    ks = sorted(fr)
    cdx = np.array([fr[i]['dx'] for i in ks])
    cdy = np.array([fr[i]['dy'] for i in ks])
    n = min(len(ks), len(dx))
    d = max(np.abs(cdx[:n] - np.array(dx)[:n]).max(), np.abs(cdy[:n] - np.array(dy)[:n]).max())
    px, py = np.cumsum(dx), np.cumsum(dy)
    cpx, cpy = np.cumsum(cdx), np.cumsum(cdy)
    print(f'프레임 {k}, 캐시와 프레임별 dx·dy 최대 차 {d:.4f} px, 누적 최대 차 {max(np.abs(px[:n] - cpx[:n]).max(), np.abs(py[:n] - cpy[:n]).max()):.4f} px ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    compute()
