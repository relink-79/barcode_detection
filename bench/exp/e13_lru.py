#!/usr/bin/env python3
"""E13 사후 안 S_lru·k 의 자리 기억(13d 오프라인 FbPipeline 이 쓴다; 13e 실시간 구현의 기준). 정의는 계획서 10-6, 10-7절.

- 후보 = 프레임 f 의 실패 ROI 중 박스(여백 확장 전)가 화면 테두리(x0<=0, y0<=0, x1>=1920, y1>=1080)에 닿지 않은 것. 테두리 ROI 도 짝짓기·자리 등록에는 들어가고 고르기에서만 빠진다(10-9절).
- 자리 = 세계 좌표 박스(박스 - 프레임 f 의 누적 이동량). 짝짓기 = IoU >= 0.3, IoU 큰 쌍부터 탐욕적 1:1(동점은 (IoU, ROI 번호, 자리 번호) 큰 쪽 먼저), 짝 없으면 새 자리, 짝지은 자리의 박스는 가장 최근 값으로 바꾼다, 300프레임 동안 짝이 없던 자리는 무시.
- 순서 = 한 번도 시도 안 한 자리 -> 마지막 시도가 오래된 자리 -> 등록 순위 점수(큰 것 먼저) -> ROI 번호. 상위 k 개를 시도하고 그 자리의 마지막 시도를 f 로 적는다(max). 대체 해독이 읽은 자리는 다시 고르지 않는다(mark_read).
- 선택 부분은 모의(exp/e13_precheck.py `_ph_sim`)와 같은 코드 경로다. `selftest` 가 모의의 책별 시도 프레임 목록과 이 클래스의 선택이 같은지 확인한다.

  selftest   nd9 ROI 기록(results/e13/nd9_rois.jsonl)으로 이 클래스의 선택을 돌려 모의와 비교(캐시 이동량), 그리고 영상에서 다시 계산한 이동량(motion_full.npz)으로도 돌려 차이를 센다
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

IOU_MIN = 0.3
DEAD = 300


def is_edge(b):
    return bool(b[0] <= 0 or b[1] <= 0 or b[2] >= 1920 or b[3] >= 1080)


def _iou_many(b, Sx):
    iw = np.minimum(b[2], Sx[:, 2]) - np.maximum(b[0], Sx[:, 0])
    ih = np.minimum(b[3], Sx[:, 3]) - np.maximum(b[1], Sx[:, 1])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (Sx[:, 2] - Sx[:, 0]) * (Sx[:, 3] - Sx[:, 1]) - inter)


class LruSites:
    def __init__(self, cap=40000):
        self.Sb = np.zeros((cap, 4))
        self.last_try = np.full(cap, -1, np.int64)
        self.last_seen = np.full(cap, -10 ** 9, np.int64)
        self.read = np.zeros(cap, bool)
        self.ns = 0
        self.new_sites = 0

    def select(self, f, boxes, score, k, px, py):
        """boxes: (n,4) 실패 ROI 박스(프레임 좌표, 여백 확장 전), score: (n,) 등록 순위 점수, k: 정수 또는 None(모두), (px, py): 프레임 f 의 누적 이동량.
        -> (고른 ROI 번호 목록(0..n-1), 그 자리 번호 목록). 자리 기억을 갱신한다(미시도·마지막 시도 포함)"""
        n = len(boxes)
        W = np.asarray(boxes, float) - np.array([px, py, px, py])
        ai = np.nonzero(f - self.last_seen[:self.ns] <= DEAD)[0]
        pairs = []
        if len(ai):
            for i in range(n):
                v = _iou_many(W[i], self.Sb[ai])
                for jj in np.nonzero(v >= IOU_MIN)[0]:
                    pairs.append((v[jj], i, int(ai[jj])))
        pairs.sort(reverse=True)
        ui, uj, m = set(), set(), {}
        for v, i, j in pairs:
            if i in ui or j in uj:
                continue
            ui.add(i); uj.add(j); m[i] = j
        for i in range(n):
            if i not in m:
                m[i] = self.ns
                self.ns += 1
                self.new_sites += 1
            self.last_seen[m[i]] = f
            self.Sb[m[i]] = W[i]
        edge = [is_edge(b) for b in boxes]
        cand = [i for i in range(n) if not edge[i] and not self.read[m[i]]]
        order = sorted(cand, key=lambda i: (self.last_try[m[i]] >= 0, max(self.last_try[m[i]], 0), -score[i], i))
        ch = order if k is None else order[:k]
        for i in ch:
            self.last_try[m[i]] = max(self.last_try[m[i]], f)
        return ch, [m[i] for i in ch]

    def mark_read(self, site):
        self.read[site] = True


def selftest():
    import json
    import e13_precheck as P
    import e13_motion as M
    li, F, good_e0, good_d2 = P._ph_load()
    recs = {}
    import roi_sets as RS
    for ln in open(RS.OUT / 'nd9_rois.jsonl', encoding='utf-8'):
        d = json.loads(ln)
        fl = [r for r in d['rois'] if not r[6]]
        if fl:
            recs[d['k']] = (np.array([r[:4] for r in fl], float), np.array([r[5] for r in fl], float))
    pxm, pym = M.load()
    for k in (1, 2, 4):
        for label, (PX, PY) in (('캐시 이동량', (li.PX, li.PY)), ('영상에서 다시 계산한 이동량', ({i: pxm[i] for i in range(len(pxm))}, {i: pym[i] for i in range(len(pym))}))):
            sites = LruSites()
            tried = {}
            chosen_all = {}
            for f in sorted(recs):
                boxes, score = recs[f]
                ch, _ = sites.select(f, boxes, score, k, PX[f], PY[f])
                chosen_all[f] = ch
                for i in ch:
                    for b in F[f]['cov'][i]:
                        if b in P.BOOKS_PH:
                            tried.setdefault(b, []).append(f)
            ref, st = P._ph_sim(F, li.PX, li.PY, 'lru', k, inner=True)
            nd = sum(1 for b in P.BOOKS_PH if sorted(tried.get(b, [])) != sorted(ref.get(b, [])))
            print(f'k={k} {label}: 모의와 책별 시도 프레임 목록이 다른 책 {nd}권, 새 자리 {sites.new_sites} (모의 {st["new_sites"]})', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
