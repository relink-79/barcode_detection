"""가벼운 바코드 박스 추적기 (Exp 3/4): 매 프레임 Lucas-Kanade 광학 흐름의 중앙값 이동량으로 박스를 옮기고,
YOLO가 도는 프레임에서는 IoU 헝가리안 매칭으로 ID를 이어 붙인다. 외부 추적 라이브러리 없음(OpenCV에 KCF/CSRT가 없어서 직접 구현).
오매칭을 줄이려고 IoU 임계값을 높게 두고, 추적 품질은 검출 프레임에서 "이동시킨 박스 vs 검출 박스" IoU로 기록한다(quality).
"""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class Track:
    def __init__(self, tid, box, k):
        self.id, self.box, self.born, self.last_det = tid, list(box), k, k
        self.misses = 0
        self.decoded = {}      # (format, text) → 처음 읽은 프레임
        self.attempts = 0
        self.last_try = -10**9
        self.best_sharp = 0.0
        self.inflight = False  # 비동기: 해독 작업이 큐에 있거나 실행 중


class Tracker:
    def __init__(self, scale=0.5, iou_thr=0.3, max_misses=2, grid=(6, 3), W=1920, H=1080):
        self.tracks, self.nid, self.prev, self.scale, self.thr, self.maxm, self.grid, self.W, self.H = [], 1, None, scale, iou_thr, max_misses, grid, W, H
        self.quality, self.flow_fail, self.created = [], 0, 0

    def _small(self, frame):
        return cv2.cvtColor(cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    def propagate(self, frame):
        g = self._small(frame)
        if self.prev is not None and self.tracks:
            pts, owner = [], []
            for i, t in enumerate(self.tracks):
                x1, y1, x2, y2 = [v * self.scale for v in t.box]
                w, h = x2 - x1, y2 - y1
                xs, ys = np.linspace(x1 + 0.1 * w, x2 - 0.1 * w, self.grid[0]), np.linspace(y1 + 0.1 * h, y2 - 0.1 * h, self.grid[1])
                for y in ys:
                    for x in xs:
                        pts.append((x, y)); owner.append(i)
            P = np.float32(pts).reshape(-1, 1, 2)
            Q, s, e = cv2.calcOpticalFlowPyrLK(self.prev, g, P, None, winSize=(21, 21), maxLevel=3,
                                               criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
            owner = np.array(owner)
            d = (Q - P).reshape(-1, 2)
            good = (s.reshape(-1) == 1) & (e.reshape(-1) < 30)
            for i, t in enumerate(self.tracks):
                m = good & (owner == i)
                if m.sum() >= max(3, 0.4 * (owner == i).sum()):
                    dx, dy = np.median(d[m], axis=0) / self.scale
                    t.box = [t.box[0] + dx, t.box[1] + dy, t.box[2] + dx, t.box[3] + dy]
                else:
                    self.flow_fail += 1
        self.prev = g
        self.tracks = [t for t in self.tracks if 0 <= (t.box[0] + t.box[2]) / 2 <= self.W and 0 <= (t.box[1] + t.box[3]) / 2 <= self.H]

    def update(self, dets, k):
        """dets: [(x1,y1,x2,y2,conf)] 검출 프레임에서 호출."""
        matched_t, matched_d = set(), set()
        if self.tracks and dets:
            C = np.array([[1 - iou(t.box, d[:4]) for d in dets] for t in self.tracks])
            for i, j in zip(*linear_sum_assignment(C)):
                v = 1 - C[i, j]
                if v >= self.thr:
                    self.quality.append(v)
                    t = self.tracks[i]
                    t.box, t.misses, t.last_det = list(dets[j][:4]), 0, k
                    matched_t.add(i); matched_d.add(j)
        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.misses += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.maxm]
        for j, d in enumerate(dets):
            if j not in matched_d:
                self.tracks.append(Track(self.nid, d[:4], k)); self.nid += 1; self.created += 1
