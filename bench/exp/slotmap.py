"""Spatial SlotMap (실시간용): replay_policies.py 의 SlotPolicy 규칙(v3)을 캐시 없이 쓸 수 있게 옮긴 것 + 위치 정보가 있는 해독 함수.
replay_policies.py 는 수정하지 않았고, check_slotmap.py 가 같은 캐시에서 두 구현의 결정이 같은지 확인한다.

규칙 요약
- world-x = 박스 중심 x - 누적 화면 이동량. 같은 슬롯 = 허용 범위 안에서 가장 가까운 슬롯(전역 0.35*159px, 국소는 min(G, max(25, 0.4*가장 가까운 이웃 슬롯 간격))).
- 슬롯 수명 ttl 프레임(카메라가 다른 서가에서 같은 world-x 를 다시 지나갈 때의 충돌 방지). 프레임 가장자리(10px) 박스는 슬롯을 쓰지 않고 1단계 변형으로만 해독.
- 슬롯은 own 코드(zxing 폴리곤 중심이 박스 안)가 정확히 1개인 해독마다 1표. 표 >= need 이고 2위의 2배 이상이며 서가 라벨이 아니면 confirmed → 이후 그 슬롯의 박스는 해독 생략.
- 미확정 슬롯은 1단계 변형(tier1)으로 해독하고, own 코드를 못 얻은 시도가 escalate 번 쌓이면 7변형 전부로 해독.
"""
import re

import cv2
import numpy as np
import zxingcpp

from decoders import ALL, GH, LA

SHELF = re.compile(r'[0-9]+F(?:-[A-Z0-9]+){2,}', re.I)
SUB3 = ('color', 'gray_4x', 'clahe_4x')
PITCH, OWN_TOL, EDGE = 159.0, 5, 10
FMT = zxingcpp.BarcodeFormat.LinearCodes
ZKW = dict(try_rotate=True, try_downscale=True, try_invert=True, return_errors=False)  # decoders.Decoder 기본값과 같음
SCALE = {'color': 1, 'gray': 1, 'gray_4x': 4, 'gray_4x_global': 4, 'clahe_4x': 4, 'otsu_4x': 4, 'unsharp_4x': 4}
ROT = 'x4_rot-8'  # E5/E6: 4배 확대 후 -8도 회전(기울어진 바코드용). 기존 7변형(ALL)에는 포함하지 않는 추가 변형
ROT_ANGLE = -8.0
SCALE[ROT] = 4
CLAHE = cv2.createCLAHE(2.0, (8, 8))


def decode(crop, ox, oy, variants):
    """크롭 하나를 주어진 변형들로 해독 → [(text, 폴리곤 중심 x, y)] (원본 프레임 좌표, 변형 중복 포함). 필요한 이미지만 만든다."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if any(v != 'color' for v in variants) else None
    target = cv2.resize(gray, (crop.shape[1] * 4, crop.shape[0] * 4), interpolation=cv2.INTER_CUBIC) if any(SCALE[v] == 4 for v in variants) else None
    build = dict(color=lambda: (crop, LA), gray=lambda: (gray, LA), gray_4x=lambda: (target, LA), gray_4x_global=lambda: (target, GH),
                 clahe_4x=lambda: (CLAHE.apply(target), LA),
                 otsu_4x=lambda: (cv2.threshold(target, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1], LA),
                 unsharp_4x=lambda: (cv2.addWeighted(target, 1.6, cv2.GaussianBlur(target, (0, 0), 1), -0.6, 0), LA))
    out = []
    for name in variants:
        inv = None
        if name == ROT:  # 회전한 이미지에서 읽으므로 폴리곤 중심을 역변환해 회전 전(4배 확대) 좌표로 되돌린다
            h, w = target.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ROT_ANGLE, 1.0)
            img, binarizer = cv2.warpAffine(target, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), LA
            inv = cv2.invertAffineTransform(M)
        else:
            img, binarizer = build[name]()
        s = SCALE[name]
        for c in zxingcpp.read_barcodes(np.ascontiguousarray(img), formats=FMT, binarizer=binarizer, **ZKW):
            if c.valid and c.text:
                q = c.position
                pts = (q.top_left, q.top_right, q.bottom_right, q.bottom_left)
                cx, cy = sum(p.x for p in pts) / 4, sum(p.y for p in pts) / 4
                if inv is not None:
                    cx, cy = inv[0, 0] * cx + inv[0, 1] * cy + inv[0, 2], inv[1, 0] * cx + inv[1, 1] * cy + inv[1, 2]
                out.append((c.text, cx / s + ox, cy / s + oy))
    return out


def own_codes(res, box):
    """box=[x1,y1,x2,y2] 안(±OWN_TOL)에 폴리곤 중심이 있는 코드들."""
    x1, y1, x2, y2 = box
    return {t for t, cx, cy in res if x1 - OWN_TOL <= cx <= x2 + OWN_TOL and y1 - OWN_TOL <= cy <= y2 + OWN_TOL}


class Slot:
    __slots__ = ('obs', 'votes', 'attempts', 'conf', 'state')

    def __init__(self):
        self.obs, self.votes, self.attempts, self.conf, self.state = [], {}, 0, None, 'unknown'


class SlotMap:
    def __init__(self, tier1=SUB3, need=2, escalate=3, ttl=150, local_gate=True, label_skip=False, width=1920):
        self.tier1, self.need, self.escalate, self.ttl, self.local, self.label_skip, self.width = tuple(tier1), need, escalate, ttl, local_gate, label_skip, width
        self.slots, self.n = [], 0
        self.P, self.L = np.zeros(4096), np.full(4096, -10**9)
        self.stats = dict(skipped=0, escalated=0, edge=0)

    def _gate(self, s_idx, elig):
        G = 0.35 * PITCH
        if not self.local or self.n < 2:
            return G
        d = np.abs(self.P[:self.n] - self.P[s_idx]); d[s_idx] = np.inf; d[~elig] = np.inf
        return min(G, max(25.0, 0.4 * float(d.min())))

    def _match(self, w, used, k):
        if self.n:
            elig = (k - self.L[:self.n]) <= self.ttl if self.ttl else np.ones(self.n, bool)
            d = np.abs(self.P[:self.n] - w); d[~elig] = np.inf
            for s_idx in np.argsort(d)[:3]:
                if int(s_idx) not in used and d[s_idx] < self._gate(int(s_idx), elig):
                    return int(s_idx)
        return None

    def _new(self, w, k):
        if self.n == len(self.P):
            self.P, self.L = np.concatenate([self.P, np.zeros(len(self.P))]), np.concatenate([self.L, np.full(len(self.L), -10**9)])
        s = Slot(); self.slots.append(s); self.P[self.n] = w; self.L[self.n] = k; self.n += 1
        return self.n - 1

    def plan(self, k, boxes, cumk):
        """boxes: [[x1,y1,x2,y2]] (해독 가능한 것만). → 박스마다 (변형 튜플 | None=생략, 슬롯 번호 | None, world-x). 생략이면 슬롯의 확정 코드가 s.conf."""
        acts, used = [], set()
        for x1, y1, x2, y2 in boxes:
            if x1 < EDGE or x2 > self.width - EDGE:
                acts.append((self.tier1, None, 0.0)); self.stats['edge'] += 1
                continue
            w = (x1 + x2) / 2 - cumk
            s_idx = self._match(w, used, k)
            if s_idx is None:
                s_idx = self._new(w, k)
            used.add(s_idx)
            s = self.slots[s_idx]
            if s.state == 'confirmed':
                s.obs.append(w); self.P[s_idx] = float(np.median(s.obs[-15:])); self.L[s_idx] = k
                self.stats['skipped'] += 1
                acts.append((None, s_idx, w))
                continue
            esc = self.escalate is not None and s.attempts >= self.escalate
            self.stats['escalated'] += esc
            acts.append((ALL if esc else self.tier1, s_idx, w))
        return acts

    def observe(self, k, slot, w, own):
        """해독한 박스의 결과 반영. own = 이 박스의 own 코드 집합."""
        s = self.slots[slot]
        s.obs.append(w); self.P[slot] = float(np.median(s.obs[-15:])); self.L[slot] = k
        if len(own) == 1:
            c = next(iter(own)); s.votes[c] = s.votes.get(c, 0) + 1
        else:
            s.attempts += 1
        top = sorted(s.votes.items(), key=lambda x: -x[1])
        if top and top[0][1] >= self.need and (len(top) == 1 or top[0][1] >= 2 * top[1][1]) and (self.label_skip or not SHELF.fullmatch(top[0][0])):
            s.state, s.conf = 'confirmed', top[0][0]
        elif len(top) > 1:
            s.state, s.conf = 'conflict', None
        else:
            s.state, s.conf = ('candidate' if top else 'unknown'), None

    def summary(self):
        st = [s.state for s in self.slots]
        return dict(slots=len(st), slots_confirmed=st.count('confirmed'), slots_conflict=st.count('conflict'), **self.stats)
