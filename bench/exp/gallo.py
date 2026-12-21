#!/usr/bin/env python3
"""E13 Gallo식 자체 구현 (Code128 책 번호 적응): 회색조 변형 템플릿 + 기호별 최대우도 + 동적계획법 + 체크섬 확인. 계획서 plans/E13_gallo_structure_decode_20261216.md 3절.

**원문 PDF 를 받지 못해(12-16) 논문의 핵심 생각을 따른 자체 구현이다. "Gallo 재현"이 아니다.** UPC-A 를 Code128 책 번호로 바꾼 부분은 모두 적응이다.
목록 301권, 서가 정답, 약한 라벨은 이 파일에서 쓰지 않는다(쓰는 형식 지식 = "책 번호는 7자리 숫자, 구조 C 먼저").

구조(C 먼저): START C(105) + 쌍 3개(0~99) + CODE B(100) + B 숫자 1개(16~25) + 체크섬(0~102) + STOP(106) = 90모듈.
  슬롯 0..7 = START, 쌍1, 쌍2, 쌍3, CODE B, 숫자, 체크섬, STOP. 슬롯 7(STOP)만 13모듈, 나머지는 11모듈.

사용:
  g = Gallo()
  r = g.decode_crop(gray_crop)            # 막대가 세로(읽는 방향 x)인 회색조 crop. dict 를 돌려준다
  r = g.decode_roi(frame_gray, roi, orient)   # nd9 ROI 상자 -> 여백 확장 + 방향 + 소각도 보정 -> decode_crop, 중심을 프레임 좌표로
  결과: attempted(bool), reason(시도 안 한 사유), text, c1, c2, gap=(c2-c1)/c1, checksum_ok, sigma, profile, m0, center(프레임 좌표 또는 crop 좌표) 등
  받아들이는 규칙(G1)은 호출 쪽에서: r['checksum_ok'] and r['gap'] >= tau. G2 는 decode_crop(..., g2=True) 의 r['g2'] 에 같은 형식으로 나온다.

의존: numpy, OpenCV(cv2). 같은 폴더의 code128.py.
"""
import time

import cv2
import numpy as np

from code128 import PATTERNS, CODE_B, START_C, STOP

Q = 8                       # 모듈당 표본 수
PAD = 1                     # 템플릿 창 양옆 맥락(모듈)
SIGMAS = (0.4, 0.7, 1.0, 1.4)   # 템플릿 블러, 모듈 폭 m 의 배수
SCALES = (0.95, 1.00, 1.05)     # 기호 폭 배율
STEP = 0.25                 # 이동 간격(px)
SHIFT_M = 1.5               # 이동 범위 ±1.5 m
JOIN_M = 0.5                # 다음 칸 시작 - 앞 칸 끝 허용 ±0.5 m
NMOD = 90
NW11, NW13 = (11 + 2 * PAD) * Q, (13 + 2 * PAD) * Q
SLOT_W = (11, 11, 11, 11, 11, 11, 11, 13)
DATA_SLOTS = (1, 2, 3, 5, 6)    # 1등과 달라야 2등으로 세는 칸(데이터와 체크섬)
MIN_M, MIN_QUIET = 0.8, 5.0
BANDS = {'c': (0.35, 0.65), 'u': (0.10, 0.40), 'l': (0.60, 0.90)}   # 막대 높이 대비 띠(가운데 30%, 위쪽, 아래쪽)
INF = np.float32(1e30)


def _bits(sym):
    bits, dark = [], 1
    for w in PATTERNS[sym]:
        bits += [dark] * w
        dark ^= 1
    return np.array(bits, np.float32)


def _template(sym, sigma):
    """기호 하나의 이상적인 막대=1 프로필(양옆 맥락 PAD 모듈 포함)을 σ(모듈 단위)로 흐린 것. 왼쪽 맥락은 흰 공간, 오른쪽은 다음 기호의 첫 막대(STOP 뒤는 흰 여백)."""
    up = np.repeat(_bits(sym), Q)
    x = np.concatenate([np.zeros(PAD * Q, np.float32), up, np.full(PAD * Q, 0.0 if sym == STOP else 1.0, np.float32)])
    s = sigma * Q
    r = int(np.ceil(3 * s))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2).astype(np.float32)
    k /= k.sum()
    return np.convolve(np.pad(x, r, mode='edge'), k, mode='valid')


def _unit(t):
    t = t - t.mean()
    return t / (np.linalg.norm(t) + 1e-9)


# 템플릿 행렬 (σ별): T11[σ] (NW11, 106) 기호 0..105, T13[σ] (NW13,) STOP
T11 = [np.stack([_unit(_template(s, sg)) for s in range(106)], 1).astype(np.float32) for sg in SIGMAS]
T13 = [_unit(_template(STOP, sg)).astype(np.float32) for sg in SIGMAS]
# 슬롯별 후보 기호
CAND = [np.array([START_C]), np.arange(100), np.arange(100), np.arange(100), np.array([CODE_B]), np.arange(16, 26), np.arange(103), np.array([STOP])]


def book_checksum_ok(p1, p2, p3, d, chk):
    return (START_C + 1 * p1 + 2 * p2 + 3 * p3 + 4 * CODE_B + 5 * d) % 103 == chk


def _interp(p, t):
    n = len(p)
    t = np.clip(t, 0, n - 1.0001)
    i0 = t.astype(np.int64)
    f = (t - i0).astype(np.float32)
    return p[i0] * (1 - f) + p[i0 + 1] * f


class Gallo:
    def __init__(self, cascade=False, sigmas=None, profiles='cul', dir_check=True):
        """cascade: 가운데 프로필에서 못 받아들이면 위·아래를 쓰는 대책(계획 13b-5 대책 2)은 호출 쪽 accept 함수가 필요하므로 decode_crop(accept=) 로 준다.
        sigmas: None 이면 4개 모두(본안). profiles: 쓸 프로필 글자 'c','u','l'"""
        self.sig_idx = list(range(len(SIGMAS))) if sigmas is None else list(sigmas)
        self.profiles = profiles
        self.dir_check = dir_check

    # ------------------------------------------------------------- 앞단
    @staticmethod
    def tilt_deg(g):
        """막대가 세로에서 얼마나 기울었는지(도) = 기울기 방향 각도(x 축 기준)의 가중 평균. 막대가 세로면 0.
        가중치 = 기울기 크기². 기울기 방향이 x 축 ±30° 안인 화소만 쓴다(가로 경계선처럼 막대와 직각인 에지가 평균을 끌지 않게). 그다음 첫 추정 ±10° 안으로 한 번 더 좁힌다.
        (구조 텐서와 같은 양을 재지만, 막대와 무관한 강한 에지에 덜 흔들린다)"""
        gf = g.astype(np.float32)
        gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
        w = gx * gx + gy * gy
        ang = np.degrees(np.arctan2(gy, gx))
        ang = (ang + 90.0) % 180.0 - 90.0          # 축 방향(180° 주기)으로 접는다: [-90, 90)
        sel = np.abs(ang) <= 30.0
        ws = float(w[sel].sum())
        if ws <= 0 or ws < 0.1 * float(w.sum()):
            return 90.0                              # 막대 방향 에지가 거의 없다(방향이 틀렸거나 막대가 아님)
        a = float((w[sel] * ang[sel]).sum() / ws)
        sel = np.abs(ang - a) <= 10.0
        ws = float(w[sel].sum())
        return float((w[sel] * ang[sel]).sum() / ws) if ws > 0 else a

    @staticmethod
    def rotate(g, deg):
        h, w = g.shape
        M = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), float(deg), 1.0)
        return cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), M

    @staticmethod
    def _bar_rows(g):
        """막대가 있는 행 범위(y0, y1): 행별 가로 기울기 에너지가 최대의 40% 이상인 가장 큰 연속 구간"""
        gx = np.abs(cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)).sum(1)
        ok = gx >= 0.4 * gx.max()
        best, cur, st = (0, 0, 0), 0, 0
        for i, v in enumerate(ok):
            if v:
                if cur == 0:
                    st = i
                cur += 1
                if cur > best[0]:
                    best = (cur, st, i)
            else:
                cur = 0
        return best[1], best[2]

    def profiles_of(self, g):
        """회색조 crop(막대 세로) -> {띠 글자: 정규화된 1D 프로필(막대 = 양수)}, 행 범위"""
        y0, y1 = self._bar_rows(g)
        hb = y1 - y0 + 1
        out = {}
        gf = g.astype(np.float32)
        for k in self.profiles:
            a, b = BANDS[k]
            r0, r1 = y0 + int(round(a * hb)), max(y0 + int(round(b * hb)), y0 + int(round(a * hb)) + 1)
            p = gf[r0:r1].mean(0)
            med = np.median(p)
            lo, hi = np.percentile(p, [5, 95])
            out[k] = ((med - p) / max(hi - lo, 1e-3)).astype(np.float32)   # 어두운 막대 = 양수
        return out, (y0, y1)

    ENV_W = 12        # 에지 밀도(포락선) 창 길이(px)
    ENV_FRAC = 0.4    # 포락선 문턱 = 상위 포락선 수준(95 백분위)의 40%

    @staticmethod
    def _ends(p):
        """프로필에서 바코드 구간의 양 끝 에지 위치(연속 좌표, 화소 i 의 중심 = i+0.5). 못 찾으면 (None, None).
        기울기 에너지 포락선(기울기 크기를 ENV_W 화소 창으로 평균한 것)이 문턱 이상인 구간의 양 끝에서, 바깥쪽으로 가장 가까운 강한 에지(기울기 > 0.3 × 98 백분위)를 끝으로 한다.
        막대가 모인 곳이 아닌 혼자 있는 강한 에지(스티커 가장자리, 책등 경계)는 포락선이 낮아 끝으로 뽑히지 않는다."""
        n = len(p)
        if n < 40:
            return None, None
        d = np.abs(np.convolve(np.pad(p, 1, mode='edge'), [0.5, 0.0, -0.5], mode='valid'))
        d = np.convolve(d, [0.25, 0.5, 0.25], mode='same')
        w = Gallo.ENV_W
        env = np.convolve(d, np.ones(w, np.float32) / w, mode='same')
        ethr = Gallo.ENV_FRAC * np.percentile(env, 95)
        inside = np.nonzero(env >= ethr)[0]
        if len(inside) < 8:
            return None, None
        # 가장 큰 연속 구간(틈 ≤ w 는 이어 붙인다)
        gaps = np.nonzero(np.diff(inside) > w)[0]
        starts = np.concatenate([[0], gaps + 1])
        ends = np.concatenate([gaps, [len(inside) - 1]])
        k = int(np.argmax(inside[ends] - inside[starts]))
        lo, hi = int(inside[starts[k]]), int(inside[ends[k]])
        thr = 0.3 * np.percentile(d, 98)
        a0, a1 = max(lo - w // 2, 0), min(hi + w // 2 + 1, n)
        idx = np.nonzero(d[a0:a1] > thr)[0] + a0
        if len(idx) < 4:
            return None, None

        def refine(i):
            l, h = max(i - 2, 0), min(i + 3, n)
            ww = d[l:h]
            return float((np.arange(l, h) * ww).sum() / (ww.sum() + 1e-9)) + 0.5
        i0 = idx[0]
        while i0 + 1 < n and d[i0 + 1] >= d[i0]:
            i0 += 1
        i1 = idx[-1]
        while i1 - 1 >= 0 and d[i1 - 1] >= d[i1]:
            i1 -= 1
        return refine(i0), refine(i1)

    # ------------------------------------------------------------- 칸별 비용
    @staticmethod
    def _states(m):
        J = int(round(SHIFT_M * m / STEP))
        sh = np.arange(-J, J + 1) * STEP
        d = np.repeat(sh, len(SCALES)).astype(np.float32)
        s = np.tile(np.array(SCALES, np.float32), len(sh))
        # compat[a', a]: |11 m (1 - s') + δ - δ'| <= JOIN_M m
        comp = np.abs(11 * m * (1 - s[:, None]) + d[None, :] - d[:, None]) <= JOIN_M * m + 1e-6
        return d, s, comp

    def _windows(self, p, xs, m, d, s, only=None):
        """창 행렬(중심화)과 제곱노름: 창 시작 = xs + 11 i m + δ - PAD m s, 표본 간격 m s / Q. 슬롯 0..6 은 (7S, NW11) 하나로 묶고, STOP(슬롯 7)은 따로.
        only = (0, 7) 이면 START 와 STOP 창만 만든다(방향 확인용)"""
        S = len(d)
        step = (m * s / Q).astype(np.float32)
        ar11, ar13 = np.arange(NW11, dtype=np.float32) + 0.5, np.arange(NW13, dtype=np.float32) + 0.5
        if only is None:
            slots = np.arange(7, dtype=np.float32)
        else:
            slots = np.array([0], np.float32)
        start = (xs + 11 * slots[:, None] * m + d[None, :] - PAD * m * s[None, :]).astype(np.float32)          # (ns, S)
        u = start[:, :, None] + ar11[None, None, :] * step[None, :, None]
        w = _interp(p, (u - 0.5).reshape(-1, NW11))
        w -= w.mean(1, keepdims=True)
        n7 = (xs + 11 * 7 * m + d - PAD * m * s).astype(np.float32)
        u7 = n7[:, None] + ar13[None, :] * step[:, None]
        w7 = _interp(p, u7 - 0.5)
        w7 -= w7.mean(1, keepdims=True)
        return w, (w * w).sum(1), w7, (w7 * w7).sum(1)

    def _costs(self, win, sig_i):
        """슬롯별 비용 (S, 후보 수) 목록. 비용 = (||w_c||² - max(a,0)²) / nw, a = w_c · t_c (밝기 이득·오프셋은 최소제곱)"""
        Wm, Nm, W7, N7 = win
        S = W7.shape[0]
        A = Wm @ T11[sig_i]                                    # (7S, 106)
        Aa = np.maximum(A, 0) ** 2
        C = []
        for i in range(7):
            a2 = Aa[i * S:(i + 1) * S][:, CAND[i]]
            C.append((Nm[i * S:(i + 1) * S][:, None] - a2) / NW11)
        a7 = np.maximum(W7 @ T13[sig_i], 0)
        C.append(((N7 - a7 ** 2) / NW13)[:, None])
        return C

    # ------------------------------------------------------------- DP
    @staticmethod
    def _dp(C, comp):
        """상태 = (이동, 배율). 1등 경로와 '데이터·체크섬 칸 중 하나 이상 다른' 2등 비용을 정확히 구한다.
        반환: c1, c2, 1등 기호열(슬롯 0..7), 상태 열"""
        n = 8
        mnode = [c.min(1) for c in C]
        F = [mnode[0]]
        pre = [np.zeros_like(mnode[0])]
        for i in range(1, n):
            prev = np.where(comp, F[i - 1][:, None], INF).min(0)
            pre.append(prev)
            F.append(mnode[i] + prev)
        Bs = [None] * n
        Bs[n - 1] = np.zeros_like(mnode[0])
        for i in range(n - 2, -1, -1):
            nxt = mnode[i + 1] + Bs[i + 1]
            Bs[i] = np.where(comp, nxt[None, :], INF).min(1)
        a = int(np.argmin(F[n - 1]))
        c1 = float(F[n - 1][a])
        states = [0] * n
        states[n - 1] = a
        for i in range(n - 1, 0, -1):
            a = int(np.argmin(np.where(comp[:, a], F[i - 1], INF)))
            states[i - 1] = a
        t1 = [int(CAND[i][int(np.argmin(C[i][states[i]]))]) for i in range(n)]
        c2 = float('inf')
        for i in DATA_SLOTS:
            ci = C[i].copy()
            ci[:, int(np.nonzero(CAND[i] == t1[i])[0][0])] = INF
            alt = ci.min(1)
            v = float((pre[i] + alt + Bs[i]).min())
            if v < c2:
                c2 = v
        return c1, c2, t1, states

    # ------------------------------------------------------------- G2: 체크섬을 상태에 넣는다(참고안)
    def _g2(self, C, comp):
        """체크섬 나머지 r 을 상태에 넣은 DP: 슬롯 5 까지 고른 기호로 정해지는 체크섬 값이 슬롯 6 에서 읽혀야 한다. 2등 규칙은 G1 과 같다(데이터·체크섬 칸 중 하나 이상 다름)."""
        S = C[0].shape[0]
        R = 103
        wts = {1: 1, 2: 2, 3: 3, 5: 5}
        r0 = (START_C + 4 * CODE_B) % 103                    # 슬롯 0, 4 가 정하는 나머지(START C + 4*100)
        # F_i(a, r): 슬롯 i 의 상태 a 에서 끝나고 지금까지의 나머지가 r 인 최소 비용 (r 에는 슬롯 0 과 4 의 기여를 처음부터 넣어 둔다)
        F = [None] * 8
        pre = [None] * 8
        f0 = np.full((S, R), INF, np.float32)
        f0[:, r0] = C[0][:, 0]
        F[0] = f0
        for i in range(1, 8):
            prev = np.where(comp[:, :, None], F[i - 1][:, None, :], INF).min(0)   # (S, R) 앞 칸 상태에서 a 로 이어지는 최소
            pre[i] = prev
            if i in wts:
                f = np.full((S, R), INF, np.float32)
                for ci, t in enumerate(CAND[i]):
                    sh = (wts[i] * int(t)) % R
                    f = np.minimum(f, np.roll(prev, sh, axis=1) + C[i][:, ci][:, None])
                F[i] = f
            elif i == 4:
                F[i] = prev + C[4][:, 0][:, None]
            elif i == 6:   # 체크섬 칸: 읽힌 기호 t 는 지금까지의 나머지 r 와 같아야 한다
                f = np.full((S, R), INF, np.float32)
                for ci, t in enumerate(CAND[6]):
                    f[:, t] = prev[:, t] + C[6][:, ci]
                F[i] = f
            else:          # 슬롯 7 (STOP)
                F[i] = prev + C[7][:, 0][:, None]
        tot = F[7].min(0)            # 상태에 대한 최소 (R,)
        r_best = int(np.argmin(tot))
        c1 = float(tot[r_best])
        # 역추적 없이 2등만 구한다: 슬롯 i 의 기호를 1등과 다르게 강제한 최소 비용을 구하려면 뒤쪽 비용이 필요하다 → 뒤에서 앞으로 B_i(a, r)
        Bk = [None] * 8
        Bk[7] = np.zeros((S, R), np.float32)
        for i in range(6, -1, -1):
            # B_i(a, r): 슬롯 i 의 상태 a, 나머지 r 일 때 슬롯 i+1.. 의 최소 비용. 슬롯 i+1 의 기호 t 는 r 를 r + w*t 로 바꾼다
            nxt = np.full((S, R), INF, np.float32)       # (a', r') 에서 시작하는 슬롯 i+1 의 비용 + B_{i+1}
            j = i + 1
            if j in wts:
                for ci, t in enumerate(CAND[j]):
                    sh = (wts[j] * int(t)) % R
                    nxt = np.minimum(nxt, np.roll(C[j][:, ci][:, None] + Bk[j], -sh, axis=1))   # 입력 r -> r+sh 에서의 값
            elif j == 4:
                nxt = C[4][:, 0][:, None] + Bk[4]
            elif j == 6:
                for ci, t in enumerate(CAND[6]):
                    col = np.full((S, R), INF, np.float32)
                    col[:, t] = C[6][:, ci] + Bk[6][:, t]
                    nxt = np.minimum(nxt, col)
            else:
                nxt = C[7][:, 0][:, None] + Bk[7]
            # 슬롯 i 의 상태 a 에서 슬롯 j 의 상태 a2 로: compat[a, a2]
            Bk[i] = np.where(comp[:, :, None], nxt[None, :, :], INF).min(1)
        # 1등 기호열 얻기(체크섬이 맞는 경로): 슬롯별로 앞으로 가며 되짚기보다, 간단히 각 슬롯의 1등 기호를 '이 슬롯의 기호별 최소 경로 비용' 으로 구한다
        best_sym = [None] * 8
        alt_best = [float('inf')] * 8
        for i in range(8):
            Pi = pre[i] if i > 0 else None
            cost_sym = []
            for ci, t in enumerate(CAND[i]):
                if i == 0:
                    cand = C[0][:, 0][:, None] + Bk[0]
                    mask = np.zeros((S, R), bool)
                    mask[:, r0] = True
                    v = float(np.where(mask, cand, INF).min())
                else:
                    sh = (wts.get(i, 0) * int(t)) % R if i in wts else 0
                    if i in wts:
                        # 앞 나머지 rp 에서 t 를 더해 r = rp + sh 가 된다
                        v = float((np.roll(Pi, sh, axis=1) + C[i][:, ci][:, None] + Bk[i]).min())
                    elif i == 6:
                        col = np.full((S, R), INF, np.float32)
                        col[:, t] = Pi[:, t] + C[6][:, ci] + Bk[6][:, t]
                        v = float(col.min())
                    else:   # 슬롯 4, 7: 후보 하나
                        v = float((Pi + C[i][:, ci][:, None] + Bk[i]).min())
                cost_sym.append(v)
            cs = np.array(cost_sym)
            k = int(np.argmin(cs))
            best_sym[i] = int(CAND[i][k])
            cs2 = cs.copy()
            cs2[k] = np.inf
            alt_best[i] = float(cs2.min()) if len(cs2) > 1 else float('inf')
        c2 = min(alt_best[i] for i in DATA_SLOTS)
        return dict(c1=c1, c2=c2, gap=(c2 - c1) / max(c1, 1e-9), syms=best_sym)

    # ------------------------------------------------------------- 한 프로필·σ 하나
    def _run_one(self, win, sig_i, comp):
        C = self._costs(win, sig_i)
        c1, c2, t1, st = self._dp(C, comp)
        return dict(c1=c1, c2=c2, t1=t1)

    @staticmethod
    def _text_of(t1):
        p1, p2, p3, d = t1[1], t1[2], t1[3], t1[5] - 16
        return f'{p1:02d}{p2:02d}{p3:02d}{d}'

    # ------------------------------------------------------------- 바깥 인터페이스
    def decode_crop(self, g, tilt=True, accept=None, g2=False):
        """g: 막대가 세로인 회색조 crop(양옆 맥락 포함). accept(r) -> bool 이 주어지면 프로필을 가운데부터 보고, 가운데 프로필이 받아들여지면 거기서 멈춘다(아니면 위·아래 둘 다 쓴다. 계획 13b-5 대책 2).
        결과 dict: attempted, reason, text, c1, c2, gap, checksum_ok, profile, sigma, m0, xs, xe, tilt, center_crop(회전한 crop 좌표 (x, y)), ms, g2(요청 시)"""
        t0 = time.perf_counter()
        res = dict(attempted=False, reason=None, text=None, c1=None, c2=None, gap=None, checksum_ok=False, profile=None, sigma=None, m0=None, tilt=0.0, ms=0.0, pp={})
        if g.ndim != 2 or g.shape[1] < 60 or g.shape[0] < 6:
            res['reason'] = 'too_small'
            return res
        ang = 0.0
        M = None
        if tilt:
            ang = self.tilt_deg(g)
            if abs(ang) > 25:
                res['reason'] = 'tilt_large'
                res['tilt'] = ang
                return res
            if abs(ang) >= 0.3:
                g, M = self.rotate(g, ang)
        res['tilt'], res['M'] = ang, M
        profs, (y0, y1) = self.profiles_of(g)
        res['rows'] = (y0, y1)
        order = [k for k in 'cul' if k in profs]
        best = None
        pp = {}      # 프로필별 결과(그 프로필에서 비용이 가장 낮은 σ). 계획 13b-5 대책 2(가운데 먼저)를 분석에서 다시 만들 수 있게 모두 남긴다
        for pk in order:
            p = profs[pk]
            xs, xe = self._ends(p)
            if xs is None or xe <= xs:
                pp[pk] = dict(reason='no_edges')
                continue
            m0 = (xe - xs) / NMOD
            if m0 < MIN_M:
                pp[pk] = dict(reason='m_small', m0=m0)
                continue
            if xs < MIN_QUIET * m0:
                pp[pk] = dict(reason='quiet_left', m0=m0)
                continue
            if len(p) - xe < MIN_QUIET * m0:
                pp[pk] = dict(reason='quiet_right', m0=m0)
                continue
            d, s, comp = self._states(m0)
            # 방향: 시작·정지 기호 비용을 정·역방향으로 비교(σ 0.7). 역방향이면 프로필을 뒤집는다
            fwd, rv = p, False
            if self.dir_check:
                rev = p[::-1].copy()
                xs_r, xe_r = len(p) - xe, len(p) - xs
                cf = self._edge_cost(fwd, xs, m0, d, s)
                cr = self._edge_cost(rev, xs_r, m0, d, s)
                if cr < cf:
                    fwd, xs, xe, rv = rev, xs_r, xe_r, True
            win = self._windows(fwd, xs, m0, d, s)
            bp = None
            for si in self.sig_i_list():
                r = self._run_one(win, si, comp)
                if bp is None or r['c1'] < bp[0]['c1']:
                    bp = (r, pk, si, xs, xe, m0, fwd, win, comp, rv)
            r = bp[0]
            t1 = r['t1']
            pp[pk] = dict(reason=None, text=self._text_of(t1), ck=book_checksum_ok(t1[1], t1[2], t1[3], t1[5], t1[6]), gap=(r['c2'] - r['c1']) / max(r['c1'], 1e-9),
                          c1=r['c1'], sigma=SIGMAS[bp[2]], m0=m0)
            if best is None or r['c1'] < best[0]['c1']:
                best = bp
            if accept is not None and pk == 'c' and accept(dict(profile=pk, **pp[pk])):
                break      # 가운데 프로필이 받아들여질 때만 멈춘다. 아니면 위·아래 둘 다 쓴다(계획 13b-5 대책 2의 문구, 분석의 cfirst 와 같음)
        res['pp'] = pp
        res['attempted'] = best is not None
        res['reason'] = None if best is not None else (pp['c']['reason'] if 'c' in pp else 'no_profile')
        if best is not None:
            res = self._pack(res, best, ang)
            if g2:   # G2 는 G1 이 고른 (프로필, σ) 하나에만 돌린다(참고안, 시간 절약)
                r = best[0]
                r2 = self._g2(self._costs(best[7], best[2]), best[8])
                res['g2'] = dict(text=self._text_of(r2['syms']), c1=r2['c1'], c2=r2['c2'], gap=r2['gap'],
                                 checksum_ok=book_checksum_ok(r2['syms'][1], r2['syms'][2], r2['syms'][3], r2['syms'][5], r2['syms'][6]))
        res['ms'] = (time.perf_counter() - t0) * 1000
        return res

    def sig_i_list(self):
        return self.sig_idx

    def _edge_cost(self, p, xs, m, d, s):
        """START 슬롯(0)과 STOP 슬롯(7) 비용의 최소 합 (σ 0.7)"""
        W0, N0, W7, N7 = self._windows(p, xs, m, d, s, only=(0, 7))
        si = 1
        a0 = np.maximum(W0 @ T11[si][:, START_C], 0)
        c0 = ((N0 - a0 ** 2) / NW11).min()
        a7 = np.maximum(W7 @ T13[si], 0)
        c7 = ((N7 - a7 ** 2) / NW13).min()
        return float(c0 + c7)

    def _pack(self, res, best, ang):
        r, pk, si, xs, xe, m0, fwd = best[:7]
        rv = best[9]
        t1 = r['t1']
        out = dict(res)
        out.update(c1=r['c1'], c2=r['c2'], gap=(r['c2'] - r['c1']) / max(r['c1'], 1e-9), profile=pk, sigma=SIGMAS[si], m0=m0, xs=xs, xe=xe,
                   text=self._text_of(t1), checksum_ok=book_checksum_ok(t1[1], t1[2], t1[3], t1[5], t1[6]), syms=t1)
        # 회전한 crop 좌표의 바코드 중심(두 끝점의 가운데). 역방향이면 좌표를 되돌린다
        n = len(fwd)
        out['reversed'] = rv
        if rv:
            xs0, xe0 = n - xe, n - xs
        else:
            xs0, xe0 = xs, xe
        y0, y1 = out.get('rows', (0, 0))
        out['center_crop'] = ((xs0 + xe0) / 2.0 - 0.5, (y0 + y1) / 2.0)
        return out

    # ------------------------------------------------------------- ROI
    @staticmethod
    def prep_roi(gray, roi, orient, ext_mod=12):
        """nd9 ROI 상자 -> 읽는 방향 양 끝으로 12모듈(= ROI 읽는 방향 길이 / 90 × 12) 여백을 더 잘라 막대가 세로가 되게 돌린 crop.
        반환: crop, 변환 정보(프레임 좌표 복원용)"""
        H, W = gray.shape
        x1, y1, x2, y2 = roi
        L = (x2 - x1) if not orient else (y2 - y1)
        ext = int(round(ext_mod * L / NMOD))
        if not orient:
            ex1, ex2, ey1, ey2 = max(0, x1 - ext), min(W, x2 + ext), y1, y2
        else:
            ex1, ex2, ey1, ey2 = x1, x2, max(0, y1 - ext), min(H, y2 + ext)
        c = np.ascontiguousarray(gray[ey1:ey2, ex1:ex2])
        w0 = c.shape[1]
        if orient:
            c = np.ascontiguousarray(np.rot90(c))        # 반시계 90°: x' = y, y' = (w0 - 1) - x
        return c, dict(ex1=ex1, ey1=ey1, w0=w0, orient=int(orient))

    @staticmethod
    def to_frame(info, M, pt):
        """회전한 crop 좌표 pt=(x,y) -> 프레임 좌표. M = 소각도 회전 2x3 행렬(없으면 None)"""
        x, y = pt
        if M is not None:
            A = np.vstack([M, [0, 0, 1]])
            x, y = (np.linalg.inv(A) @ np.array([x, y, 1.0]))[:2]
        if info['orient']:
            x, y = (info['w0'] - 1) - y, x
        return (float(x + info['ex1']), float(y + info['ey1']))

    def decode_roi(self, gray, roi, orient, accept=None, g2=False):
        c, info = self.prep_roi(gray, roi, orient)
        r = self.decode_crop(c, accept=accept, g2=g2)
        if r.get('center_crop') is not None:
            r['center'] = self.to_frame(info, r.get('M'), r['center_crop'])
        r.pop('M', None)
        return r


if __name__ == '__main__':
    # 간단 확인: 합성 책 번호 crop 하나를 읽는다
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import synth_gen as sg
    rng = np.random.default_rng(3)
    g = Gallo()
    ok = 0
    n = 20
    t = []
    for _ in range(n):
        num = sg.rand_number(rng)
        img = sg.make_positive(rng, num, 2.0, 0.5, 2, 0)
        r = g.decode_crop(img)
        t.append(r['ms'])
        ok += bool(r['text'] == num and r['checksum_ok'])
    print(f'합성 m=2.0, 블러 0.5: {ok}/{n} 정독, 중앙값 {np.median(t):.1f} ms')
