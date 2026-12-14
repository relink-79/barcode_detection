"""non-DNN 바코드 해독 파이프라인 (추가 실험 nd1~nd5): YOLO/RT-DETR 없이 프레임에서 Code128 을 읽는다.

사용: expbench.py --name X --mode direct --nd "grid=2x2;ov=15;pre=clahe" [--workers W]
설정 문자열 = 세미콜론으로 구분한 key=value (모두 선택):
 [nd1 타일링]   grid=<행>x<열> (기본 1x1)  ov=<겹침%> (15)
                adapt=1  skip=<k>  split=<k>   타일별 기울기 에너지(1/4 스케일 Sobel)가 중앙값의 k배 미만이면 건너뜀(skip),
                                              k배 초과면 2x2 로 더 쪼갬(split). 0 이면 해당 동작 없음
 [nd2 전처리]   pre=쉼표 목록(앞에서부터 적용): up2|up3|up4|up1.5 (바이큐빅 확대), aniso2|aniso3 (가로로만 확대),
                clahe, otsu, unsharp.  '|' 로 사슬을 여러 개 주면 각각 해독해 합침(raw = 전처리 없음): pre=raw|up2|clahe,up2
 [nd3 ROI]      roi=sobel|scharr|orient  rs=<분석 폭 px> (960)  ck=<가로>x<세로> (25x5, 닫힘 커널)
                thr=otsu|ms<k> (otsu 또는 평균+k·σ)  rm=<여백 px> (20)  rmin=<박스 짧은 변 최소 px> (12)  asp=<긴변/짧은변 최소 비> (1.2)
                ROI 가 있으면 타일링 대신 원본 해상도 gray 에서 ROI 만 잘라 해독한다.
 [nd4 디코더]   fmt=code128|linear (linear)  bin=la|adapt (la; adapt 는 LocalAverage 실패 시 GlobalHistogram)
                rot=try|est|estfb (try; est 는 방향을 추정해 한 방향만 해독, estfb 는 실패 시 try_rotate 재시도)
                cascade=0|1 (빠른 옵션 1차 → 실패 시 정밀 옵션)  scan=full|strip (ROI 중앙 띠 먼저)  par=<스레드 수>
 [nd5 하드웨어] hw=cpu|cuda  ROI 분석(gray/축소/기울기/임계/닫힘)을 CPU 또는 CUDA(torch)로
 [혼합 nd8]    hybrid=1  타일(grid, pre)을 먼저 읽고 ROI(roi=..., rpre=<ROI 용 사슬, 기본 pre>)를 추가로 읽어 합침
                skipcov=1  타일이 이미 읽은 바코드의 중심이 들어 있는 ROI 는 해독 생략(같은 프레임 안의 공간 중복 제거)
"""
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import zxingcpp

LA, GH = zxingcpp.Binarizer.LocalAverage, zxingcpp.Binarizer.GlobalHistogram
SOBEL_X = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
MAX_ROIS = 40  # 병리적으로 많은 후보가 나와도 해독 시간이 폭주하지 않게


def parse_spec(s):
    return dict(kv.split('=', 1) for kv in s.split(';') if kv.strip())


def odd(n):
    return n if n % 2 else n + 1


class NDPipeline:
    def __init__(self, spec, W, H):
        c = parse_spec(spec)
        self.spec, self.W, self.H = spec, W, H
        self.rows, self.cols = map(int, c.get('grid', '1x1').split('x'))
        self.ov = int(c.get('ov', 15)) / 100
        self.adapt, self.skip, self.split = c.get('adapt', '0') == '1', float(c.get('skip', 0)), float(c.get('split', 0))
        # pre 는 '|' 로 여러 사슬을 줄 수 있다(각 사슬을 따로 적용해 해독한 뒤 결과를 합침). raw = 전처리 없음. 예: pre=raw|up2|clahe,up2
        parse_chains = lambda s: [[p for p in ch.split(',') if p and p != 'raw'] for ch in s.split('|')]
        self.chains = parse_chains(c.get('pre', ''))
        # 혼합(hybrid=1): 타일(pre 사슬)을 먼저 읽고, ROI(rpre 사슬, 기본 = pre)를 추가로 읽어 합침.
        #   skipcov=1 이면 타일이 이미 읽은 바코드의 중심이 들어 있는 ROI 는 건너뜀(같은 프레임 안의 공간 중복 제거; 추적 ID 와 무관)
        self.hybrid, self.skipcov = c.get('hybrid') == '1', c.get('skipcov') == '1'
        self.rchains = parse_chains(c['rpre']) if 'rpre' in c else self.chains
        self.roi = c.get('roi', '')
        self.rs = int(c.get('rs', 960))
        self.ckw, self.ckh = map(int, c.get('ck', '25x5').split('x'))
        self.thr = c.get('thr', 'otsu')
        self.rm, self.rmin, self.asp = int(c.get('rm', 20)), int(c.get('rmin', 12)), float(c.get('asp', 1.2))
        self.fmt = zxingcpp.BarcodeFormat.Code128 if c.get('fmt') == 'code128' else zxingcpp.BarcodeFormat.LinearCodes
        self.bins = [LA, GH] if c.get('bin') == 'adapt' else [LA]
        self.rotmode = c.get('rot', 'try')
        self.cascade, self.strip = c.get('cascade') == '1', c.get('scan') == 'strip'
        self.par = int(c.get('par', 0))
        self.pool = ThreadPoolExecutor(self.par) if self.par > 1 else None
        self.hw = c.get('hw', 'cpu')
        self.stats = dict(frames=0, regions=0)  # 프레임당 평균 영역(타일/ROI) 수 확인용
        self._lock = threading.Lock()
        if self.hw == 'cuda':
            import torch
            import torch.nn.functional as F
            self.torch, self.F = torch, F
            k = torch.tensor(SOBEL_X, dtype=torch.float32, device='cuda')
            self.kx, self.ky = k[None, None], k.t()[None, None]

    # ---------------- 영역 만들기 ----------------
    def _grid(self, y0, y1, x0, x1, rows, cols):
        th, tw = (y1 - y0) / rows, (x1 - x0) / cols
        ov = self.ov
        return [(int(max(y0, y0 + i * th - ov * th)), int(min(y1, y0 + (i + 1) * th + ov * th)),
                 int(max(x0, x0 + j * tw - ov * tw)), int(min(x1, x0 + (j + 1) * tw + ov * tw)))
                for i in range(rows) for j in range(cols)]

    def _tiles(self, gray):
        H, W = gray.shape
        tiles = self._grid(0, H, 0, W, self.rows, self.cols)
        if self.adapt:
            small = cv2.resize(gray, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            g = cv2.convertScaleAbs(cv2.Sobel(small, cv2.CV_16S, 1, 0)) // 2 + cv2.convertScaleAbs(cv2.Sobel(small, cv2.CV_16S, 0, 1)) // 2
            e = [float(g[y0 // 4:y1 // 4, x0 // 4:x1 // 4].mean()) for y0, y1, x0, x1 in tiles]
            med = float(np.median(e)) or 1.0
            out = []
            for t, v in zip(tiles, e):
                if self.skip and v < self.skip * med:
                    continue
                if self.split and v > self.split * med:
                    out += self._grid(t[0], t[1], t[2], t[3], 2, 2)
                else:
                    out.append(t)
            tiles = out
        return [(gray[y0:y1, x0:x1], None, self.chains, x0, y0) for y0, y1, x0, x1 in tiles]

    # ---------------- ROI 추출 (CPU) ----------------
    def _boxes_from_masks(self, masks, close=True):
        """방향별(0: 세로 막대=가로로 긴 바코드, 1: 가로 막대) 이진 마스크 → (닫힘) → 연결요소 → 원본 좌표 박스."""
        s = self.W / masks[0].shape[1]
        out = []
        for o, bw in enumerate(masks):
            kw, kh = (self.ckw, self.ckh) if o == 0 else (self.ckh, self.ckw)
            if close:  # CUDA 경로는 닫힘을 GPU 에서 이미 했다
                bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
            n, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
            for i in range(1, n):
                x, y, w, h, a = st[i]
                if min(w, h) >= self.rmin and max(w, h) >= self.asp * min(w, h) and a >= 0.3 * w * h:
                    out.append((int(a), o, x, y, w, h))
        out.sort(reverse=True)
        m = self.rm
        return [(max(0, int(x * s) - m), max(0, int(y * s) - m), min(self.W, int((x + w) * s) + m), min(self.H, int((y + h) * s) + m), o)
                for _, o, x, y, w, h in out[:MAX_ROIS]]

    def _thresh(self, m):
        """m: float 또는 uint8 후보 맵 → 이진."""
        if self.thr == 'otsu':
            m8 = cv2.normalize(m, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8) if m.dtype != np.uint8 else m
            return cv2.threshold(m8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        k = float(self.thr[2:])
        return ((m > m.mean() + k * m.std()) * 255).astype(np.uint8)

    def _rois_cpu(self, gray):
        small = cv2.resize(gray, (self.rs, round(self.H * self.rs / self.W)), interpolation=cv2.INTER_AREA)
        sc = self.roi == 'scharr'
        gx = cv2.Scharr(small, cv2.CV_16S, 1, 0) if sc else cv2.Sobel(small, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Scharr(small, cv2.CV_16S, 0, 1) if sc else cv2.Sobel(small, cv2.CV_16S, 0, 1, ksize=3)
        if self.roi == 'orient':  # 구조 텐서의 일관성(coherence) × 에너지: 한 방향으로 정렬된 기울기가 모인 곳
            fx, fy = gx.astype(np.float32), gy.astype(np.float32)
            jxx, jyy, jxy = (cv2.blur(a, (9, 9)) for a in (fx * fx, fy * fy, fx * fy))
            en = jxx + jyy
            coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (en + 1e-6)
            sc_map = coh * np.sqrt(en)
            m0, m1 = np.where(jxx > jyy, sc_map, 0).astype(np.float32), np.where(jxx <= jyy, sc_map, 0).astype(np.float32)
        else:  # 한 축 기울기는 강하고 다른 축은 약한 곳 (Gallo & Manduchi)
            ax, ay = cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy)
            m0, m1 = cv2.blur(cv2.subtract(ax, ay), (9, 9)), cv2.blur(cv2.subtract(ay, ax), (9, 9))
        return self._boxes_from_masks([self._thresh(m0), self._thresh(m1)])

    # ---------------- ROI 추출 (CUDA) ----------------
    def _rois_cuda(self, frame):
        torch, F = self.torch, self.F
        with torch.no_grad():
            t = torch.from_numpy(frame).cuda(non_blocking=True).float()
            g = (0.114 * t[..., 0] + 0.587 * t[..., 1] + 0.299 * t[..., 2])[None, None]
            small = F.interpolate(g, size=(round(self.H * self.rs / self.W), self.rs), mode='area')
            ax, ay = F.conv2d(small, self.kx, padding=1).abs(), F.conv2d(small, self.ky, padding=1).abs()
            k = float(self.thr[2:]) if self.thr != 'otsu' else 2.0
            ck = [(odd(self.ckh), odd(self.ckw)), (odd(self.ckw), odd(self.ckh))]  # (높이, 너비) — 방향 0 은 가로로 긴 커널
            masks = []
            for o, m in enumerate(((ax - ay).clamp(min=0), (ay - ax).clamp(min=0))):
                m = F.avg_pool2d(m, 9, stride=1, padding=4)
                bw = (m > m.mean() + k * m.std()).float()
                kh, kw = ck[o]
                dil = F.max_pool2d(bw, (kh, kw), stride=1, padding=(kh // 2, kw // 2))
                ero = -F.max_pool2d(-dil, (kh, kw), stride=1, padding=(kh // 2, kw // 2))
                masks.append((ero[0, 0] > 0.5).to(torch.uint8).cpu().numpy() * 255)
        return self._boxes_from_masks(masks, close=False)

    # ---------------- 해독 ----------------
    def _pre(self, g, chain):
        for p in chain:
            if p.startswith('up'):
                k = float(p[2:])  # 정수 또는 1.5 같은 소수
                g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
            elif p.startswith('aniso'):
                g = cv2.resize(g, None, fx=int(p[5:]), fy=1, interpolation=cv2.INTER_CUBIC)
            elif p == 'clahe':
                g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
            elif p == 'otsu':
                g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            elif p == 'unsharp':
                g = cv2.addWeighted(g, 1.6, cv2.GaussianBlur(g, (0, 0), 1.5), -0.6, 0)
        return g

    def _zx(self, g, rotate, down, inv):
        out = {}
        g = np.ascontiguousarray(g)
        for b in self.bins:
            for c in zxingcpp.read_barcodes(g, formats=self.fmt, try_rotate=rotate, try_downscale=down, try_invert=inv,
                                            binarizer=b, return_errors=False):
                if c.valid and c.text:
                    p = c.position  # 영역 좌표계에서의 바코드 중심 (skipcov 용)
                    xs, ys = [q.x for q in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)], [q.y for q in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)]
                    out.setdefault((str(c.format), c.text), (sum(xs) / 4, sum(ys) / 4))
            if out:  # 적응형 이진화: 첫 이진화로 읽히면 다음은 시도하지 않음
                break
        return out

    @staticmethod
    def _orient(g):
        """지배적 기울기 방향: 0 = 세로 막대(가로로 읽는 바코드), 1 = 가로 막대(90° 돌려야 함)."""
        s = 320 / max(g.shape[1], 1)
        small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
        gx, gy = cv2.Sobel(small, cv2.CV_16S, 1, 0), cv2.Sobel(small, cv2.CV_16S, 0, 1)
        return int(np.abs(gy).sum() > np.abs(gx).sum())

    @staticmethod
    def _chain_scale(chain):
        sx = sy = 1.0
        for p in chain:
            if p.startswith('up'):
                sx *= float(p[2:]); sy *= float(p[2:])
            elif p.startswith('aniso'):
                sx *= int(p[5:])
        return sx, sy

    def _decode_region(self, item):
        """영역 하나 → {(형식, 텍스트): 프레임 좌표계 바코드 중심 또는 None}. 중심은 hybrid+skipcov 에서만 쓴다."""
        g0, orient, chains, ox, oy = item
        found = {}
        for chain in chains:
            sx, sy = self._chain_scale(chain)
            for k, ctr in self._decode_one(self._pre(g0, chain), orient).items():
                found[k] = None if (ctr is None or self.rotmode != 'try') else (ox + ctr[0] / sx, oy + ctr[1] / sy)
        return found

    def _decode_one(self, g, orient):
        rotate = True
        if self.rotmode != 'try':
            hint = orient if orient is not None else self._orient(g)
            if hint:
                g = np.rot90(g)
            rotate = False
        if self.strip and orient is not None:
            h = g.shape[0]
            band = max(8, h // 4)
            r = self._zx(g[max(0, h // 2 - band // 2):h // 2 + band // 2 + 1], rotate, False, False)
            if r:
                return r
        if self.cascade:
            r = self._zx(g, False, False, False)
            if r:
                return r
        r = self._zx(g, rotate, True, True)
        if not r and self.rotmode == 'estfb':
            r = self._zx(g, True, True, True)
        return r

    def __call__(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        with self._lock:
            self.stats['frames'] += 1
        found = {}
        if self.hybrid:  # 타일 먼저 → (이미 읽힌 바코드를 가진 ROI 는 건너뛰고) ROI 추가
            found = self._run(self._tiles(gray))
            boxes = self._rois_cuda(frame) if self.hw == 'cuda' else self._rois_cpu(gray)
            if self.skipcov:
                ctrs = [v for v in found.values() if v]
                boxes = [b for b in boxes if not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for cx, cy in ctrs)]
            found.update(self._run([(gray[y1:y2, x1:x2], o, self.rchains, x1, y1) for x1, y1, x2, y2, o in boxes]))
        elif self.roi:
            boxes = self._rois_cuda(frame) if self.hw == 'cuda' else self._rois_cpu(gray)
            found = self._run([(gray[y1:y2, x1:x2], o, self.rchains, x1, y1) for x1, y1, x2, y2, o in boxes])
        else:
            found = self._run(self._tiles(gray))
        # c = 프레임 좌표계 바코드 중심 (cx, cy), 모르면 None. 순서 복원용(E7). 기존 호출자는 format/text/variants 만 쓰므로 영향 없음
        return [dict(format=f, text=t, variants=['nd'], c=ctr) for (f, t), ctr in found.items()]

    def _run(self, regions):
        with self._lock:
            self.stats['regions'] += len(regions)  # hybrid 에서는 프레임당 두 번 불리므로 영역 수만 누적한다
        results = list(self.pool.map(self._decode_region, regions)) if self.pool and len(regions) > 1 else [self._decode_region(r) for r in regions]
        found = {}
        for r in results:
            found.update(r)
        return found
