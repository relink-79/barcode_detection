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
 [E10 zharkov] roi=zharkov  ROI 찾기를 BarBeR 의 zharkov 분할 모델(학습 없이 공개 가중치)로 대신한다. exp/zharkov.py
                zin=<입력 폭 px> (640)  zbk=cpu|cuda|trt (cpu)  zw=<가중치 이름 또는 경로> (zharkov_640_0).  rm(여백)은 그대로 쓰고 rs·ck·thr·rmin·asp 는 쓰지 않는다
 [E11 속도]    (모두 기본값 = 지금 동작 그대로. 계획서 plans/E11_nd9_speedup_20261215.md)
                fpar=1   (A4) hybrid=1 에서 ROI 찾기를 호출 스레드(워커)마다 하나씩 둔 보조 스레드에서 돌리고 그동안 워커는 타일을 해독한다. 둘이 끝나면 skipcov → ROI 해독(결과는 그대로)
                rsplit=2 (A5) fpar=1 필요. ROI 해독을 둘로 나눈다: 보조 스레드가 1·3·5…번째 ROI, 워커가 2·4·6…번째. 합칠 때 원래 순서를 지킨다(결과는 그대로)
                cvt=<n>  (A1) cv2.setNumThreads(n) (프로세스 전체). 기본은 건드리지 않음
                inv=0    (B1) zxing try_invert 끔(타일·ROI 모두)   dsc=0 (B2) try_downscale 끔   rpre/pre 사슬 단계 lup<k> (B4) = INTER_LINEAR 로 k배 확대(up<k> 는 INTER_CUBIC)
 [E13 13e]     (모두 기본값 = 꺼짐: fb 가 없으면 어떤 분기도 타지 않고 출력은 그대로다. 계획서 plans/E13_gallo_structure_decode_20261216.md 13e, 10-6절. fpar=1 필요, prof·zharkov 와는 쓰지 않는다)
                fb=z|zr|t3  (t3 = E14 14d: 그 ROI 를 14b 동결 T3 리더로. 보드 tech_b_lib.run_real 경로) ROI 해독이 끝난 뒤 실패 ROI(아무것도 못 읽은 ROI) 중 fbk 개를 대체 해독으로 다시 읽는다. z = 그 ROI 에 zxing up4,clahe, zr = 여백 12모듈 확장 + 방향·기울기 보정(gallo.py 도우미) 뒤 zxing up4,clahe
                fbk=<k>  프레임마다 다시 읽을 실패 ROI 수 (1). rsplit=2 이고 k>=2 면 고른 순서의 홀수 번째는 보조 스레드, 짝수 번째는 워커가 읽는다
                fbc=1    (E14 14d) 대체 해독 출력을 found 에 합치지 않고 take_fb() 로 따로 돌려준다(원 출력 그대로: 프레임·ROI·문자열·중심). 합치기와 ·c 거르기는 호출자(expbench worker_fb)가 한다. 기본 꺼짐
                prof+fb  (E15 15a 0단계) prof=True 와 fb=zr 를 함께 쓰면 _call_fpar_prof 가 대체 해독도 부르고, Zr 의 준비·×4·CLAHE·zxing·위치 변환을 호출마다 잰다(rec['fbcalls'], 'fb' 단계). 계산·출력은 prof 끈 경우와 같아야 한다(15a 0단계 검사)
                fbsel=rank|lru|rand|randf  고르는 방식 (rank). rank = 바코드다운 점수(Sobel 방향 치우침) 순. lru = 자리 기억(세계 좌표, exp/e13_lru.py)에서 안 읽어 본·오래 안 읽은 자리 먼저(테두리 ROI 제외).
                         rand = 테두리 제외 후보에서 무작위(시드 20261216, 난수 하나를 처리 순서대로 나눠 쓴다: E13). randf = 프레임별 시드(E14 8-10절: 프레임 f 의 테두리 제외 후보에서 default_rng([20261216, f]).permutation 의 앞 k개, 처리 순서와 무관). lru 는 expbench 가 set_motion 으로 누적 이동량(--motion thread|post)을, 워커가 set_frame 으로 프레임 번호를 넘겨 줘야 한다
                fbextra=0|1|2 (0) E19: 비동기 Zr·randf·fbk=2 에서만 허용. 앞 2개를 유지하고 3·4번째 후보 중 h>=2w, 100wh<=1920*1080 인 것만 순서대로 추가한다
"""
import hashlib
import queue
import threading
import time
import os
from functools import wraps
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import zxingcpp

LA, GH = zxingcpp.Binarizer.LocalAverage, zxingcpp.Binarizer.GlobalHistogram
SOBEL_X = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
MAX_ROIS = 40  # 병리적으로 많은 후보가 나와도 해독 시간이 폭주하지 않게
_pc, _tt = time.perf_counter, time.thread_time


def _nvtx(name):
    if os.environ.get('E15_NVTX') != '1':
        return lambda f: f
    from torch.cuda import nvtx

    def decorate(fn):
        @wraps(fn)
        def traced(*args, **kwargs):
            label = name
            if name == 'E15.frame' and args:
                k = getattr(args[0]._tl, 'fb_k', None)
                if k is not None:
                    label = f'{name} k={k}'
            nvtx.range_push(label)
            try:
                return fn(*args, **kwargs)
            finally:
                nvtx.range_pop()
        return traced
    return decorate


def _stamp():
    """E9 --prof 전용: (벽시계, 스레드 CPU) 시각. prof 가 꺼져 있으면 아무 데서도 부르지 않는다."""
    return _pc(), _tt()


def _bar_score(g):
    """E13 fb 순위 점수 = exp/roi_sets.py bar_score 와 같은 식: ROI 그레이 crop 안 Sobel 기울기의 방향 치우침 max(Σ|gx|, Σ|gy|) / (Σ|gx| + Σ|gy|)"""
    gx = cv2.Sobel(g, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_16S, 0, 1, ksize=3)
    sx, sy = float(np.abs(gx).sum()), float(np.abs(gy).sum())
    return max(sx, sy) / (sx + sy + 1e-9)


def _lru_live():
    """E13 13e 실시간용 자리 기억 = exp/e13_lru.py LruSites 와 같은 선택(같은 값·같은 순서)인데 (1) 짝짓기 IoU 를 한 번에 계산하고 (2) 등록 순위 점수는 동점 묶음에서만 계산한다(score 가 호출 가능이면).
    같은 선택임은 exp/e13_identity.py fb Zrlru_2 가 오프라인 결과와 프레임·박스·순서까지 대조해 확인한다."""
    from e13_lru import DEAD, IOU_MIN, LruSites, is_edge

    class LruLive(LruSites):
        def select(self, f, boxes, score, k, px, py):
            n = len(boxes)
            W = np.asarray(boxes, float) - np.array([px, py, px, py])
            ai = np.nonzero(f - self.last_seen[:self.ns] <= DEAD)[0]
            pairs = []
            if len(ai) and n:
                Sx = self.Sb[ai]
                iw = np.minimum(W[:, None, 2], Sx[None, :, 2]) - np.maximum(W[:, None, 0], Sx[None, :, 0])
                ih = np.minimum(W[:, None, 3], Sx[None, :, 3]) - np.maximum(W[:, None, 1], Sx[None, :, 1])
                inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
                v = inter / (((W[:, 2] - W[:, 0]) * (W[:, 3] - W[:, 1]))[:, None] + ((Sx[:, 2] - Sx[:, 0]) * (Sx[:, 3] - Sx[:, 1]))[None, :] - inter)
                ii, jj = np.nonzero(v >= IOU_MIN)
                pairs = [(v[i, j], int(i), int(ai[j])) for i, j in zip(ii, jj)]
            pairs.sort(reverse=True)
            ui, uj, m = set(), set(), {}
            for v_, i, j in pairs:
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
            cand = [i for i in range(n) if not is_edge(boxes[i]) and not self.read[m[i]]]
            lt = {i: int(self.last_try[m[i]]) for i in cand}
            cand.sort(key=lambda i: (lt[i] >= 0, max(lt[i], 0), i))          # 점수 없이 (미시도, 마지막 시도, 번호) 로 먼저 묶는다
            order, a = [], 0
            while a < len(cand) and (k is None or len(order) < k):
                b = a + 1
                while b < len(cand) and (lt[cand[b]] >= 0, max(lt[cand[b]], 0)) == (lt[cand[a]] >= 0, max(lt[cand[a]], 0)):
                    b += 1
                grp = cand[a:b]
                if len(grp) > 1:                                              # 동점 묶음 안에서만 등록 순위 점수(큰 것 먼저), 같으면 번호
                    sc = {i: (score(i) if callable(score) else score[i]) for i in grp}
                    grp = sorted(grp, key=lambda i: (-sc[i], i))
                order += grp
                a = b
            ch = order if k is None else order[:k]
            for i in ch:
                self.last_try[m[i]] = max(self.last_try[m[i]], f)
            return ch, [m[i] for i in ch]
    return LruLive()


def _fb_edge(b):
    """E13 fb: ROI 박스가 화면 테두리에 닿는가(exp/e13_lru.py is_edge 와 같은 식)"""
    return bool(b[0] <= 0 or b[1] <= 0 or b[2] >= 1920 or b[3] >= 1080)


def _fbextra_config_ok(extra, fb, fbsel, fbk, fbasync):
    return extra in (0, 1, 2) and (extra == 0 or (fb == 'zr' and fbsel == 'randf' and fbk == 2 and fbasync))


def _fbextra_ok(box):
    x1, y1, x2, y2 = map(int, box)
    w, h = x2 - x1, y2 - y1
    return w > 0 and h > 0 and h >= 2 * w and 100 * w * h <= 1920 * 1080


def _fb_randf_ordered(order, boxes, k, extra):
    chosen = list(order[:k])
    for i in order[k:k + 2]:
        if len(chosen) >= k + extra:
            break
        if extra and _fbextra_ok(boxes[i]):
            chosen.append(i)
    return chosen


class _Aux:
    """E11 fpar/rsplit: 보조 스레드 1개. 호출 스레드(워커)마다 하나씩 처음 쓸 때 만들어 계속 쓴다(프레임마다 만들지 않는다).
    submit(fn, *a) → 기다리는 함수. 그 함수를 부르면 결과를 돌려주고, 보조 스레드에서 예외가 났으면 호출 스레드에서 다시 던진다."""

    def __init__(self):
        self.q = queue.SimpleQueue()
        threading.Thread(target=self._loop, daemon=True, name='nd-aux').start()

    def _loop(self):
        while True:
            fn, a, box, ev = self.q.get()
            try:
                box.append((True, fn(*a)))
            except BaseException as e:  # 호출 쪽에서 다시 던진다
                box.append((False, e))
            ev.set()

    def submit(self, fn, *a):
        box, ev = [], threading.Event()
        self.q.put((fn, a, box, ev))

        def wait():
            ev.wait()
            ok, v = box[0]
            if not ok:
                raise v
            return v
        return wait


def parse_spec(s):
    return dict(kv.split('=', 1) for kv in s.split(';') if kv.strip())


def odd(n):
    return n if n % 2 else n + 1


class NDPipeline:
    def __init__(self, spec, W, H, prof=False):
        c = parse_spec(spec)
        self.spec, self.W, self.H = spec, W, H
        # E9 prof=True: 프레임 하나(__call__, hybrid 경로)의 단계별 시간(벽시계·스레드 CPU)을 스레드별 저장소에 남긴다. 해독 결과는 바꾸지 않는다.
        #   기록은 take_prof() 로 가져간다(호출한 스레드의 마지막 __call__ 것). 꺼져 있으면(기본) 아래 모든 계측 분기는 건너뛴다.
        self.prof = prof
        self._tl = threading.local()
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
        self.e17 = c.get('e17', '')
        self.e17trace = c.get('e17trace') == '1'
        self.e17audit = False
        assert self.e17 in ('', 'G', 'S', 'C') and (not self.e17trace or self.e17 in ('G', 'S', 'C'))
        self.e17_rows, self._e17_lock = ([], threading.Lock()) if self.e17trace else (None, None)
        # E10: roi=zharkov(zrep) 이면 ROI 찾기를 zharkov 분할 모델이 대신하고, zadd=1(합집합, hybrid 전용)이면 지금 ROI 찾기는 그대로 두고 zharkov ROI 를 따로(MAX_ROIS 각각) 더한다.
        #   zadd 의 zharkov ROI 는 zpre 사슬(기본 = rpre)로 해독하고 skipcov 는 둘 다에 적용한다. 두 출처의 박스가 겹쳐도 합치지 않고 겹친 수만 stats['z_ovl'] 에 센다. 둘 다 없으면 기본 경로 그대로
        self.zrep, self.zadd = self.roi == 'zharkov', c.get('zadd') == '1'
        assert not (self.zadd and (self.zrep or not self.hybrid)), 'zadd=1 은 hybrid=1 이고 roi=zharkov 가 아닐 때만'
        self.zh = None
        if self.zrep or self.zadd:
            from zharkov import ZharkovROI
            self.zh = ZharkovROI(zin=int(c.get('zin', 640)), zbk=c.get('zbk', 'cpu'), zw=c.get('zw', 'zharkov_640_0'), rm=self.rm, maxrois=MAX_ROIS, W=W, H=H)
        self.zchains = parse_chains(c['zpre']) if 'zpre' in c else self.rchains
        # E11: 기본값은 지금 동작 그대로. fpar/rsplit 은 같은 일을 다른 스레드에서 하는 것이라 결과가 같아야 하고, inv/dsc/lup 은 zxing 옵션·확대 방식을 바꾸므로 결과가 바뀔 수 있다(B류)
        self.fpar, self.rsplit = c.get('fpar') == '1', int(c.get('rsplit', 1))
        assert self.rsplit in (1, 2) and (self.rsplit == 1 or self.fpar), 'rsplit=2 는 fpar=1 이 필요하다'
        assert not self.fpar or (self.hybrid and self.hw == 'cpu' and self.par <= 1 and self.zh is None), 'fpar=1 은 hybrid=1, hw=cpu, par 없음, zharkov 없음에서만 지원한다(prof 는 E11 11d 에서 허용: _call_fpar_prof)'
        assert not self.e17 or (self.fpar and self.hw == 'cpu' and self.roi == 'sobel' and not prof), 'E17 backend 는 fpar=1, roi=sobel, hw=cpu, prof 꺼짐에서만 지원한다'
        self.inv, self.dsc = c.get('inv', '1') != '0', c.get('dsc', '1') != '0'  # zxing try_invert / try_downscale (기본 켬)
        # E13 13e: 실패 ROI 대체 해독(기본 꺼짐)
        self.fb, self.fbk, self.fbsel = c.get('fb', ''), int(c.get('fbk', 1)), c.get('fbsel', 'rank')
        self.fbextra = int(c.get('fbextra', 0))
        self._fb_arm_name = f'{self.fb}{self.fbsel}_{self.fbk}' + (f'+{self.fbextra}' if self.fbextra else '')
        self.fbc = c.get('fbc') == '1'   # E14 14d: 대체 해독 출력을 found 에 합치지 않고 take_fb() 로 따로 돌려준다(실시간 ·c 거르기가 받는다). 기본 꺼짐
        self.fbasync = c.get('fbasync') == '1'
        assert _fbextra_config_ok(self.fbextra, self.fb, self.fbsel, self.fbk, self.fbasync), 'fbextra=0|1|2; 비영 값은 비동기 Zr·randf·fbk=2 에서만 지원한다'
        self.fbq = int(c.get('fbq', 16))
        self.fbthreads = int(c.get('fbthreads', 1))
        self._fb_async_q = self._fb_async_threads = None
        self._fb_async_done = queue.SimpleQueue()
        assert self.fbq in (0, 16) and self.fbthreads in (1, 2), 'fbq=0|16, fbthreads=1|2'
        assert not self.fbasync or (self.fb == 'zr' and self.fbsel == 'randf' and not self.fbc and not self.prof), 'fbasync 는 fb=zr, fbsel=randf, fbc/prof 꺼짐에서만 지원한다'
        self._fb_motion = None
        if self.fb:
            assert self.fb in ('z', 'zr', 't3') and self.fbsel in ('rank', 'lru', 'rand', 'randf') and self.fbk >= 1, 'fb=z|zr|t3, fbk>=1, fbsel=rank|lru|rand|randf'
            assert self.fpar and self.zh is None and self.rotmode == 'try', 'fb 는 fpar=1 경로(zharkov 없음, rot=try)에서만 지원한다'
            assert not self.prof or (self.fb == 'zr' and not self.fbc), 'prof 와 fb 는 fb=zr(·c 없음)일 때만 함께 쓴다(E15 15a 0단계: 단계 계측은 Zr 의 준비·확대·CLAHE·zxing 4구간)'
            self.fb_reset()
        if 'cvt' in c:
            cv2.setNumThreads(int(c['cvt']))
        self.stats = dict(frames=0, regions=0, z_dec=0, z_ovl=0)  # 프레임당 평균 영역(타일/ROI) 수 확인용. z_dec/z_ovl = zadd 로 해독한 zharkov 박스 수/그중 nd9 박스와 겹친 수
        self._lock = threading.Lock()
        if self.prof:
            assert self.hybrid and self.hw == 'cpu' and self.par <= 1, 'prof 는 hybrid=1, hw=cpu, par 없음에서만 지원한다(기록이 호출 스레드에 모여야 한다)'
        if self.hw == 'cuda':
            import torch
            import torch.nn.functional as F
            self.torch, self.F = torch, F
            k = torch.tensor(SOBEL_X, dtype=torch.float32, device='cuda')
            self.kx, self.ky = k[None, None], k.t()[None, None]
        self._e17_torch = self._e17_F = None
        if self.e17 in ('G', 'S'):
            import torch
            import torch.nn.functional as F
            self._e17_torch, self._e17_F = torch, F

    # ---------------- E9 prof 도우미 ----------------
    def take_prof(self):
        """prof 가 켜져 있을 때 이 스레드가 마지막으로 끝낸 __call__ 의 기록을 돌려주고 비운다. 없으면 None."""
        r = getattr(self._tl, 'rec', None)
        self._tl.rec = None
        return r

    def _acc(self, name, t):
        """기록 rec[name] 에 (벽시계, 스레드 CPU) 경과 시간을 더한다. t = _stamp() 값."""
        rec = getattr(self._tl, 'rec', None)
        if rec is not None:
            w, c = rec.get(name, (0.0, 0.0))
            rec[name] = (w + _pc() - t[0], c + _tt() - t[1])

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
        if self.prof and getattr(self._tl, 'rec', None) is not None:
            self._tl.rec['n_cand'] = len(out)  # MAX_ROIS 로 자르기 전의 후보 수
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

    @staticmethod
    def _e17_hash(maps):
        h = hashlib.sha256()
        for m in maps:
            h.update(memoryview(np.ascontiguousarray(m)))
        return h.hexdigest()

    def _e17_cpu_opt_maps(self, small):
        gx, gy = cv2.spatialGradient(small, ksize=3)
        ax, ay = cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy)
        both = cv2.blur(cv2.merge((cv2.subtract(ax, ay), cv2.subtract(ay, ax))), (9, 9))
        return list(cv2.split(both))

    def _e17_cuda_maps(self, small):
        torch, F = self._e17_torch, self._e17_F
        local = self._tl
        if not hasattr(local, 'e17_stream'):
            h, w = small.shape
            local.e17_stream = torch.cuda.Stream()
            local.e17_kx = torch.tensor(SOBEL_X, dtype=torch.float32, device='cuda')[None, None]
            local.e17_ky = local.e17_kx.transpose(2, 3)
            local.e17_host_in = torch.empty((1, 1, h, w), dtype=torch.uint8, pin_memory=True)
            local.e17_dev_in = torch.empty((1, 1, h, w), dtype=torch.float32, device='cuda')
            local.e17_host_out = torch.empty((2, h, w), dtype=torch.uint8, pin_memory=True)
            local.e17_done = torch.cuda.Event(enable_timing=self.e17trace)
            if self.e17trace:
                local.e17_start = torch.cuda.Event(enable_timing=True)
        local.e17_host_in.copy_(torch.from_numpy(small))
        with torch.cuda.stream(local.e17_stream), torch.no_grad():
            if self.e17trace:
                local.e17_start.record(local.e17_stream)
            local.e17_dev_in.copy_(local.e17_host_in, non_blocking=True)
            p = F.pad(local.e17_dev_in, (1, 1, 1, 1), mode='reflect')
            ax = F.conv2d(p, local.e17_kx).abs().round().clamp_(0, 255)
            ay = F.conv2d(p, local.e17_ky).abs().round().clamp_(0, 255)
            z = torch.cat(((ax - ay).clamp_min_(0), (ay - ax).clamp_min_(0)), dim=1)
            z = F.avg_pool2d(F.pad(z, (4, 4, 4, 4), mode='reflect'), 9, stride=1).round().clamp_(0, 255)
            local.e17_host_out.copy_(z[0].to(torch.uint8), non_blocking=True)
            local.e17_done.record(local.e17_stream)
        local.e17_done.synchronize()
        local.e17_gpu_ms = local.e17_start.elapsed_time(local.e17_done) if self.e17trace else None
        return [local.e17_host_out[i].numpy() for i in range(2)]

    def _e17_rois(self, gray, frame_k):
        started = _pc()
        boxes = self._rois_cpu(gray)
        finished = _pc()
        return dict(boxes=boxes, started=started, finished=finished,
                    gpu_ms=getattr(self._tl, 'e17_gpu_ms', None), map_sha=getattr(self._tl, 'e17_map_sha', None),
                    binary_sha=getattr(self._tl, 'e17_binary_sha', None), k=frame_k)

    def e17_prepare(self, frame):
        """Warm the per-worker auxiliary CUDA context and reusable buffers before the timed input starts."""
        if self.e17 not in ('G', 'S'):
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._aux().submit(self._rois_cpu, gray)()

    @_nvtx('E15.roi_find')
    def _rois_cpu(self, gray):
        prof = self.prof
        if prof:
            t = _stamp()
        small = cv2.resize(gray, (self.rs, round(self.H * self.rs / self.W)), interpolation=cv2.INTER_AREA)
        if prof:
            self._acc('rf_resize', t)
            t = _stamp()
        if self.e17 == 'C':
            m0, m1 = self._e17_cpu_opt_maps(small)
        elif self.e17 in ('G', 'S'):
            m0, m1 = self._e17_cuda_maps(small)
        else:
            sc = self.roi == 'scharr'
            gx = cv2.Scharr(small, cv2.CV_16S, 1, 0) if sc else cv2.Sobel(small, cv2.CV_16S, 1, 0, ksize=3)
            gy = cv2.Scharr(small, cv2.CV_16S, 0, 1) if sc else cv2.Sobel(small, cv2.CV_16S, 0, 1, ksize=3)
        if self.e17 not in ('C', 'G', 'S') and self.roi == 'orient':  # 구조 텐서의 일관성(coherence) × 에너지: 한 방향으로 정렬된 곳
            fx, fy = gx.astype(np.float32), gy.astype(np.float32)
            jxx, jyy, jxy = (cv2.blur(a, (9, 9)) for a in (fx * fx, fy * fy, fx * fy))
            en = jxx + jyy
            coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (en + 1e-6)
            sc_map = coh * np.sqrt(en)
            m0, m1 = np.where(jxx > jyy, sc_map, 0).astype(np.float32), np.where(jxx <= jyy, sc_map, 0).astype(np.float32)
        elif self.e17 not in ('C', 'G', 'S'):  # 한 축 기울기는 강하고 다른 축은 약한 곳 (Gallo & Manduchi)
            ax, ay = cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy)
            m0, m1 = cv2.blur(cv2.subtract(ax, ay), (9, 9)), cv2.blur(cv2.subtract(ay, ax), (9, 9))
        if self.e17trace:
            self._tl.e17_map_sha = self._e17_hash((m0, m1))
        if prof:  # rf_grad = Sobel·abs·subtract·blur, rf_thresh = Otsu 2번, rf_box = 닫힘·연결요소·필터·정렬. 아래 계산 순서와 값은 prof 가 꺼진 경로와 같다
            self._acc('rf_grad', t)
            t = _stamp()
            b0 = self._thresh(m0)
            b1 = self._thresh(m1)
            if self.e17trace:
                self._tl.e17_binary_sha = self._e17_hash((b0, b1))
            self._acc('rf_thresh', t)
            t = _stamp()
            out = self._boxes_from_masks([b0, b1])
            self._acc('rf_box', t)
            return out
        b0, b1 = self._thresh(m0), self._thresh(m1)
        if self.e17trace:
            self._tl.e17_binary_sha = self._e17_hash((b0, b1))
        return self._boxes_from_masks([b0, b1])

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
            elif p.startswith('lup'):  # E11 B4: INTER_LINEAR 확대
                k = float(p[3:])
                g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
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
            elif p.startswith('lup'):
                sx *= float(p[3:]); sy *= float(p[3:])
            elif p.startswith('aniso'):
                sx *= int(p[5:])
        return sx, sy

    def _decode_region(self, item):
        """영역 하나 → {(형식, 텍스트): 프레임 좌표계 바코드 중심 또는 None}. 중심은 hybrid+skipcov 에서만 쓴다."""
        g0, orient, chains, ox, oy = item
        found = {}
        for chain in chains:
            sx, sy = self._chain_scale(chain)
            if self.prof:  # 영역 하나·사슬 하나: 전처리(up) 시간과 해독(zx = _decode_one 전체) 시간을 따로 잰다. 해독 호출과 인자는 아래 else 와 같다
                t = _stamp()
                g1 = self._pre(g0, chain)
                t1 = _stamp()
                res = self._decode_one(g1, orient)
                t2 = _stamp()
                rec = getattr(self._tl, 'rec', None)
                if rec is not None:
                    rec['regions'].append((getattr(self._tl, 'kind', -1), g0.shape[1], g0.shape[0], -1 if orient is None else orient,
                                           t1[0] - t[0], t1[1] - t[1], t2[0] - t1[0], t2[1] - t1[1], len(res), getattr(self._tl, 'thr', 0)))  # 마지막 = 스레드(0 워커, 1 보조: E11 11d)
            else:
                res = self._decode_one(self._pre(g0, chain), orient)
            for k, ctr in res.items():
                found[k] = None if (ctr is None or self.rotmode != 'try') else (ox + ctr[0] / sx, oy + ctr[1] / sy)
        return found

    @_nvtx('E15.zxing')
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
        r = self._zx(g, rotate, self.dsc, self.inv)
        if not r and self.rotmode == 'estfb':
            r = self._zx(g, True, self.dsc, self.inv)
        return r

    @_nvtx('E15.frame')
    def __call__(self, frame):
        prof = self.prof
        if prof:  # E9: 이 스레드의 기록을 새로 시작. rec['call'] = __call__ 전체(끝에서 채움)
            rec = self._tl.rec = dict(regions=[])
            t_all = t = _stamp()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prof:
            self._acc('gray', t)
        with self._lock:
            self.stats['frames'] += 1
        found = {}
        if self.fpar:  # E11 A4/A5: ROI 찾기 ∥ 타일 해독 (hybrid 경로와 같은 결과, 단계가 다른 스레드에서 돈다)
            found = self._call_fpar(gray)
        elif self.hybrid:  # 타일 먼저 → (이미 읽힌 바코드를 가진 ROI 는 건너뛰고) ROI 추가
            if prof:
                t = _stamp()
            found = self._run(self._tiles(gray), 0)
            if prof:
                self._acc('tile', t)
                t = _stamp()
            boxes = self.zh(frame) if self.zrep else self._rois_cuda(frame) if self.hw == 'cuda' else self._rois_cpu(gray)
            zb = self.zh(frame) if self.zadd else []  # E10 합집합: zharkov ROI 를 따로 더한다
            if prof:
                self._acc('roi_find', t)
                rec['n_roi_raw'] = len(boxes)
            if self.skipcov:
                if prof:
                    t = _stamp()
                ctrs = [v for v in found.values() if v]
                boxes = [b for b in boxes if not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for cx, cy in ctrs)]
                zb = [b for b in zb if not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for cx, cy in ctrs)]
                if prof:
                    self._acc('skipcov', t)
            if zb:
                n_ovl = sum(any(min(b[2], a[2]) > max(b[0], a[0]) and min(b[3], a[3]) > max(b[1], a[1]) for a in boxes) for b in zb)
                with self._lock:
                    self.stats['z_dec'] += len(zb)
                    self.stats['z_ovl'] += n_ovl
            if prof:
                rec['n_roi_dec'] = len(boxes)
                t = _stamp()
            found.update(self._run([(gray[y1:y2, x1:x2], o, self.rchains, x1, y1) for x1, y1, x2, y2, o in boxes]
                                   + [(gray[y1:y2, x1:x2], o, self.zchains, x1, y1) for x1, y1, x2, y2, o in zb], 1))
            if prof:
                self._acc('roi_dec', t)
        elif self.roi:
            boxes = self.zh(frame) if self.zrep else self._rois_cuda(frame) if self.hw == 'cuda' else self._rois_cpu(gray)
            found = self._run([(gray[y1:y2, x1:x2], o, self.rchains, x1, y1) for x1, y1, x2, y2, o in boxes])
        else:
            found = self._run(self._tiles(gray))
        # c = 프레임 좌표계 바코드 중심 (cx, cy), 모르면 None. 순서 복원용(E7). 기존 호출자는 format/text/variants 만 쓰므로 영향 없음
        out = [dict(format=f, text=t, variants=['nd'], c=ctr) for (f, t), ctr in found.items()]
        if prof:
            self._acc('call', t_all)  # __call__ 전체(위 단계 + 나머지)
            rec['n_found'] = len(out)
        return out

    def _aux(self):
        a = getattr(self._tl, 'aux', None)
        if a is None:
            a = self._tl.aux = _Aux()
        return a

    @_nvtx('E15.hybrid_fpar')
    def _call_fpar(self, gray):
        """hybrid 경로(__call__)와 같은 일을 같은 순서로 하되, ROI 찾기를 보조 스레드에서 타일 해독과 동시에 한다(fpar=1).
        rsplit=2 면 ROI 해독도 둘로 나눈다. 결과를 합치는 순서는 hybrid 경로와 같다(영역 순서대로 update 한 뒤 타일 결과에 update)."""
        if self.prof:  # E11 11d: 같은 계산에 시각 기록만 더한 짝(아래 _call_fpar_prof). prof 가 꺼져 있으면 이 줄을 지나쳐 아래 원래 경로 그대로다
            return self._call_fpar_prof(gray)
        aux = self._aux()
        if self.e17trace:
            frame_k = getattr(self._tl, 'e17_k', None)
            if self.e17 == 'S':
                tile_start = _pc()
                found = self._run(self._tiles(gray), 0)
                tile_end = _pc()
                roi_submit = _pc()
                wait_find = aux.submit(self._e17_rois, gray, frame_k)
            else:
                roi_submit = _pc()
                wait_find = aux.submit(self._e17_rois, gray, frame_k)
                tile_start = _pc()
                found = self._run(self._tiles(gray), 0)
                tile_end = _pc()
            roi = wait_find()
            boxes_ready = _pc()
            boxes = roi['boxes']
            overlap = max(0.0, min(tile_end, roi['finished']) - max(tile_start, roi['started']))
            row = dict(k=frame_k, backend=self.e17, tile_start=tile_start, tile_end=tile_end, roi_submit=roi_submit,
                       roi_start=roi['started'], roi_end=roi['finished'], boxes_ready=boxes_ready,
                       tile_ms=(tile_end - tile_start) * 1000, roi_ms=(roi['finished'] - roi['started']) * 1000,
                       roi_submit_to_ready_ms=(boxes_ready - roi_submit) * 1000,
                       roi_queue_wait_ms=(roi['started'] - roi_submit) * 1000,
                       tile_to_boxes_wait_ms=max(0.0, boxes_ready - tile_end) * 1000,
                       tile_roi_overlap_ms=overlap * 1000, gpu_event_ms=roi['gpu_ms'],
                       map_sha256=roi['map_sha'], binary_sha256=roi['binary_sha'], boxes=boxes)
            with self._e17_lock:
                self.e17_rows.append(row)
        else:
            wait_find = aux.submit(self._rois_cpu, gray)
            found = self._run(self._tiles(gray), 0)
            boxes = wait_find()
        if self.skipcov:
            ctrs = [v for v in found.values() if v]
            boxes = [b for b in boxes if not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for cx, cy in ctrs)]
        items = [(gray[y1:y2, x1:x2], o, self.rchains, x1, y1) for x1, y1, x2, y2, o in boxes]
        with self._lock:
            self.stats['regions'] += len(items)
        if self.rsplit == 2 and len(items) > 1:
            wait_odd = aux.submit(self._decode_list, items[0::2])  # 1·3·5…번째 ROI
            even = self._decode_list(items[1::2])                  # 2·4·6…번째 ROI
            odd = wait_odd()
            results = [None] * len(items)
            results[0::2], results[1::2] = odd, even
        else:
            results = self._decode_list(items)
        found_roi = {}
        for r in results:
            found_roi.update(r)
        if self.fb:  # E13 13e: 실패 ROI 대체 해독(워커 스레드에서, ROI 결과를 합친 직후)
            self._fb_apply(gray, items, results, found_roi)
        found.update(found_roi)
        return found

    # ---------------- E11 11d: fpar/rsplit 구조의 --prof ----------------
    def _aux_run(self, kind, fn, *a):
        """prof 전용, 보조 스레드에서 돈다: fn(*a) 를 그대로 부르고 (결과, 이 스레드의 단계 기록, 시작 시각, 끝 시각) 을 돌려준다.
        보조 스레드는 자기 기록(_tl.rec)을 따로 쓰고, 호출 스레드(워커)가 끝나고 나서 _merge_aux 로 자기 기록에 합친다."""
        self._tl.rec = dict(regions=[])
        self._tl.kind, self._tl.thr = kind, 1
        s0 = _stamp()
        r = fn(*a)
        s1 = _stamp()
        rec, self._tl.rec = self._tl.rec, None
        return r, rec, s0, s1

    def _merge_aux(self, arec, s0, s1, s_sub, name, lat_name):
        """보조 스레드 기록을 이 스레드(워커) 기록에 합친다. rec[name] = 보조 스레드가 그 일에 쓴 (벽시계, 스레드 CPU), rec[lat_name] = 맡긴 시각부터 보조 스레드가 시작할 때까지(벽시계)."""
        rec = self._tl.rec
        rec[name] = (s1[0] - s0[0], s1[1] - s0[1])
        rec[lat_name] = (s0[0] - s_sub[0], 0.0)
        for k, v in arec.items():
            if k == 'regions':
                rec['regions'].extend(v)
            else:
                rec[k] = v  # rf_resize/rf_grad/rf_thresh/rf_box (벽시계, CPU) 와 n_cand

    @_nvtx('E15.hybrid_fpar_prof')
    def _call_fpar_prof(self, gray):
        """_call_fpar 와 같은 계산(같은 순서, 같은 인자, 같은 합치기)에 시각 기록만 더한다. 기록(워커 rec, 모두 (벽시계, 스레드 CPU)):
          tile = 워커의 타일 해독, find_wait = 타일이 끝난 뒤 ROI 찾기를 기다린 시간(워커가 쉰 시간), roi_find = 보조 스레드의 ROI 찾기 실행 시간(rf_* 는 그 안쪽), find_lat = 맡긴 뒤 보조가 시작하기까지,
          skipcov, rdec_w = 워커의 ROI 해독(짝수 번째), odd_wait = 워커가 홀수 번째 ROI 를 기다린 시간, rdec_a = 보조의 ROI 해독(홀수 번째), odd_lat, roi_dec = 워커가 ROI 단계에 쓴 전체 시간(대기 포함)."""
        rec = self._tl.rec
        aux = self._aux()
        s_find = _stamp()
        wait_find = aux.submit(self._aux_run, 0, self._rois_cpu, gray)
        t = _stamp()
        found = self._run(self._tiles(gray), 0)
        self._acc('tile', t)
        t = _stamp()
        boxes, arec, a0, a1 = wait_find()
        self._acc('find_wait', t)
        self._merge_aux(arec, a0, a1, s_find, 'roi_find', 'find_lat')
        rec['n_roi_raw'] = len(boxes)
        if self.skipcov:
            t = _stamp()
            ctrs = [v for v in found.values() if v]
            boxes = [b for b in boxes if not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for cx, cy in ctrs)]
            self._acc('skipcov', t)
        rec['n_roi_dec'] = len(boxes)
        t_roi = _stamp()
        items = [(gray[y1:y2, x1:x2], o, self.rchains, x1, y1) for x1, y1, x2, y2, o in boxes]
        with self._lock:
            self.stats['regions'] += len(items)
        self._tl.kind, self._tl.thr = 1, 0
        if self.rsplit == 2 and len(items) > 1:
            s_odd = _stamp()
            wait_odd = aux.submit(self._aux_run, 1, self._decode_list, items[0::2])  # 1·3·5…번째 ROI
            t = _stamp()
            even = self._decode_list(items[1::2])                                     # 2·4·6…번째 ROI
            self._acc('rdec_w', t)
            t = _stamp()
            odd, orec, o0, o1 = wait_odd()
            self._acc('odd_wait', t)
            self._merge_aux(orec, o0, o1, s_odd, 'rdec_a', 'odd_lat')
            results = [None] * len(items)
            results[0::2], results[1::2] = odd, even
        else:
            t = _stamp()
            results = self._decode_list(items)
            self._acc('rdec_w', t)
        found_roi = {}
        for r in results:
            found_roi.update(r)
        if self.fb:   # E15 15a 0단계: 계측 경로에도 대체 해독을 넣는다(_call_fpar 와 같은 호출·같은 자리). roi_dec 는 대체 해독 앞에서 닫고, 대체 해독은 'fb' 로 따로 적는다
            self._acc('roi_dec', t_roi)
            t = _stamp()
            self._fb_apply(gray, items, results, found_roi)
            self._acc('fb', t)
            found.update(found_roi)
        else:
            found.update(found_roi)
            self._acc('roi_dec', t_roi)
        return found

    def _decode_list(self, regions):
        return [self._decode_region(r) for r in regions]

    # ---------------- E13 13e: 실패 ROI 대체 해독 (fb=...) ----------------
    def fb_reset(self):
        """대체 해독 상태(자리 기억, 무작위, 기록)를 처음으로. 옵션이 켜져 있으면 만들 때와 expbench 반복(rep)마다 부른다."""
        self.fb_async_close()
        from gallo import Gallo  # 동결본(sha256 29aa380f…). crop 준비·기울기 보정 도우미만 쓴다
        self._G = Gallo
        self._fb_lock = threading.Lock()
        if self.fbsel == 'lru':
            self._sites = _lru_live()
        self._fb_rng = np.random.default_rng(20261216)
        self.fb_sel_log, self.fb_obs = [], []   # 고른 ROI / 받아들인 대체 해독 출력
        self.fb_stats = dict(frames=0, fail_roi=0, tries=0, accepted=0, motion_pred=0, fb_drop=0, fb_async_done=0, fb_async_errors=0, fb_async_service_s=0.0, fb_async_qmax=0)
        self._fb_async_done = queue.SimpleQueue()
        if self.fbasync:
            self._fb_async_q = queue.Queue(maxsize=self.fbq)
            self._fb_async_threads = [threading.Thread(target=self._fb_async_loop, daemon=True, name=f'nd-fbasync-{i}') for i in range(self.fbthreads)]
            for th in self._fb_async_threads:
                th.start()

    def set_frame(self, k, tcap=None, fbjob=0):
        """이 스레드가 지금 해독하는 프레임의 영상 번호(expbench 워커가 해독 직전에 부른다). 안 부르면(워밍업 등) 순위 규칙으로 읽고 기록·자리 기억은 건드리지 않는다."""
        self._tl.fb_k = k
        self._tl.fb_tcap = tcap
        self._tl.fb_job = fbjob
        if self.e17trace:
            self._tl.e17_k = k

    def set_motion(self, fn):
        """fn(k) -> (프레임 k 의 누적 x, 누적 y, 예측했는가). 아직 계산 전이면 직전 속도로 예측한 값이다. lru 의 자리 좌표에 쓴다."""
        self._fb_motion = fn

    @_nvtx('E15.fb_select_merge')
    def _fb_apply(self, gray, items, results, found_roi):
        """items[i] = (ROI gray, 방향, 사슬, x1, y1), results[i] = 그 ROI 의 읽기({} 이면 실패). 실패 ROI 중 fbk 개를 골라 대체 해독하고 읽힌 것을 found_roi 에 더한다."""
        failed = [i for i, r in enumerate(results) if not r]
        if not failed:
            return
        if self.prof:
            ts_sel = _stamp()    # E15: 고르기 시간(고르기 + 기록)
        f = getattr(self._tl, 'fb_k', None)
        boxes = [[items[i][3], items[i][4], items[i][3] + items[i][0].shape[1], items[i][4] + items[i][0].shape[0]] for i in failed]
        pred = False
        if self.fbsel == 'rank' or f is None:
            order = sorted(failed, key=lambda i: (-_bar_score(items[i][0]), i))
            ch = [(i, None) for i in order[:self.fbk]]
        elif self.fbsel == 'lru':
            score = lambda j: _bar_score(items[failed[j]][0])   # 동점 묶음에서만 부른다(선택은 모든 ROI 의 점수를 쓴 것과 같다)
            px, py, pred = self._fb_motion(f)
            with self._fb_lock:  # 고르는 순간 그 프레임 번호로 자리를 선점한다(select 가 마지막 시도 = max(기존, f) 를 적는다)
                idx, sites = self._sites.select(f, boxes, score, self.fbk, px, py)
            ch = [(failed[j], s_) for j, s_ in zip(idx, sites)]
        elif self.fbsel == 'randf':   # E14: 프레임별 시드. 기억이 없어 워커 순서·스레드와 무관하게 같은 ROI 를 고른다
            cand0 = [j for j in range(len(failed)) if not _fb_edge(boxes[j])]
            order = [cand0[j] for j in np.random.default_rng([20261216, int(f)]).permutation(len(cand0))]
            order = _fb_randf_ordered(order, boxes, self.fbk, self.fbextra)
            ch = [(failed[j], None) for j in order]
        else:
            cand0 = [j for j in range(len(failed)) if not _fb_edge(boxes[j])]
            with self._fb_lock:
                order = [cand0[j] for j in self._fb_rng.permutation(len(cand0))]
            ch = [(failed[j], None) for j in order[:self.fbk]]
        par = self.rsplit == 2 and len(ch) > 1 and not self.fbasync  # 고른 순서의 홀수 번째(0, 2, ..)는 보조 스레드, 짝수 번째는 워커
        if f is not None:
            t_sel, wname, pos = _pc(), threading.current_thread().name, {i: j for j, i in enumerate(failed)}
            with self._fb_lock:
                st = self.fb_stats
                st['frames'] += 1
                st['fail_roi'] += len(failed)
                st['tries'] += len(ch)
                st['motion_pred'] += int(bool(pred))
                for n_, (i, s_) in enumerate(ch):
                    self.fb_sel_log.append(dict(k=f, job=int(getattr(self._tl, 'fb_job', 0)), pick=n_, site=None if s_ is None else int(s_), box=[int(v) for v in boxes[pos[i]]], t=t_sel, w=wname, th='fbasync' if self.fbasync else 'a' if (par and n_ % 2 == 0) else 'w'))
        if self.fbasync and f is not None:
            fb_job = int(getattr(self._tl, 'fb_job', 0))
            for n_, (i, _site) in enumerate(ch):
                self._fb_async_enqueue(self._fb_async_prepare(gray, items[i], int(f), getattr(self._tl, 'fb_tcap', None), [fb_job, n_]))
            return
        if self.prof:
            self._acc('fb_sel', ts_sel)
            rec = self._tl.rec
            rec['n_fb_fail'], rec['n_fb_try'] = len(failed), len(ch)
            if par:
                s_sub = _stamp()
                wait_odd = self._aux().submit(self._fb_many_prof, gray, [items[i] for i, _ in ch[0::2]], f, 'a')
                t = _stamp()
                even, wrec, _w0, _w1 = self._fb_many_prof(gray, [items[i] for i, _ in ch[1::2]], f, 'w')
                self._acc('fb_w', t)
                t = _stamp()
                odd, arec, a0, a1 = wait_odd()
                self._acc('fb_wait', t)
                rec['fb_a'] = (a1[0] - a0[0], a1[1] - a0[1])
                rec['fb_lat'] = (a0[0] - s_sub[0], 0.0)
                rec.setdefault('fbcalls', []).extend([(0,) + c for c in wrec] + [(1,) + c for c in arec])
                outs = [None] * len(ch)
                outs[0::2], outs[1::2] = odd, even
            else:
                t = _stamp()
                outs, wrec, _w0, _w1 = self._fb_many_prof(gray, [items[i] for i, _ in ch], f, 'w')
                self._acc('fb_w', t)
                rec.setdefault('fbcalls', []).extend([(0,) + c for c in wrec])
        elif par:
            wait_odd = self._aux().submit(self._fb_many, gray, [items[i] for i, _ in ch[0::2]], f, 'a')
            even = self._fb_many(gray, [items[i] for i, _ in ch[1::2]], f, 'w')
            odd = wait_odd()
            outs = [None] * len(ch)
            outs[0::2], outs[1::2] = odd, even
        else:
            outs = self._fb_many(gray, [items[i] for i, _ in ch], f, 'w')
        fbc = self.fbc and f is not None   # E14 14d: ·c 용 따로 돌려주기. 워밍업(f 없음)은 예전처럼 합친다
        outl = []
        for (i, s_), out in zip(ch, outs):
            for key, c_ in out.items():
                if fbc:
                    x0, y0 = items[i][3], items[i][4]
                    outl.append(dict(k=int(f), roi=[int(x0), int(y0), int(x0 + items[i][0].shape[1]), int(y0 + items[i][0].shape[0])], fmt=key[0], text=key[1],
                                     c=None if c_ is None else [round(float(c_[0]), 1), round(float(c_[1]), 1)]))
                else:
                    found_roi[key] = c_
            if out and s_ is not None:
                with self._fb_lock:
                    self._sites.mark_read(s_)  # 대체 해독이 읽은 자리는 다시 고르지 않는다
        if fbc:
            self._tl.fb_out = outl

    def take_fb(self):
        """fbc=1: 이 스레드의 직전 __call__ 이 대체 해독으로 받아들인 원 출력 [dict(k, roi, fmt, text, c)] 을 돌려주고 비운다(합치지 않은 것). 워커가 해독 직후 부른다."""
        o = getattr(self._tl, 'fb_out', None) or []
        self._tl.fb_out = []
        return o

    def _fb_async_prepare(self, gray, item, f, tcap, seq):
        g0, _orient, _chains, ox, oy = item
        h, w = g0.shape
        roi = (int(ox), int(oy), int(ox + w), int(oy + h))
        orient = self._orient(gray[roi[1]:roi[3], roi[0]:roi[2]])
        crop, info = self._G.prep_roi(gray, roi, orient)
        ang = self._G.tilt_deg(crop)
        M = None
        if 0.3 <= abs(ang) <= 25:
            crop, M = self._G.rotate(crop, ang)
        return dict(k=f, seq=seq, roi=list(roi), crop=crop.copy(), info=info, M=None if M is None else M.copy(),
                    tcap=tcap, enqueued=_pc())

    def _fb_async_enqueue(self, req):
        while True:
            try:
                self._fb_async_q.put_nowait(req)
                with self._fb_lock:
                    self.fb_stats['fb_async_qmax'] = max(self.fb_stats['fb_async_qmax'], self._fb_async_q.qsize())
                return
            except queue.Full:
                try:
                    old = self._fb_async_q.get_nowait()
                except queue.Empty:
                    continue
                now = _pc()
                with self._fb_lock:
                    self.fb_stats['fb_drop'] += 1
                dropped = dict(k=old['k'], seq=old['seq'], roi=old['roi'], tcap=old['tcap'], enqueued=old['enqueued'],
                               started=None, done=now, service_s=0.0, dropped=True, error=None, outputs=[])
                if self.e17audit:
                    dropped['queue_put'] = now
                self._fb_async_done.put(dropped)

    def _fb_async_loop(self):
        while True:
            req = self._fb_async_q.get()
            if req is None:
                return
            started, outs, error = _pc(), [], None
            try:
                g = self._pre(req['crop'], ['up4', 'clahe'])
                res = self._decode_one(g, None)
                for (fmt, text), ctr in res.items():
                    c = None if ctr is None else self._G.to_frame(req['info'], req['M'], (ctr[0] / 4.0, ctr[1] / 4.0))
                    outs.append(dict(k=req['k'], seq=req['seq'], roi=req['roi'], fmt=fmt, text=text,
                                     c=None if c is None else [round(float(c[0]), 1), round(float(c[1]), 1)]))
            except BaseException as e:
                error = repr(e)
            done = _pc()
            with self._fb_lock:
                self.fb_stats['fb_async_done'] += 1
                self.fb_stats['fb_async_errors'] += int(error is not None)
                self.fb_stats['fb_async_service_s'] += done - started
                self.fb_stats['accepted'] += len(outs)
                for o in outs:
                    self.fb_obs.append(dict(k=o['k'], seq=o['seq'], roi=o['roi'], text=o['text'], c=o['c'],
                                            arm=self._fb_arm_name, th='fbasync', t=done))
            done_row = dict(k=req['k'], seq=req['seq'], roi=req['roi'], tcap=req['tcap'], enqueued=req['enqueued'],
                            started=started, done=done, service_s=done - started, dropped=False, error=error, outputs=outs)
            if self.e17audit:
                done_row['queue_put'] = _pc()
            self._fb_async_done.put(done_row)

    def take_fb_async(self):
        out = []
        while True:
            try:
                out.append(self._fb_async_done.get_nowait())
            except queue.Empty:
                return out

    def fb_async_close(self):
        threads = getattr(self, '_fb_async_threads', None)
        q = getattr(self, '_fb_async_q', None)
        if threads and q is not None:
            for _ in threads:
                q.put(None)
            for th in threads:
                th.join()
            self._fb_async_threads = []
            self._fb_async_q = None

    def _t3(self):
        """E14 14d: 스레드마다 T3 리더 하나(리더가 마지막 시도 사유·누적 시간을 자기 안에 적어서 스레드끼리 나누지 않는다). 동결 모듈 tech_t3_deblur."""
        r = getattr(self._tl, 't3', None)
        if r is None:
            from tech_t3_deblur import T3Reader
            r = self._tl.t3 = T3Reader()
        return r

    def _fb_many_prof(self, gray, its, f, th):
        """prof 전용: _fb_many 를 그대로 부르고 (결과, 이 스레드의 호출 기록 [(w, h, 준비, ×4, CLAHE, zxing, 위치 변환, 읽은 수)], 시작 시각, 끝 시각)을 돌려준다. 보조 스레드도 이 함수로 부른다."""
        self._tl.fbrec = []
        s0 = _stamp()
        r = self._fb_many(gray, its, f, th)
        s1 = _stamp()
        fr, self._tl.fbrec = self._tl.fbrec, None
        return r, fr, s0, s1

    def _fb_many(self, gray, its, f, th):
        res = []
        for it in its:
            out = self._fb_one(gray, it)
            res.append(out)
            if f is not None and out:
                g0, _, _, ox, oy = it
                t_ = _pc()
                with self._fb_lock:
                    self.fb_stats['accepted'] += len(out)
                    for (_fmt, text), c_ in out.items():
                        self.fb_obs.append(dict(k=f, roi=[int(ox), int(oy), int(ox + g0.shape[1]), int(oy + g0.shape[0])], text=text, c=None if c_ is None else [round(float(c_[0]), 1), round(float(c_[1]), 1)],
                                                arm=self._fb_arm_name, th=th, t=t_))
        return res

    @_nvtx('E15.fb_zr')
    def _fb_one(self, gray, item):
        """ROI 하나의 대체 해독 -> {(형식, 텍스트): 프레임 좌표 중심 또는 None}. 순수 함수(공유 상태를 건드리지 않아 두 스레드에서 같이 불러도 된다)."""
        g0, orient, chains, ox, oy = item
        if self.fb == 'z':
            return self._decode_region((g0, orient, [['up4', 'clahe']], ox, oy))
        h, w = g0.shape
        x1, y1, x2, y2 = int(ox), int(oy), int(ox + w), int(oy + h)
        if self.fb == 't3':   # E14 14d: 14c 오프라인 TechPipeline._fallback(t3) 과 같은 호출(보드 tech_b_lib.run_real 경로: 여백 확장 crop, 방향은 리더가 정함)
            import tech_b_lib as TB
            res, _o = TB.run_real(self._t3(), gray, (x1, y1, x2, y2), nd9=self)
            out = {}
            for _fmt, text, c_ in res:
                out.setdefault((TB.tc.FMT, text), c_)
            return out
        if self.prof and getattr(self._tl, 'fbrec', None) is not None:   # E15 15a: 같은 계산(같은 순서, 같은 인자)에 시각만 더한 짝. 준비 → ×4 → CLAHE → zxing → 위치 변환
            q0 = _stamp()
            o = self._orient(gray[y1:y2, x1:x2])
            c, info = self._G.prep_roi(gray, (x1, y1, x2, y2), o)
            ang = self._G.tilt_deg(c)
            M = None
            if 0.3 <= abs(ang) <= 25:
                c, M = self._G.rotate(c, ang)
            q1 = _stamp()
            g1 = self._pre(c, ['up4'])
            q2 = _stamp()
            g2 = self._pre(g1, ['clahe'])
            q3 = _stamp()
            res = self._decode_one(g2, None)
            q4 = _stamp()
            outp = {k: (None if ctr is None else self._G.to_frame(info, M, (ctr[0] / 4.0, ctr[1] / 4.0))) for k, ctr in res.items()}
            q5 = _stamp()
            d = lambda a, b: (b[0] - a[0], b[1] - a[1])
            self._tl.fbrec.append((w, h) + d(q0, q1) + d(q1, q2) + d(q2, q3) + d(q3, q4) + d(q4, q5) + (len(res),))
            return outp
        o = self._orient(gray[y1:y2, x1:x2])
        c, info = self._G.prep_roi(gray, (x1, y1, x2, y2), o)  # 여백 확장 + 방향 맞춤
        ang = self._G.tilt_deg(c)
        M = None
        if 0.3 <= abs(ang) <= 25:
            c, M = self._G.rotate(c, ang)
        res = self._decode_one(self._pre(c, ['up4', 'clahe']), None)
        return {k: (None if ctr is None else self._G.to_frame(info, M, (ctr[0] / 4.0, ctr[1] / 4.0))) for k, ctr in res.items()}

    @_nvtx('E15.decode_batch')
    def _run(self, regions, kind=None):
        """kind: E9 prof 기록용 꼬리표(0 = 타일, 1 = ROI). 해독에는 쓰지 않는다."""
        with self._lock:
            self.stats['regions'] += len(regions)  # hybrid 에서는 프레임당 두 번 불리므로 영역 수만 누적한다
        if self.prof:
            self._tl.kind = kind
        results = list(self.pool.map(self._decode_region, regions)) if self.pool and len(regions) > 1 else [self._decode_region(r) for r in regions]
        found = {}
        for r in results:
            found.update(r)
        return found
