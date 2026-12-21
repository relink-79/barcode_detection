#!/usr/bin/env python3
"""E13 13c·13d 오프라인: 영상 전체(4,337프레임)를 한 스레드로 호출(프레임 버림 없음). 계획서 plans/E13_gallo_structure_decode_20261216.md 13c·13d

  runs   [--only A,B] [--force]     13d 안을 차례로 돈다(계획서 순서). results/e13/offline/<안>.json  (단계 0 은 run_queue_e13.sh 가 안마다 앞에서 확인한다)
  crop   13c: YOLO crop 단위(E0 캐시). 단계 0 필요       -> results/e13/crop.json, crop.md
  report 13d 보고(관문 가나나2다라, 위치 확인)         -> results/e13/offline.md  (이 부분은 별도 파일 e13_report.py)

안 이름: R0 R0m R0c R0b = nd9 + dsc=0 (기준선, 대체 해독 없음). Z<k> = 실패 ROI 위쪽 k개에 zxing up4,clahe. Zr<k> = 같은 k개에 여백 확장 + 기울기 보정 후 zxing up4,clahe.
G1_<k> = 같은 k개에 Gallo G1(동결본, τ_k). G2_4 = G2(τ_4). Zall = 모든 실패 ROI 에 Z. G1all = 모든 실패 ROI 에 G1(τ_4).
사후 안(계획서 10-5~10-9절): Zlru_<k> Zrlru_<k> G1lru_<k> = 같은 해독을 S_lru 고르기(exp/e13_lru.py)로. Zrand_<k> Zrrand_<k> G1rand_<k> = S_rand 고르기(시드 20261216, 13e 후보 뒤 대조용).
S_lru 는 프레임 f 의 누적 이동량이 필요하다: results/e13/motion_full.npz (exp/e13_motion.py compute 로 미리 계산, 해독 시간에 넣지 않음).
순위 = 실패 ROI(skipcov 뒤 ROI 중 B0 zxing 이 아무것도 못 읽은 것)를 바코드다운 점수(roi_sets.bar_score) 내림차순으로 줄 세운 것(동점은 ROI 기록 순서).
동결값은 results/e13/freeze.json (gallo.py sha256, 구조, 프로필·σ 방식(variant), τ_k). 정답·목록·약한 라벨은 해독 경로에 쓰지 않는다.
nd.py 는 고치지 않는다(sha256 8422eb30…).
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from nd import NDPipeline  # noqa: E402
import recall  # noqa: E402
import e12_offline as E12  # noqa: E402
from e11_offline import frames, norm, R0S, J  # noqa: E402
import roi_sets as RS  # noqa: E402
from gallo import Gallo  # noqa: E402

OUT = ROOT / 'results/e13'
NFR = 4337
SPEC = R0S + ';dsc=0'
FMT = 'Code 128'
ORDER = ['R0', 'Z1', 'Z2', 'Z4', 'Zr1', 'Zr2', 'Zr4', 'R0m', 'G1_1', 'G1_2', 'G1_4', 'G2_4', 'Zall', 'G1all', 'R0c',
         'Zlru_1', 'Zlru_2', 'Zlru_4', 'Zrlru_1', 'Zrlru_2', 'Zrlru_4', 'G1lru_1', 'G1lru_2', 'G1lru_4', 'R0b']   # G1·G1lru 는 13b 시간 관문을 지난 k=1,2 만(ARMS 로 고른다). 기준선: Z·Zr = R0·R0m, G·all = R0m·R0c, 사후 = R0c·R0b (계획 10-10)
NDSHA = '8422eb30593694b481177fc9260f23c557c129f7d89a1196da3364f0bb2493d3'          # 13d 때 nd.py (옛)
NDSHA_E14 = '26b68bfd65ae3097760c48cf2833666b868220f715079648158314c4f132f221'      # E14 8-10절: fbsel=randf(프레임별 시드)를 더한 nd.py. 기본값 동일성은 results/e14/identity_randf.md
NDSHA_13E = '743c767e373719c0e4093d6eebafbf09536f25a7e24dfe4867b3caba9dbc356c'      # 13e 에서 fb 옵션을 더한 nd.py (기본값 동일성 통과, results/e13/identity_13e.md). 규칙 밖 탐색(R0d, Zrrand_4)은 이 nd.py 로 돈다


def arm_def(arm):
    """안 이름 -> (mode, k, sel)  mode: None | z | zr | g1 | g2,  k: 정수 또는 None(모든 실패 ROI),  sel: rank | lru | rand"""
    import re
    mt = re.fullmatch(r'(Z|Zr|G1)(lru|randf|rand)_(\d+)', arm)
    if mt:
        return {'Z': 'z', 'Zr': 'zr', 'G1': 'g1'}[mt.group(1)], int(mt.group(3)), mt.group(2)
    m, k = _arm_def_rank(arm)
    return m, k, 'rank'


def _arm_def_rank(arm):
    if arm in ('R0', 'R0m', 'R0c', 'R0b', 'R0d'):
        return None, 0
    if arm == 'Zall':
        return 'z', None
    if arm == 'G1all':
        return 'g1', None
    if arm.startswith('Zr'):
        return 'zr', int(arm[2:])
    if arm.startswith('Z'):
        return 'z', int(arm[1:])
    if arm.startswith('G1_'):
        return 'g1', int(arm[3:])
    if arm.startswith('G2_'):
        return 'g2', int(arm[3:])
    raise ValueError(arm)


def freeze():
    p = OUT / 'freeze.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


class FbPipeline(NDPipeline):
    """nd9(B0) 경로. ROI 해독이 끝난 뒤 실패 ROI(아무것도 못 읽은 것) 중 순위 위쪽 k개를 대체 해독으로 다시 읽는다. 한 스레드 오프라인 전용."""

    def __init__(self, spec, W, H, mode, k, fz=None, tau=None, sel='rank', kmap=None):
        super().__init__(spec, W, H)
        assert self.hybrid and not self.fpar and not self.prof and self.par <= 1 and self.hw == 'cpu' and self.zh is None and self.rotmode == 'try'
        self.mode, self.k, self.sel = mode, k, sel
        self.kmap = kmap        # 호출 번호(워밍업 뒤 0부터) -> 영상 프레임 번호(부분 집합 안 때문에)
        self.sel_log = []       # 고른 ROI: [프레임, x1, y1, x2, y2] (사후 안 비교용)
        if sel == 'lru':
            import e13_lru
            import e13_motion
            self.sites = e13_lru.LruSites()
            self.px, self.py = e13_motion.load()
        elif sel == 'rand':
            self.rng = np.random.default_rng(20261216)
        # sel == 'randf'(E14 8-10절): 프레임별 시드라 상태가 없다
        self.fz, self.tau = fz, tau
        self._gray = None
        self.fk = -3            # 워밍업 3번이 지나면 0 (run_arm 이 첫 프레임을 3번 먼저 부른다)
        self.log = []           # 대체 해독이 낸 출력: dict(k, roi, text, c, gap)
        self.n_fail = self.n_try = self.n_acc = 0
        self.G = Gallo() if mode in ('g1', 'g2') else None
        if self.G is not None:
            assert fz is not None and tau is not None, 'freeze.json 과 τ 가 필요하다'
            self.cascade = fz.get('variant') == 'cascade'

    def __call__(self, frame):
        out = super().__call__(frame)
        self.fk += 1
        return out

    def cur_k(self):
        """지금 처리 중인 프레임의 영상 번호. 워밍업(fk<0)이면 -1"""
        if self.fk < 0:
            return -1
        return self.fk if self.kmap is None else self.kmap[self.fk]

    def _rois_cpu(self, gray):
        self._gray = gray      # Z·G 안이 프레임 회색조(여백 확장용)를 쓴다. 새 계산 없음
        return super()._rois_cpu(gray)

    def _run(self, regions, kind=None):
        if kind != 1 or self.mode is None:
            return super()._run(regions, kind)
        with self._lock:
            self.stats['regions'] += len(regions)
        results = [self._decode_region(r) for r in regions]
        found = {}
        for r in results:
            found.update(r)
        failed = [i for i, r in enumerate(results) if not r]
        self.n_fail += len(failed)
        if failed:
            for i, site in self._choose(regions, failed):
                self.n_try += 1
                out = self._fallback(regions[i])
                for key, c in out.items():
                    found[key] = c
                if site is not None and out:
                    self.sites.mark_read(site)      # 대체 해독이 읽은 자리는 다시 고르지 않는다(10-6절)
        return found

    def _choose(self, regions, failed):
        """실패 ROI 중 대체 해독할 것: [(regions 번호, 자리 번호 또는 None)]. 워밍업(fk<0)에서는 순위 규칙(자리 기억·무작위 상태를 건드리지 않음)"""
        f = self.cur_k()
        boxes = [[regions[i][3], regions[i][4], regions[i][3] + regions[i][0].shape[1], regions[i][4] + regions[i][0].shape[0]] for i in failed]
        if self.sel == 'rank' or f < 0:
            order = sorted(failed, key=lambda i: (-RS.bar_score(regions[i][0]), i))
            ch = [(i, None) for i in (order if self.k is None else order[:self.k])]
        elif self.sel == 'lru':
            score = [RS.bar_score(regions[i][0]) for i in failed]
            idx, sites = self.sites.select(f, boxes, score, self.k, self.px[f], self.py[f])
            ch = [(failed[j], s_) for j, s_ in zip(idx, sites)]
        else:   # rand: 테두리에 안 닿은 실패 ROI 에서 프레임마다 permutation 한 번(모의와 같은 호출 순서). randf: 같은 후보에서 프레임별 시드 default_rng([20261216, f])(E14 8-10절)
            import e13_lru
            cand0 = [j for j in range(len(failed)) if not e13_lru.is_edge(boxes[j])]
            rng = np.random.default_rng([20261216, int(f)]) if self.sel == 'randf' else self.rng
            order = [cand0[j] for j in rng.permutation(len(cand0))]
            ch = [(failed[j], None) for j in (order if self.k is None else order[:self.k])]
        if f >= 0 and self.sel != 'rank':
            for i, _ in ch:
                self.sel_log.append([f, int(regions[i][3]), int(regions[i][4]), int(regions[i][3] + regions[i][0].shape[1]), int(regions[i][4] + regions[i][0].shape[0])])
        return ch

    def _fallback(self, item):
        g0, orient, chains, ox, oy = item
        h, w = g0.shape
        roi = (int(ox), int(oy), int(ox + w), int(oy + h))
        out, gap = {}, None
        if self.mode == 'z':
            out = self._decode_region((g0, orient, [['up4', 'clahe']], ox, oy))
        elif self.mode == 'zr':
            out = self._zr(roi)
        else:
            o = self._orient(g0)
            tau = self.tau
            acc = (lambda r: bool(r['ck']) and r['gap'] >= tau) if self.cascade else None
            r = self.G.decode_roi(self._gray, roi, o, accept=acc, g2=(self.mode == 'g2'))
            if self.mode == 'g2':
                r2 = r.get('g2')
                if r['attempted'] and r2 and r2['checksum_ok'] and r2['gap'] >= tau:
                    out, gap = {(FMT, r2['text']): r.get('center')}, r2['gap']
            elif r['attempted'] and r['checksum_ok'] and r['gap'] >= tau:
                out, gap = {(FMT, r['text']): r.get('center')}, r['gap']
        for (f, t), c in out.items():
            self.n_acc += 1
            if self.fk >= 0:
                self.log.append(dict(k=self.cur_k(), roi=list(roi), text=t, c=None if c is None else [round(float(c[0]), 1), round(float(c[1]), 1)], gap=gap))
        return out

    def _zr(self, roi):
        """Gallo 와 같은 crop 준비(여백 확장 + 방향 + 기울기 보정) 뒤 zxing up4,clahe"""
        x1, y1, x2, y2 = roi
        o = self._orient(self._gray[y1:y2, x1:x2])
        c, info = Gallo.prep_roi(self._gray, roi, o)
        ang = Gallo.tilt_deg(c)
        M = None
        if abs(ang) <= 25 and abs(ang) >= 0.3:
            c, M = Gallo.rotate(c, ang)
        res = self._decode_one(self._pre(c, ['up4', 'clahe']), None)
        return {k: (None if ctr is None else Gallo.to_frame(info, M, (ctr[0] / 4.0 - 0.0, ctr[1] / 4.0))) for k, ctr in res.items()}


_LAST = {}


_RANGES = [(0, NFR)]


def make(arm):
    mode, k, sel = arm_def(arm)
    fz = freeze()
    tau = None
    if mode in ('g1', 'g2'):
        kk = 4 if k is None or mode == 'g2' else k
        tau = fz['tau'][str(kk)]
    kmap = [s0 + i for s0, n in _RANGES for i in range(n)]
    p = FbPipeline(SPEC, 1920, 1080, mode, k, fz, tau, sel, kmap)
    _LAST['pipe'] = p
    return p, None


def subset_ranges():
    """G1·all 이 60분을 넘을 때만 쓰는 부분 집합(계획서 13d): 목표 10권 위치가 있는 프레임 ±5 + 무작위 500프레임(시드 고정). 정답으로 고른 집합이라 '참고 상한'이다."""
    tracks = RS.load_tracks()
    ks = set()
    for t in tracks:
        if t['label'] in RS.TARGET10:
            for k in t['dets']:
                ks.update(range(max(0, k - 5), min(NFR, k + 6)))
    rng = np.random.default_rng(20261219)
    ks.update(int(x) for x in rng.choice(NFR, size=500, replace=False))
    ks = sorted(ks)
    rs, s, n = [], ks[0], 1
    for a, b in zip(ks, ks[1:]):
        if b == a + 1:
            n += 1
        else:
            rs.append((s, n))
            s, n = b, 1
    rs.append((s, n))
    return rs


def cmd_runs(a):
    od = OUT / 'offline'
    od.mkdir(parents=True, exist_ok=True)
    E12.build = make
    sha = hashlib.sha256((HERE / 'nd.py').read_bytes()).hexdigest()
    assert sha in (NDSHA, NDSHA_13E, NDSHA_E14), f'nd.py 가 바뀌었다: {sha}'
    for arm in (a.only.split(',') if a.only else ORDER):
        fn = od / f'{arm}.json'
        if fn.exists() and not a.force:
            print(f'건너뜀(이미 있음): {arm}')
            continue
        ranges = subset_ranges() if (arm in ('Zall', 'G1all') and a.subset) else [(0, NFR)]
        global _RANGES
        _RANGES = ranges
        print(f'### {arm} {"부분 집합 " + str(sum(n for _, n in ranges)) + "프레임" if ranges != [(0, NFR)] else ""}', flush=True)
        r = E12.run_arm(arm, ranges)
        p = _LAST['pipe']
        sc = recall.score(r['texts'])
        shelves = sorted(t for t in r['texts'] if recall.SHELF.fullmatch(t))
        nf = len(r['ms'])
        res = dict(name=arm, mode=arm_def(arm)[0], k=arm_def(arm)[1], sel=arm_def(arm)[2], spec=SPEC, frames=nf, subset=ranges if ranges != [(0, NFR)] else None, tp=sc['tp'], other=sc['other'], false=sc['false'],
                   missed=sc['missed'], texts=sorted(r['texts']), labels=shelves, dec_mean=float(np.mean(r['ms'])), dec_p50=float(np.percentile(r['ms'], 50)),
                   dec_p95=float(np.percentile(r['ms'], 95)), frames_by_text=dict(r['by_text']), fp_frames=r['fp_frames'], first_frame=r['first'], n_other_format=r['n_other_format'],
                   proc_cpu_ratio=r['proc_cpu_ratio'], elapsed_s=round(r['elapsed']), t_start=r['t_start'], t_end=r['t_end'], nd_sha256=sha,
                   fail_roi_per_frame=p.n_fail / max(nf, 1), try_per_frame=p.n_try / max(nf, 1), accepted=p.n_acc, fb_log=p.log, sel_log=p.sel_log, new_sites=(p.sites.new_sites if p.sel == 'lru' else None), freeze=p.fz, tau=p.tau,
                   gallo_sha256=hashlib.sha256((HERE / 'gallo.py').read_bytes()).hexdigest())
        fn.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
        np.save(od / f'{arm}_frame_ms.npy', np.array(r['ms'], dtype=np.float32))
        print(f'  {arm}: 정답 책 {sc["tp"]}/301 목록 밖 {sc["false"]} 라벨 {len(shelves)} dec 평균 {res["dec_mean"]:.1f} P95 {res["dec_p95"]:.1f} ms | 실패 ROI/프레임 {res["fail_roi_per_frame"]:.1f} 시도/프레임 {res["try_per_frame"]:.2f} 대체 출력 {p.n_acc} ({res["elapsed_s"]} s)', flush=True)
        if arm == 'R0d':   # 새 nd.py 로 돈 기준선: 13d 의 R0b 와 출력이 같아야 한다(시간은 드리프트로 따로 적는다)
            b = J(od / 'R0b.json')
            same = set(res['texts']) == set(b['texts']) and res['tp'] == b['tp'] and res['frames_by_text'] == b['frames_by_text']
            print(f'  R0d = R0b (문자열 집합·프레임 수 전부): {same}', flush=True)
        if arm == 'R0':   # 회귀 확인: E12 R0 과 같아야 한다
            b = J(ROOT / 'results/e12/offline/R0.json')
            same = set(res['texts']) == set(b['texts']) and res['tp'] == b['tp'] and sorted(res['missed']) == sorted(b['missed']) and res['frames_by_text'] == b['frames_by_text']
            print(f'  회귀 확인: R0 = E12 R0 (문자열 집합·프레임 수 전부): {same}', flush=True)
            if not same:
                print('  !!! 회귀 실패: 멈춘다', flush=True)
                sys.exit(6)


def zr_crop(nd9, gray, roi):
    """FbPipeline._zr 와 같은 처리(여백 확장 + 방향 + 기울기 보정 + zxing up4,clahe). 13c 에서 쓴다"""
    x1, y1, x2, y2 = roi
    o = nd9._orient(gray[y1:y2, x1:x2])
    c, info = Gallo.prep_roi(gray, roi, o)
    ang = Gallo.tilt_deg(c)
    M = None
    if 0.3 <= abs(ang) <= 25:
        c, M = Gallo.rotate(c, ang)
    return nd9._decode_one(nd9._pre(c, ['up4', 'clahe']), None)


def cmd_crop(a):
    """13c: YOLO crop 단위. E0 7변형 zxing 이 아무것도 못 읽은 crop 전부 + 읽은 crop 무작위 1,000개(시드 20261220). 같은 crop 준비로 G1(동결본)과 Zr 을 돌린다.
    crop = YOLO 상자 ±10 px (nd9 의 rm=10 과 같은 여백), 그 위에 Gallo 의 여백 확장(12모듈)·방향·기울기 보정이 들어간다"""
    fz = freeze()
    assert fz, 'freeze.json 이 없다'
    G = Gallo()
    nd9 = NDPipeline(SPEC, 1920, 1080)
    fr = RS.load_cache()
    tracks = RS.load_tracks()
    by = {}
    for t in tracks:
        for k, (b, di) in t['dets'].items():
            by[(k, di)] = t
    rng = np.random.default_rng(20261220)
    fail, ok_own = [], []
    for k in sorted(fr):
        for di, bx in enumerate(fr[k]['boxes']):
            if not bx['reads']:
                fail.append((k, di))
            elif any(RS.BOOK.fullmatch(t) for t, f, pl, nm in RS.own_reads(bx)):
                ok_own.append((k, di))
    pick = sorted(int(i) for i in rng.choice(len(ok_own), size=1000, replace=False))
    lim = a.limit or NFR
    sel = {(k, di): 'fail' for k, di in fail if k < lim}
    sel.update({ok_own[i]: 'ok' for i in pick if ok_own[i][0] < lim})
    need = defaultdict(list)
    for (k, di), kind in sel.items():
        need[k].append((di, kind))
    tau = {int(k): v for k, v in fz['tau'].items()}
    recs = []
    cap = cv2.VideoCapture(RS.VIDEO)
    t0 = time.time()
    for k in range(lim):
        ok, f = cap.read()
        assert ok
        if k not in need:
            continue
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        for di, kind in need[k]:
            b = fr[k]['boxes'][di]['b']
            roi = (max(0, int(b[0]) - 10), max(0, int(b[1]) - 10), min(1920, int(b[2]) + 10), min(1080, int(b[3]) + 10))
            o = nd9._orient(gray[roi[1]:roi[3], roi[0]:roi[2]])
            gres = {}
            for kq in (1, 2, 4):     # 폭포의 멈춤 기준이 τ 마다 다르므로 τ 마다 따로 돌린다
                cb = (lambda r, t=tau[kq]: bool(r['ck']) and r['gap'] >= t) if fz.get('variant') == 'cascade' else None
                tg = time.perf_counter()
                r = G.decode_roi(gray, roi, o, accept=cb)
                gres[kq] = dict(att=bool(r['attempted']), reason=r['reason'], text=r['text'], ck=bool(r['checksum_ok']), gap=r['gap'], ms=(time.perf_counter() - tg) * 1000)
            tz = time.perf_counter()
            zr = zr_crop(nd9, gray, roi)
            tz = (time.perf_counter() - tz) * 1000
            t = by.get((k, di))
            own = sorted({tx for tx, ff, pl, nm in RS.own_reads(fr[k]['boxes'][di]) if RS.BOOK.fullmatch(tx)})
            recs.append(dict(k=k, di=di, kind=kind, roi=list(roi), label=None if t is None else t['label'], conflict=bool(t and t['conflict']), e0=own,
                             g=gres, zr=sorted({tx for (ff, tx) in zr}), zr_ms=tz))
        if k % 1000 == 0:
            print(f'  k={k} {time.time() - t0:.0f}s ({len(recs)} crop)', flush=True)
    (OUT / 'crop.json').write_text(json.dumps(dict(recs=recs, tau=tau, freeze=fz, t_start=t0, t_end=time.time()), ensure_ascii=False), encoding='utf-8')
    F = [r for r in recs if r['kind'] == 'fail']
    O = [r for r in recs if r['kind'] == 'ok']
    GT = recall.GT

    def accg(r, k):
        g = r['g'][k]
        return bool(g['att'] and g['ck'] and g['gap'] >= tau[k])
    L = ['# E13 13c YOLO crop 단위 (오프라인, 한 스레드)', '',
         f'- 대상: E0 7변형 zxing 이 아무것도 못 읽은 crop {len(F)}개 + 읽은 crop(자기 읽기로 7자리 숫자가 읽힌 것) 무작위 {len(O)}개(시드 20261220). crop = YOLO 상자 ±10 px. 동결본 gallo.py sha256 {fz.get("gallo_sha256", "?")[:12]}…, variant {fz.get("variant")}.',
         '- G1 은 동결 τ_k 로 받아들임(체크섬 맞음 ∧ 상대 비용 차 ≥ τ_k). Zr = 같은 crop 준비 + zxing up4,clahe.', '', '## 실패 crop (E0 7변형이 못 읽음)', '',
         '| 해독 | 받아들인 crop | 약한 라벨과 같음 | 라벨과 다름 | 라벨 없음·충돌(확인 불가) | 목록 안 | 목록 밖 | 시도 안 함 |', '|---|---|---|---|---|---|---|---|']
    def row(name, fn):
        outs = [(r, fn(r)) for r in F]
        outs = [(r, t) for r, t in outs if t]
        same = sum(1 for r, t in outs if r['label'] == t)
        diff = sum(1 for r, t in outs if r['label'] is not None and r['label'] != t)
        unk = sum(1 for r, t in outs if r['label'] is None)
        inc = sum(1 for r, t in outs if t in GT or t in set(recall._GT['catalog_other']))
        return f'| {name} | {len(outs)} | {same} | {diff} | {unk} | {inc} | {len(outs) - inc} | ' + ('-' if not name.startswith('G1') else str(sum(1 for r in F if not r['g'][1]['att']))) + ' |'
    for k in (1, 2, 4):
        L.append(row(f'G1 τ_{k} = {tau[k]}', lambda r, k=k: r['g'][k]['text'] if accg(r, k) else None))
    L.append(row('Zr (up4,clahe)', lambda r: r['zr'][0] if r['zr'] else None))
    L += ['', '## 읽은 crop (오독 확인)', '', '| 해독 | 받아들인 crop | E0 가 읽은 번호와 같음 | 다름(오독) |', '|---|---|---|---|']
    for k in (1, 2, 4):
        outs = [(r, r['g'][k]['text']) for r in O if accg(r, k)]
        L.append(f'| G1 τ_{k} | {len(outs)} | {sum(1 for r, t in outs if t in r["e0"])} | {sum(1 for r, t in outs if t not in r["e0"])} |')
    outs = [(r, r['zr'][0]) for r in O if r['zr']]
    L.append(f'| Zr | {len(outs)} | {sum(1 for r, t in outs if t in r["e0"])} | {sum(1 for r, t in outs if t not in r["e0"])} |')
    L += ['', '## 시도 안 함 사유 (G1, 실패 crop)', '', str(dict(Counter(r['g'][1]['reason'] for r in F if not r['g'][1]['att']))), '',
          '## 시간 (crop 하나당, 한 스레드; 전체 crop = 실패 + 읽은 crop)', '', '| 해독 | 평균 ms | P95 ms |', '|---|---|---|'] + [
        f'| G1 폭포 τ_{kq} | {np.mean([r["g"][kq]["ms"] for r in recs]):.1f} | {np.percentile([r["g"][kq]["ms"] for r in recs], 95):.1f} |' for kq in (1, 2, 4)] + [
        f'| Zr | {np.mean([r["zr_ms"] for r in recs]):.1f} | {np.percentile([r["zr_ms"] for r in recs], 95):.1f} |', '', f'걸린 시간 {time.time() - t0:.0f} s', '']
    # 놓친 14권 중 crop 단위로 읽힌 책
    miss14 = RS.TARGET10 + RS.C1
    L += ['## 놓친 14권 (목표 10권 + C1 4권) 중 crop 단위로 읽힌 책 (실패 crop 에서)', '', '| 책 | 라벨 트랙 crop 수(실패 crop 중) | G1 τ_1 이 읽음 | G1 τ_2 가 읽음 | G1 τ_4 가 읽음 | Zr 이 읽음 |', '|---|---|---|---|---|---|']
    for b in miss14:
        rs = [r for r in F if r['label'] == b]
        gg = {kq: sum(1 for r in rs if accg(r, kq) and r['g'][kq]['text'] == b) for kq in (1, 2, 4)}
        zz = sum(1 for r in rs if b in r['zr'])
        L.append(f'| {b} ({"목표" if b in RS.TARGET10 else "C1"}) | {len(rs)} | {gg[1]} | {gg[2]} | {gg[4]} | {zz} |')
    (OUT / 'crop.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


def cmd_est(a):
    """Zall·G1all 을 영상 전체로 돌리면 몇 분 걸릴지 추정한다(계획 13d, 10-10): 영상 가운데 150프레임(2000~2149)을 이 안으로 돌려 프레임당 평균 ms × 4,337. 결과는 저장하지 않고 마지막 줄에 분(정수)만 찍는다"""
    E12.build = make
    global _RANGES
    _RANGES = [(2000, 150)]
    r = E12.run_arm(a.arm, _RANGES, log=False)
    ms = float(np.mean(r['ms']))
    est = ms * NFR / 60000.0
    print(f'{a.arm} 추정: 프레임당 평균 {ms:.1f} ms (150프레임 파일럿) -> 영상 전체 약 {est:.1f} 분 (한도 60분)', flush=True)
    (OUT / f'est_{a.arm}.json').write_text(json.dumps(dict(arm=a.arm, pilot_frames=[2000, 2149], mean_ms=ms, est_min=est)), encoding='utf-8')
    print(int(est + 0.999), flush=True)


def cmd_check(a):
    """한 안의 실험 외 CPU(others_user)를 본다. 0.5 코어를 넘으면 오염이라 exit 9. run_queue_e13.sh 가 부른다"""
    from e11_offline import others_for, OTH_MAX
    x = J(OUT / 'offline' / f'{a.arm}.json')
    c = others_for(x)
    print(json.dumps(dict(arm=a.arm, others_user=None if c is None else round(c[0], 3), others_proc=None if c is None else round(c[1], 3), others_sys=None if c is None else round(c[2], 3),
                          n=None if c is None else c[3], dec_mean=round(x['dec_mean'], 2), tp=x['tp'], false=x['false'], contaminated=bool(c is not None and c[0] > OTH_MAX))), flush=True)
    sys.exit(9 if (c is not None and c[0] > OTH_MAX) else (10 if c is None else 0))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('runs')
    r.add_argument('--only')
    r.add_argument('--force', action='store_true')
    r.add_argument('--subset', action='store_true', help='Zall·G1all 을 부분 집합으로(추정이 60분을 넘을 때)')
    cr = sp.add_parser('crop')
    cr.add_argument('--limit', type=int, default=None, help='스모크용: 앞 N프레임만')
    es = sp.add_parser('est')
    es.add_argument('arm')
    c = sp.add_parser('check')
    c.add_argument('arm')
    a = ap.parse_args()
    {'runs': cmd_runs, 'crop': cmd_crop, 'check': cmd_check, 'est': cmd_est}[a.cmd](a)
