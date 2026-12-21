#!/usr/bin/env python3
"""E14 14c 오프라인: 영상 전체(4,337프레임)를 한 스레드로 호출(프레임 버림 없음). 계획서 plans/E14_technique_bench_20261217.md 14c, 8-10~8-12절.
E13 13d 와 같은 틀(e13_offline.FbPipeline 을 고치지 않고 상속)이고, 실패 ROI 를 다시 읽는 해독만 바꾼다.

  runs  [--only A,B] [--force] [--smoke]   안을 차례로 돈다(8-12절 순서). results/e14/offline/<안>.json. 단계 0 은 run_queue_e14c.sh 가 안마다 앞에서 확인한다.
                                            --smoke: 80프레임(k 1370~1409, 3300~3339)으로 배관만 확인한다. results/e14/offline_smoke/ 에 쓴다(측정 아님)
  check <안>                               그 안의 실험 외 CPU(others_user) 오염 판정(0.5 코어 초과면 exit 9, 기록 없으면 exit 10)

안 이름 (8-12절): R0 R0m R0n R0b = 기준선(nd9 + dsc=0, 대체 해독 없음).
  Zrrandf_<k>  대조군 Zr(여백 확장 + 소각도 + zxing up4,clahe)을 randf 로 고른 k개에
  T1randf_<k> T2randf_<k> T3randf_<k> T4randf_<k>  기법(보드 tech_b_lib.run_real 경로: 입력 crop = 여백 확장 crop, 방향은 리더가 정함)을 같은 randf 선택 k개에
  Zrrand_2     E13 비교 안(fbsel=rand, E13 코드 그대로의 선택)
  B2randf_<k>  참고: 같은 randf 선택 k개를 Dynamsoft 로 다시 읽기(E12 어댑터, ROI 의 전처리 사슬 이미지를 그대로 준다). 키는 환경변수 DYNAMSOFT_LICENSE_KEY 로만 받는다
고르기: randf = 테두리에 안 닿은 실패 ROI 를 프레임별 시드 default_rng([20261216, f])로 섞어 앞 k개(nd.py 의 fbsel=randf 와 같은 규칙). rand = E13 의 한 rng 를 처리 순서대로 쓰는 고르기.
·c(2프레임 합의)는 이 실행의 후처리라 여기서는 하지 않는다(e14_report.py). 이 실행은 대체 해독의 모든 출력(fb_log)과 정상 경로 출력 문자열(normal_texts)을 저장한다.
정답·목록·약한 라벨은 해독 경로에 쓰지 않는다. nd.py sha256 26b68bfd…(E14 8-10절), 고치지 않는다.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from nd import NDPipeline  # noqa: E402
import recall  # noqa: E402
import e12_offline as E12  # noqa: E402
import e13_offline as E13O  # noqa: E402
from e13_offline import FbPipeline, SPEC, NFR, FMT, NDSHA_E14  # noqa: E402
from e11_offline import J  # noqa: E402
import tech_b_lib as TB  # noqa: E402

OUT = ROOT / 'results/e14'
ORDER = ['R0', 'Zrrandf_1', 'Zrrandf_2', 'Zrrandf_4', 'T4randf_1', 'R0m', 'T2randf_1', 'T2randf_2', 'T1randf_1', 'T1randf_2', 'T1randf_4',
         'R0n', 'T3randf_1', 'T3randf_2', 'T3randf_4', 'Zrrand_2', 'B2randf_1', 'B2randf_2', 'B2randf_4', 'R0b']
BASE = ('R0', 'R0m', 'R0n', 'R0b')
TECH = {'T1': 't1', 'T2': 't2', 'T3': 't3', 'T4': 't4'}


def arm_def(arm):
    """안 이름 -> (mode, k, sel). mode: None | zr | t1 | t2 | t3 | t4 | b2"""
    if arm in BASE:
        return None, 0, 'rank'
    m = re.fullmatch(r'(Zr|T1|T2|T3|T4|B2)(randf|rand)_(\d+)', arm)
    if not m:
        raise ValueError(arm)
    fam = m.group(1)
    mode = 'zr' if fam == 'Zr' else 'b2' if fam == 'B2' else TECH[fam]
    return mode, int(m.group(3)), m.group(2)


class TechPipeline(FbPipeline):
    """E13 FbPipeline + 기법 해독(t1~t4: 보드 run_real 경로, b2: Dynamsoft). 정상 경로 출력 문자열과 시도·건너뜀 수를 센다. 한 스레드 오프라인 전용."""

    def __init__(self, spec, W, H, mode, k, sel, kmap, rd=None):
        super().__init__(spec, W, H, mode, k, None, None, sel, kmap)
        self.rd = rd
        self._dyn_on = False
        self.normal_texts = set()       # 대체 해독이 아닌 경로(타일·ROI 정상 해독)가 읽은 문자열(측정 프레임만)
        self.m_try = self.m_skip = 0    # 측정 프레임(워밍업 뺌)의 시도 수와 "시도 안 함" 수
        self.skips = Counter()          # 시도 안 함 사유(리더 last_skip)
        self.infos = Counter()          # T2 status, T3 sigma_k
        self.n_attempt_frames = 0

    # E13 FbPipeline._run 과 같은 코드(정상 경로 출력을 대체 해독이 섞이기 전에 적으려고 복사했다. 바뀐 줄은 normal_texts 한 줄씩)
    def _run(self, regions, kind=None):
        if kind != 1 or self.mode is None:
            found = NDPipeline._run(self, regions, kind)
            if self.fk >= 0:
                self.normal_texts.update(t for (_f, t) in found)
            return found
        with self._lock:
            self.stats['regions'] += len(regions)
        results = [self._decode_region(r) for r in regions]
        found = {}
        for r in results:
            found.update(r)
        if self.fk >= 0:
            self.normal_texts.update(t for (_f, t) in found)
        failed = [i for i, r in enumerate(results) if not r]
        self.n_fail += len(failed)
        if failed:
            for i, site in self._choose(regions, failed):
                self.n_try += 1
                if self.fk >= 0:
                    self.m_try += 1
                out = self._fallback(regions[i])
                for key, c in out.items():
                    found[key] = c
                if site is not None and out:
                    self.sites.mark_read(site)
        return found

    def _decode_one(self, g, orient):
        if self._dyn_on:        # B2: Dynamsoft 가 사슬 이미지를 읽는다(AltPipeline 'replace' 와 같다)
            import dec_alt
            out = {}
            for fmt, text, vs in self.rd.read(g):
                out.setdefault((fmt, text), dec_alt.center(vs))
            return out
        return super()._decode_one(g, orient)

    def _fallback(self, item):
        if self.mode not in ('t1', 't2', 't3', 't4', 'b2'):
            return super()._fallback(item)
        g0, orient, chains, ox, oy = item
        h, w = g0.shape
        roi = (int(ox), int(oy), int(ox + w), int(oy + h))
        out = {}
        if self.mode == 'b2':
            self._dyn_on = True
            try:
                out = self._decode_region(item)
            finally:
                self._dyn_on = False
        else:
            res, _o = TB.run_real(self.rd, self._gray, roi, nd9=self)
            for _fmt, text, c in res:
                out.setdefault((FMT, text), c)
            if self.fk >= 0:
                if self.rd.last_skip:
                    self.m_skip += 1
                    self.skips[self.rd.last_skip] += 1
                info = self.rd.last_info or {}
                if self.mode == 't2' and 'status' in info:
                    self.infos[f'status={info["status"]}'] += 1
                if self.mode == 't3' and 'sigma_k' in info:
                    self.infos[f'sigma_k={info["sigma_k"]}'] += 1
        for (_f, t), c in out.items():
            self.n_acc += 1
            if self.fk >= 0:
                self.log.append(dict(k=self.cur_k(), roi=list(roi), text=t, c=None if c is None else [round(float(c[0]), 1), round(float(c[1]), 1)], gap=None))
        return out


_LAST = {}
_RANGES = [(0, NFR)]


def make(arm):
    mode, k, sel = arm_def(arm)
    kmap = [s0 + i for s0, n in _RANGES for i in range(n)]
    rd = None
    if mode in ('t1', 't2', 't3', 't4'):
        if mode == 't1':
            from tech_t1_signal import T1Reader
            rd = T1Reader()
        elif mode == 't2':
            from tech_t2_vote import T2Reader
            rd = T2Reader('vote')
        elif mode == 't3':
            from tech_t3_deblur import T3Reader
            rd = T3Reader()
        else:
            rd = TB.T4Reader(True)
        rd.version = 'E14 14c'      # E12.run_arm 이 reader.version 을 읽는다
    elif mode == 'b2':
        import dec_alt
        rd = dec_alt.DynamsoftReader()
    p = TechPipeline(SPEC, 1920, 1080, mode, k, sel, kmap, rd)
    _LAST['pipe'] = p
    return p, rd


def cmd_runs(a):
    od = OUT / ('offline_smoke' if a.smoke else 'offline')
    od.mkdir(parents=True, exist_ok=True)
    E12.build = make
    sha = hashlib.sha256((HERE / 'nd.py').read_bytes()).hexdigest()
    assert sha == NDSHA_E14, f'nd.py 가 바뀌었다: {sha}'
    if any(x in ORDER and arm_def(x)[0] == 'b2' for x in (a.only.split(',') if a.only else ORDER)):
        pass        # B2 가 있어도 키는 여기서 확인하지 않는다(리더를 만들 때 환경변수가 없으면 거기서 멈춘다. 키 값은 어디에도 쓰지 않는다)
    for arm in (a.only.split(',') if a.only else ORDER):
        fn = od / f'{arm}.json'
        if fn.exists() and not a.force:
            print(f'건너뜀(이미 있음): {arm}')
            continue
        global _RANGES
        _RANGES = list(E12.SMOKE_RANGES) if a.smoke else [(0, NFR)]
        print(f'### {arm}{" (스모크 80프레임, 측정 아님)" if a.smoke else ""}  cv2.getNumThreads()={cv2.getNumThreads()}', flush=True)
        r = E12.run_arm(arm, _RANGES)
        p = _LAST['pipe']
        sc = recall.score(r['texts'])
        shelves = sorted(t for t in r['texts'] if recall.SHELF.fullmatch(t))
        nf = len(r['ms'])
        mode, k, sel = arm_def(arm)
        res = dict(name=arm, mode=mode, k=k, sel=sel, spec=SPEC, frames=nf, subset=None if not a.smoke else _RANGES, tp=sc['tp'], other=sc['other'], false=sc['false'],
                   missed=sc['missed'], texts=sorted(r['texts']), labels=shelves, dec_mean=float(np.mean(r['ms'])), dec_p50=float(np.percentile(r['ms'], 50)),
                   dec_p95=float(np.percentile(r['ms'], 95)), frames_by_text=dict(r['by_text']), fp_frames=r['fp_frames'], first_frame=r['first'], n_other_format=r['n_other_format'],
                   proc_cpu_ratio=r['proc_cpu_ratio'], elapsed_s=round(r['elapsed']), t_start=r['t_start'], t_end=r['t_end'], nd_sha256=sha,
                   fail_roi_per_frame=p.n_fail / max(nf, 1), try_per_frame=p.n_try / max(nf, 1), accepted=p.n_acc, fb_log=p.log, sel_log=p.sel_log,
                   normal_texts=sorted(p.normal_texts), m_try=p.m_try, m_skip=p.m_skip, skips=dict(p.skips), infos=dict(p.infos),
                   reader=r.get('reader'), alt_ms_mean=float(np.mean(r['alt_ms'])), calls_per_frame=float(np.mean(r['calls'])),
                   cv2_threads=cv2.getNumThreads(), env=dict(OPENBLAS=os.environ.get('OPENBLAS_NUM_THREADS'), OMP=os.environ.get('OMP_NUM_THREADS')))
        fn.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
        np.save(od / f'{arm}_frame_ms.npy', np.array(r['ms'], dtype=np.float32))
        np.save(od / f'{arm}_fb_ms.npy', np.array([r['alt_ms'], r['calls']], dtype=np.float32))
        print(f'  {arm}: 정답 책 {sc["tp"]}/301 목록 밖 {sc["false"]} 라벨 {len(shelves)} dec 평균 {res["dec_mean"]:.1f} P95 {res["dec_p95"]:.1f} ms | 실패 ROI/프레임 {res["fail_roi_per_frame"]:.1f} '
              f'시도/프레임 {res["try_per_frame"]:.2f} (측정 {p.m_try}회, 시도 안 함 {p.m_skip}) 대체 출력 {p.n_acc} 해독기 ms/프레임 {res["alt_ms_mean"]:.2f} ({res["elapsed_s"]} s)', flush=True)
        if a.smoke:
            continue
        if arm == 'R0':   # 회귀 확인: E12 R0 과 같아야 한다
            b = J(ROOT / 'results/e12/offline/R0.json')
            same = set(res['texts']) == set(b['texts']) and res['tp'] == b['tp'] and sorted(res['missed']) == sorted(b['missed']) and res['frames_by_text'] == b['frames_by_text']
            print(f'  회귀 확인: R0 = E12 R0 (문자열 집합·프레임 수 전부): {same}', flush=True)
            if not same:
                print('  !!! 회귀 실패: 멈춘다', flush=True)
                sys.exit(6)
        if arm in ('Zrrand_2', 'Zrrandf_2'):    # 같은 선택·같은 해독이라 E13 오프라인과 출력이 같아야 한다(시간은 다르다). 참고 확인이며 판정에는 쓰지 않는다
            old = ROOT / f'results/e13/offline/{arm}.json'
            if old.exists():
                b = J(old)
                key = lambda L: sorted((e['k'], tuple(e['roi']), e['text']) for e in L)
                print(f'  참고 확인: {arm} = E13 오프라인 {arm}: 문자열 집합 {set(res["texts"]) == set(b["texts"])}, 대체 출력(프레임·ROI·문자열) {key(res["fb_log"]) == key(b["fb_log"])}, 고른 ROI {res["sel_log"] == b["sel_log"]}', flush=True)


def cmd_check(a):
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
    r.add_argument('--smoke', action='store_true')
    c = sp.add_parser('check')
    c.add_argument('arm')
    a = ap.parse_args()
    {'runs': cmd_runs, 'check': cmd_check}[a.cmd](a)
