#!/usr/bin/env python3
"""E13 13b 합성 검증: 양성·음성 생성, G1(·G2)과 zxing 두 가지로 해독, τ_k 정하기, 구현 확인, 시간 관문. 계획서 plans/E13_gallo_structure_decode_20261216.md 13b

  run [--procs N] [--limit-pos N] [--limit-neg N]   양성 540조건 × 200장 = 108,000장, 음성 12만장(SHELF·LEN·EAN·TEXT·STRIPE 각 2만, CUT 1만 + TWO 1만)을 만들어 해독한다.
                                                     결과는 results/e13/synth/*.pkl (작업 단위로 저장, 이미 있으면 건너뜀). 해독 시간은 이 실행에서 쓰지 않는다
  tau                                                τ_k(k = 1, 2, 4) 정하기, 구현 확인, 조건별 표 -> results/e13/synth_report.md, synth_tau.json
  time [--ref-rois 2000]                              시간 관문(13b-5): 한 스레드, 합성 m 1.5~1.8 crop 과 실제 실패 ROI 2,000개의 ROI당 해독 시간 -> results/e13/time_gate.md

시드 고정(양성 20261216, 음성 20261217). 목록 301권·정답·약한 라벨은 쓰지 않는다. 합성 번호는 무작위 7자리다.
**해독 시간은 'time' 에서만 잰다(그 실행은 보드가 조용할 때, BLAS 한 스레드).**
"""
import argparse
import itertools
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import synth_gen as sg  # noqa: E402
from gallo import Gallo  # noqa: E402

OUT = ROOT / 'results/e13'
SYN = OUT / 'synth'
B0_SPEC = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;dsc=0'
SEED_POS, SEED_NEG = 20261216, 20261217
CONDS = list(itertools.product(sg.M_GRID, sg.BLUR_GRID, sg.NOISE_GRID, sg.ROT_GRID))   # 9 × 4 × 3 × 5 = 540
PER_COND = 200
NEG_PLAN = [('SHELF', 100), ('LEN', 100), ('EAN', 100), ('TEXT', 100), ('STRIPE', 100), ('CUT', 50), ('TWO', 50)]   # 작업 수(작업마다 200장)
NEG_PER = 200
KIND_ID = {'POS': 0, 'SHELF': 1, 'LEN': 2, 'EAN': 3, 'TEXT': 4, 'STRIPE': 5, 'CUT': 6, 'TWO': 7}
G2_EVERY = 4        # G2 는 이미지의 1/4(번호 % 4 == 0)에만 돌린다(참고안, 시간 절약)

_G = _P = None


def _init():
    global _G, _P
    from nd import NDPipeline
    _P = NDPipeline(B0_SPEC, 1920, 1080)
    _G = Gallo()


def _zx(img, chain):
    r = _P._decode_one(_P._pre(img, chain), None)
    return sorted({t for (f, t) in r})


def _one(img, with_g2):
    """한 이미지를 G1(프로필별 결과 포함), G2(선택), zxing 두 가지로 해독한다"""
    r = _G.decode_crop(img, g2=with_g2)
    pp = {k: (v.get('text'), bool(v.get('ck')), v.get('gap'), v.get('c1'), v.get('sigma'), v.get('m0'), v.get('reason')) for k, v in r['pp'].items()}
    g2 = None
    if with_g2 and r.get('g2'):
        g2 = (r['g2']['text'], bool(r['g2']['checksum_ok']), r['g2']['gap'])
    return dict(att=bool(r['attempted']), reason=r['reason'], text=r['text'], ck=bool(r['checksum_ok']), gap=r['gap'], c1=r['c1'], prof=r['profile'], sigma=r['sigma'],
                m0=r['m0'], tilt=r['tilt'], pp=pp, g2=g2, zn=_zx(img, ['up2']), zz=_zx(img, ['up4', 'clahe']))


def _task(args):
    kind, ti = args
    f = SYN / f'{kind}_{ti:04d}.pkl'
    if f.exists():
        return str(f), 0.0
    t0 = time.time()
    recs = []
    if kind == 'POS':
        m, blur, noise, rot = CONDS[ti]
        rng = np.random.default_rng(np.random.SeedSequence([SEED_POS, ti]))
        for i in range(PER_COND):
            num = sg.rand_number(rng)
            img = sg.make_positive(rng, num, m, blur, noise, rot)
            rec = _one(img, i % G2_EVERY == 0)
            rec.update(i=i, cond=(m, blur, noise, rot), truth=[num])
            recs.append(rec)
    else:
        rng = np.random.default_rng(np.random.SeedSequence([SEED_NEG, KIND_ID[kind], ti]))
        for i in range(NEG_PER):
            cond = sg.sample_condition(rng)
            img, meta = sg.make_negative(rng, kind, *cond)
            rec = _one(img, i % G2_EVERY == 0)
            rec.update(i=i, cond=cond, truth=list(meta['texts']), meta={k: v for k, v in meta.items() if k not in ('texts', 'kind')})
            recs.append(rec)
    tmp = f.with_suffix('.tmp')
    with open(tmp, 'wb') as fh:
        pickle.dump(recs, fh)
    tmp.rename(f)
    return str(f), time.time() - t0


def cmd_run(a):
    SYN.mkdir(parents=True, exist_ok=True)
    tasks = [('POS', ti) for ti in range(len(CONDS))]
    for kind, n in NEG_PLAN:
        tasks += [(kind, ti) for ti in range(n)]
    if a.limit_pos is not None or a.limit_neg is not None:   # 점검용: 조건마다 / 종류마다 앞쪽 작업 일부만
        tasks = [t for t in tasks if (t[0] == 'POS' and t[1] < (a.limit_pos or 10 ** 9)) or (t[0] != 'POS' and t[1] < (a.limit_neg or 10 ** 9))]
    todo = [t for t in tasks if not (SYN / f'{t[0]}_{t[1]:04d}.pkl').exists()]
    print(f'작업 {len(tasks)}개 중 할 것 {len(todo)}개, 프로세스 {a.procs}', flush=True)
    t0, done = time.time(), 0
    with Pool(a.procs, initializer=_init) as pool:
        for fn, dt in pool.imap_unordered(_task, todo):
            done += 1
            if done % 20 == 0 or done == len(todo):
                el = time.time() - t0
                print(f'  {done}/{len(todo)} {el:.0f}s (남은 시간 약 {el / done * (len(todo) - done):.0f}s)', flush=True)
    print('끝', f'{time.time() - t0:.0f}s')


def load_all():
    recs = []
    for f in sorted(SYN.glob('*.pkl')):
        kind = f.name.split('_')[0]
        for r in pickle.load(open(f, 'rb')):
            r['kind'] = kind
            recs.append(r)
    return recs


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('run')
    r.add_argument('--procs', type=int, default=4)
    r.add_argument('--limit-pos', type=int)
    r.add_argument('--limit-neg', type=int)
    sp.add_parser('tau')
    t = sp.add_parser('time')
    t.add_argument('--ref-rois', type=int, default=2000)
    a = ap.parse_args()
    if a.cmd == 'run':
        cmd_run(a)
    else:
        import e13_synth_report
        {'tau': e13_synth_report.cmd_tau, 'time': e13_synth_report.cmd_time}[a.cmd](a)
