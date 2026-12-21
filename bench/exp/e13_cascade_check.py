#!/usr/bin/env python3
"""E13 13b: 구현한 '가운데 프로필 먼저' 폭포(Gallo.decode_crop(accept=))가 합성 분석의 cfirst 모형(가운데가 받아들여지면 가운데 결과, 아니면 full 결과)과 같은 출력을 내는지 확인한다.
합성 양성 300장(격자에서 무작위) + 음성 300장(종류 무작위)에서 τ 세 값(합성 분석에서 정한 cfirst 의 τ_1, τ_2, τ_4)마다 (받아들임, 문자열)을 비교한다. 해독 시간과 무관하다.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synth_gen as sg  # noqa: E402
from gallo import Gallo  # noqa: E402

OUT = HERE.parent / 'results/e13'


def main(n=300):
    taus = {int(k): v for k, v in json.loads((OUT / 'synth_tau.json').read_text())['cfirst'].items()}
    rng = np.random.default_rng(20261221)
    G = Gallo()
    ims = []
    for _ in range(n):
        m, bl, nz, rt = sg.sample_condition(rng)
        ims.append(('POS', sg.make_positive(rng, sg.rand_number(rng), m, bl, nz, rt)))
    kinds = ['SHELF', 'LEN', 'EAN', 'TEXT', 'STRIPE', 'CUT', 'TWO']
    for i in range(n):
        m, bl, nz, rt = sg.sample_condition(rng)
        kd = kinds[i % len(kinds)]
        ims.append((kd, sg.make_negative(rng, kd, m, bl, nz, rt)[0]))
    bad = 0
    stats = {k: dict(acc=0, n=0) for k in taus}
    for kind, im in ims:
        full = G.decode_crop(im)
        pc = full['pp'].get('c', {})
        for k, tau in taus.items():
            cb = lambda r, tau=tau: bool(r['ck']) and r['gap'] >= tau
            impl = G.decode_crop(im, accept=cb)
            c_acc = bool(pc.get('reason') is None and pc.get('ck') and pc.get('gap') is not None and pc['gap'] >= tau)
            if c_acc:
                exp_acc, exp_text = True, pc['text']
            else:
                exp_acc, exp_text = bool(full['attempted'] and full['checksum_ok'] and full['gap'] >= tau), full['text']
            got_acc = bool(impl['attempted'] and impl['checksum_ok'] and impl['gap'] >= tau)
            same = (got_acc == exp_acc) and (not got_acc or impl['text'] == exp_text)
            stats[k]['n'] += 1
            stats[k]['acc'] += got_acc
            if not same:
                bad += 1
                print('불일치', kind, k, got_acc, exp_acc, impl['text'], exp_text)
    print(f'비교 {len(ims)}장 × τ 3개, 불일치 {bad}건; 받아들임 수 {stats}')


if __name__ == '__main__':
    main()
