#!/usr/bin/env python3
"""E14 14b-1·14b-2 보드 점검 (계획서 14b 1·2번). 시간은 재지 않는다.

  zx     zxing-cpp 호출이 보드 nd.py(_zx / _decode_one)와 같은 결과인지: 구현 점검 합성 1,000장(데스크탑 tech_synth_check 구현 점검과 같은 이미지·시드)과
         crop 단위 읽은 crop 1,000개(13c 와 같은 crop, results/e13/crop.json)에서, 원 이미지와 up4,clahe 이미지 각각 tech_common.zx_read 의 문자열 집합 대 nd9._decode_one 의 집합.
  impl   T0·T4·T4o 구현 점검(같은 합성 1,000장). T1·T2·T3 는 데스크탑 tech_synth_check 를 보드에서 다시 돌린 값(results/e14/board/impl)을 쓴다.
         T4 는 계획서 정의(방향·소각도 -> up4,clahe -> ZBar)로 판정한다. 기준 90%(미달이면 정의의 성질로 적고 고치지 않는다).
결과: results/e14/board/ident_zx.md, impl_extra.md
사용: venv-dbr/bin/python exp/tech_b_check.py zx|impl
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import synth_gen as sg  # noqa: E402
import tech_common as tc  # noqa: E402
import tech_b_lib as B  # noqa: E402

OUT = ROOT / 'results/e14/board'
SEED_CHECK = 20261501          # 데스크탑 tech_synth_check.py 구현 점검 시드(같은 이미지를 쓰려고 같은 값)


def check_images():
    """데스크탑 work_check 와 같은 이미지 1,000장: (번호, m, 이미지, 눕힘 여부)"""
    for chunk in range(20):
        lie = chunk % 2
        for i in range(50):
            rng = np.random.default_rng([SEED_CHECK, chunk, i])
            num = sg.rand_number(rng)
            m = float(rng.choice([2.0, 2.5, 3.0]))
            img = sg.make_positive(rng, num, m, 0.5, 2, 0)
            if lie:
                img = np.ascontiguousarray(np.rot90(img, 1 if (i % 2 == 0) else 3))
            yield num, m, img, lie


def texts_zx(img):
    return sorted({b.text for b in tc.zx_read(img) if b.text})


def texts_nd(nd9, img):
    return sorted({t for (_f, t) in nd9._decode_one(img, None)})


def cmd_zx():
    nd9 = B.get_nd9()
    L = ['# E14 14b-1 zxing 호출 동일성 (tech_common.zx_read 대 보드 nd.py _decode_one)', '',
         f'- zxing-cpp {__import__("importlib.metadata", fromlist=["version"]).version("zxing-cpp")}, OpenCV {cv2.__version__}. nd.py sha256 {B.sha_of(HERE / "nd.py")[:12]}…',
         '- tech_common.zx_read = read_barcodes(Code128, try_rotate=True, try_downscale=False, try_invert=True, LocalAverage), 기본 return_errors. 보드 `_decode_one(g, None)` = `_zx(g, True, dsc=False, inv=True)` + `c.valid and c.text` 거르기(SPEC 에 dsc=0).',
         '- 같은 이미지에 두 호출을 하고 읽은 문자열 집합이 같은지 본다(위치 값은 이 점검에서 보지 않는다).', '']
    rows = []
    # (1) 합성 구현 점검 1,000장: 원 이미지, up4,clahe 이미지
    n = Counter()
    for num, m, img, lie in check_images():
        for nm, g in (('원', img), ('up4,clahe', B.pre_up4_clahe(img))):
            a, b = texts_zx(g), texts_nd(nd9, g)
            n[(nm, 'n')] += 1
            n[(nm, 'same')] += a == b
            n[(nm, 'read')] += bool(a)
            n[(nm, 'read_nd')] += bool(b)
    for nm in ('원', 'up4,clahe'):
        rows.append(f'| 구현 점검 합성 1,000장 | {nm} | {n[(nm, "n")]} | {n[(nm, "same")]} | {n[(nm, "n")] - n[(nm, "same")]} | {n[(nm, "read")]} / {n[(nm, "read_nd")]} |')
    # (2) 읽은 crop 1,000개 (13c crop.json 의 kind == ok): 1-1 의 1~3 을 거친 crop 의 원 이미지와 up4,clahe 이미지
    cj = json.loads((ROOT / 'results/e13/crop.json').read_text(encoding='utf-8'))['recs']
    ok = [r for r in cj if r['kind'] == 'ok']
    want = {}
    for r in ok:
        want.setdefault(r['k'], []).append(r)
    cap = cv2.VideoCapture(B.VIDEO)
    n = Counter()
    for k in range(max(want) + 1):
        okf, f = cap.read()
        assert okf
        if k not in want:
            continue
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        for r in want[k]:
            roi = tuple(r['roi'])
            o = nd9._orient(gray[roi[1]:roi[3], roi[0]:roi[2]])
            ext, _ = B.ext_crop(gray, roi, o)
            c, aux, why = tc.upright(ext)
            if why:
                n['skip'] += 1
                continue
            for nm, g in (('원', c), ('up4,clahe', B.pre_up4_clahe(c))):
                a, b = texts_zx(g), texts_nd(nd9, g)
                n[(nm, 'n')] += 1
                n[(nm, 'same')] += a == b
                n[(nm, 'read')] += bool(a)
                n[(nm, 'read_nd')] += bool(b)
    for nm in ('원', 'up4,clahe'):
        rows.append(f'| 읽은 crop {len(ok)}개 중 upright 통과 | {nm} | {n[(nm, "n")]} | {n[(nm, "same")]} | {n[(nm, "n")] - n[(nm, "same")]} | {n[(nm, "read")]} / {n[(nm, "read_nd")]} |')
    L += ['| 입력 | 이미지 | 장수 | 문자열 집합 같음 | 다름 | 읽음 (tech_common / nd9) |', '|---|---|---|---|---|---|'] + rows
    L += ['', f'- 읽은 crop 중 upright 가 시도하지 않은 것(너무 작음·각도 초과): {n["skip"]}개', '']
    bad = sum(int(x.split('|')[5]) for x in rows)
    L += [f'**판정: {"같다 (다른 것 0)" if bad == 0 else f"다른 것 {bad}건 — 아래 확인 필요"}**', '']
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'ident_zx.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


def cmd_impl():
    rds = dict(T0=B.T0Reader(), T4=B.T4Reader(True), T4o=B.T4Reader(False))
    cnt = {n: Counter() for n in rds}
    by_m = {n: {} for n in rds}
    by_lie = {n: {0: Counter(), 1: Counter()} for n in rds}
    skips = {n: Counter() for n in rds}
    for num, m, img, lie in check_images():
        for n, rd in rds.items():
            out = [t for _f, t, _p in rd.read(img)]
            j = 'none' if not out else ('ok' if all(t == num for t in out) else 'mis')
            cnt[n][j] += 1
            by_m[n].setdefault(m, Counter())[j] += 1
            by_lie[n][lie][j] += 1
            if rd.last_skip:
                skips[n][rd.last_skip] += 1
    pct = lambda c: 100.0 * c['ok'] / max(1, sum(c.values()))
    L = ['# E14 14b-2 구현 점검 (T0·T4·T4o, 보드, 깨끗한 합성 1,000장: 모듈 폭 {2.0, 2.5, 3.0}, 블러 0.5, 잡음 2, 회전 0, 절반 눕힘)', '',
         '- 데스크탑 tech_synth_check 구현 점검과 같은 이미지(시드 20261501). T1·T2·T3·(데스크탑식 T4, T4r)은 `results/e14/board/impl/synth_check.md` 에 있다.',
         '- T4 = 계획서 정의(방향·소각도 -> up4,clahe -> ZBar). 기준 90%. 미달이면 정의의 성질로 보고하고 고치지 않는다(계획서 8-4절 5번). T0·T4o 는 참고 행이라 판정 없음.', '',
         '| 기법 | 정독률 | 오독 | 못 읽음 | 기준 | 판정 | 모듈 2.0 / 2.5 / 3.0 px | 세로 / 눕힘 |', '|---|---|---|---|---|---|---|---|']
    for n in rds:
        c = cnt[n]
        ms = ' / '.join(f'{pct(by_m[n][m]):.1f}%' for m in (2.0, 2.5, 3.0))
        lv = ' / '.join(f'{pct(by_lie[n][k]):.1f}%' for k in (0, 1))
        base = '≥ 90%' if n == 'T4' else '(참고)'
        ver = ('통과' if pct(c) >= 90 else '못 미침') if n == 'T4' else '-'
        L.append(f'| {n} | {pct(c):.1f}% | {c["mis"]} | {c["none"]} | {base} | {ver} | {ms} | {lv} |')
    L += ['', '시도 안 함 사유: ' + ', '.join(f'{n} {dict(skips[n])}' for n in rds), '']
    (OUT / 'impl_extra.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    {'zx': cmd_zx, 'impl': cmd_impl}[sys.argv[1]]()
