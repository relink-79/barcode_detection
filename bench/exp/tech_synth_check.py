#!/usr/bin/env python3
"""E14 구현 점검과 참고 표 (지시서 4절, 계획서 14a). 판정이 아니다. 데스크탑에서 잰 정확도·시간은 모두 "데스크탑 참고"다.

  1) 구현 점검: 깨끗한 합성 양성 1,000장(모듈 폭 ≥ 2.0 px, 블러 0.5, 잡음 2, 회전 0, 7자리, 막대를 눕힌 것 반)을 T1·T3·T4 90% 이상, T2 80% 이상으로 읽는가
  2) 참고 격자 표: synth_gen 양성 격자(모듈 폭 × 블러 × 잡음 × 회전 = 540 조건) 조건마다 50장, 기법별 정독률·오독 수. 모듈 폭 1.5~1.8 px 칸은 따로
  3) 참고 음성: make_negative 종류마다 2,000장(SHELF LEN EAN TEXT STRIPE CUT TWO), 기법별 수락 수(T2·any 포함)
  4) 시도 안 함 사유 수, T3 가 고른 σ 분포, 평균·P95 시간(데스크탑 CPU, 한 프로세스에서 따로 잼)

참고 열(기법이 아님, 맥락용): Z0 = zxing(B0 옵션) 원 이미지 그대로, Zr = up4,clahe 준비 + zxing(B0 옵션), T4r = up4,clahe 준비 + ZBar.
  up4,clahe 준비는 데스크탑 시험용 자체 결정이다: cv2.resize ×4 INTER_CUBIC → CLAHE(clipLimit 2.0, tile 8×8). 보드의 E13 Zr 준비와 같다는 보장이 없다.
시드(20261501 부터, 보드 실험 시드와 겹치지 않게): 구현 점검 20261501, 격자 20261502, 음성 20261503, 시간 20261504. 이미지마다 default_rng([시드, 조건 번호, 번호]).

실행: python -I tech_synth_check.py [--quick] [--out 결과폴더] [--procs N]
  --quick: 격자 조건당 5장, 음성 종류당 200장으로 줄여 동작만 본다(결과 파일은 쓰지 않는다)
  --out: 결과 폴더(기본 results/e14/desktop). 보드에서 다시 돌릴 때 데스크탑 결과를 덮어쓰지 않도록 다른 폴더를 준다
  --procs: 작업 프로세스 수(기본 min(8, 논리 코어/2))
"""
import json
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import synth_gen as sg  # noqa: E402
import tech_common as tc  # noqa: E402
import tech_t1_signal as t1  # noqa: E402
import tech_t2_vote as t2  # noqa: E402
import tech_t3_deblur as t3  # noqa: E402
import zbar_reader as zr  # noqa: E402

SEED_CHECK, SEED_GRID, SEED_NEG, SEED_TIME = 20261501, 20261502, 20261503, 20261504
DEFAULT_OUT = os.path.normpath(os.path.join(HERE, '..', 'results', 'e14', 'desktop'))
TECHS = ('T1', 'T2', 'T3', 'T4')                      # 기법
REFS = ('T2any', 'Z0', 'Zr', 'T4r')                   # 참고 열
ALL = ('Z0', 'Zr', 'T1', 'T2', 'T2any', 'T3', 'T4', 'T4r')
PASS_LINE = dict(T1=90, T3=90, T4=90, T2=80)          # 구현 점검 기준(%)
M_BAND = (1.5, 1.6, 1.7, 1.8)


# ------------------------------------------------------------- 참고 열 해독기
def prep_up4_clahe(g):
    big = cv2.resize(g, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(big)


class ZxRef(tc.BaseReader):
    """zxing-cpp(B0 옵션) 한 번. prep=True 면 up4,clahe 준비 뒤에."""
    def __init__(self, prep=False):
        super().__init__()
        self.prep = prep

    def _read(self, gray):
        g = prep_up4_clahe(gray) if self.prep else gray
        return [(tc.FMT, b.text, None) for b in tc.zx_read(g)]


class ZBarPrep(zr.ZBarReader):
    def _read(self, gray):
        return super()._read(prep_up4_clahe(gray))


def make_readers():
    return dict(Z0=ZxRef(False), Zr=ZxRef(True), T1=t1.T1Reader(), T2=t2.T2Reader('vote'), T2any=t2.T2Reader('any'),
                T3=t3.T3Reader(), T4=zr.ZBarReader(), T4r=ZBarPrep())


def judge(texts, truth):
    if not texts:
        return 'none'
    return 'ok' if all(t == truth for t in texts) else 'mis'


# ------------------------------------------------------------- 작업자 (멀티프로세스)
_RD = None


def _init():
    global _RD
    cv2.setNumThreads(1)
    _RD = make_readers()


def _run_positive(img, truth, cnt, skips, sig):
    for name, rd in _RD.items():
        out = rd.read(img)
        cnt[name][judge([t for _, t, _ in out], truth)] += 1
        if rd.last_skip:
            skips[name][rd.last_skip] += 1
        if name == 'T3' and 'sigma_k' in rd.last_info:
            sig[rd.last_info['sigma_k']] += 1


def _new_acc():
    return {n: Counter() for n in ALL}, {n: Counter() for n in ALL}, Counter()


def _pack(cnt, skips, sig):
    return dict(cnt={n: dict(c) for n, c in cnt.items()}, skips={n: dict(c) for n, c in skips.items()}, sig=dict(sig))


def work_check(args):
    """구현 점검 한 묶음: (묶음 번호, 장수, 눕힐지 {0 세로, 1 눕힘})"""
    chunk, n, lie = args
    cnt, skips, sig = _new_acc()
    by_m = {}
    for i in range(n):
        rng = np.random.default_rng([SEED_CHECK, chunk, i])
        num = sg.rand_number(rng)
        m = float(rng.choice([2.0, 2.5, 3.0]))
        img = sg.make_positive(rng, num, m, 0.5, 2, 0)
        if lie:
            img = np.ascontiguousarray(np.rot90(img, 1 if (i % 2 == 0) else 3))
        c1, s1, g1 = _new_acc()
        _run_positive(img, num, c1, s1, g1)
        for name in ALL:
            cnt[name].update(c1[name])
            skips[name].update(s1[name])
            by_m.setdefault(m, {}).setdefault(name, Counter()).update(c1[name])
        sig.update(g1)
    r = _pack(cnt, skips, sig)
    r['lie'] = lie
    r['by_m'] = {m: {n: dict(c) for n, c in d.items()} for m, d in by_m.items()}
    return r


def diagnose_check(n=600):
    """구현 점검에서 T1·T3 가 못 미친 원인 분해(진단일 뿐, 모듈 코드는 그대로). 같은 조건의 깨끗한 합성에서
    규칙 그대로 / 참 m(=round(3·모듈 폭))을 줄 때 / 적응 이진화 없이 Otsu 만 쓸 때를 견준다. T4r 는 CLAHE 가 ZBar 에 주는 영향도 분해한다."""
    cv2.setNumThreads(1)
    zb = zr.ZBarReader()

    def rd(bar, m, fe, num):
        return [t for _, t, _ in tc.redraw_read(bar, m, fe)] == [num]
    rows = []
    for i in range(n):
        rng = np.random.default_rng([SEED_CHECK, 9999, i])
        num = sg.rand_number(rng)
        mpx = float(rng.choice([2.0, 2.5, 3.0]))
        img = sg.make_positive(rng, num, mpx, 0.5, 2, 0)
        fe, why = tc.front_end(img)
        ps, m = fe['ps'], fe['m']
        mt = int(np.floor(3 * mpx + 0.5))
        r = dict(mpx=mpx, m_ok=abs(m - 3 * mpx) <= 1.0, m2x=m >= 1.7 * 3 * mpx)
        r['t1_rule'] = rd(t1.restore(ps, m), m, fe, num)
        r['t1_truem'] = rd(t1.restore(ps, mt), mt, fe, num)
        r['t1_otsu_only'] = rd(ps < tc.otsu(ps), m, fe, num)
        k, x, t, _ = t3.choose_sigma(ps, m)
        r['t3_rule'] = rd(x < t, m, fe, num)
        k2, x2, t2_, _ = t3.choose_sigma(ps, mt)
        r['t3_truem'] = rd(x2 < t2_, mt, fe, num)
        up = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        r['zb_raw'] = [t for _, t, _ in zb.read(img)] == [num]
        r['zb_up4'] = [t for _, t, _ in zb.read(up)] == [num]
        r['zb_clahe'] = [t for _, t, _ in zb.read(cv2.createCLAHE(2.0, (8, 8)).apply(img))] == [num]
        r['zb_up4clahe'] = [t for _, t, _ in zb.read(prep_up4_clahe(img))] == [num]
        rows.append(r)
    return rows


def work_grid(args):
    """격자 조건 하나: (조건 번호, (m, blur, noise, rot), 장수)"""
    ci, cond, n = args
    m, blur, noise, rot = cond
    cnt, skips, sig = _new_acc()
    for i in range(n):
        rng = np.random.default_rng([SEED_GRID, ci, i])
        num = sg.rand_number(rng)
        img = sg.make_positive(rng, num, m, blur, noise, rot)
        _run_positive(img, num, cnt, skips, sig)
    r = _pack(cnt, skips, sig)
    r['cond'] = cond
    return r


def work_neg(args):
    """음성 한 묶음: (종류, 묶음 번호, 장수)"""
    kind, chunk, n = args
    ki = sg.KINDS.index(kind)
    acc = {name: Counter() for name in ALL}          # 키: n, accept, same, other, none
    for i in range(n):
        rng = np.random.default_rng([SEED_NEG, ki, chunk, i])
        m, blur, noise, rot = sg.sample_condition(rng)
        img, meta = sg.make_negative(rng, kind, m, blur, noise, rot)
        truth = set(meta['texts'])
        for name, rd in _RD.items():
            texts = [t for _, t, _ in rd.read(img)]
            c = acc[name]
            c['n'] += 1
            if texts:
                c['accept'] += 1
                c['same' if all(t in truth for t in texts) else 'other'] += 1
    return dict(kind=kind, acc={n: dict(c) for n, c in acc.items()})


# ------------------------------------------------------------- 집계
def pct(a, b):
    return 100.0 * a / b if b else float('nan')


def add_counts(dst, src):
    for n, c in src.items():
        d = dst.setdefault(n, Counter())
        d.update(c)


def cell(c):
    n = c.get('ok', 0) + c.get('mis', 0) + c.get('none', 0)
    return f"{pct(c.get('ok', 0), n):.1f}% ({c.get('mis', 0)})"


def get_env():
    try:
        cpu = subprocess.run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).Name'], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        cpu = ''
    import importlib.metadata as md
    try:
        zv = zr.versions()
    except Exception as e:
        zv = dict(zbar='?', pyzbar=str(e))
    return {'OS': platform.platform(), 'CPU': cpu or platform.processor(), '논리 코어': os.cpu_count(), 'Python': platform.python_version(),
            'numpy': np.__version__, 'OpenCV': cv2.__version__, 'zxing-cpp': md.version('zxing-cpp'), 'pyzbar': zv['pyzbar'], 'ZBar(pyzbar 휠에 묶인 것)': zv['zbar']}


def timing_pass():
    """한 프로세스에서 기법별 호출 시간(ms). 섞은 격자 표본 300장과 모듈 1.5~1.8 px 표본 300장(참고)."""
    cv2.setNumThreads(1)
    rds = make_readers()
    res = {}
    for label, mset in (('격자 전체', sg.M_GRID), ('모듈 1.5~1.8 px', M_BAND)):
        ts = {n: [] for n in ALL}
        for i in range(300):
            rng = np.random.default_rng([SEED_TIME, 0 if label == '격자 전체' else 1, i])
            num = sg.rand_number(rng)
            m = float(rng.choice(mset))
            img = sg.make_positive(rng, num, m, float(rng.choice(sg.BLUR_GRID)), float(rng.choice(sg.NOISE_GRID)), float(rng.choice(sg.ROT_GRID)))
            for n, rd in rds.items():
                t0 = time.perf_counter()
                rd.read(img)
                ts[n].append((time.perf_counter() - t0) * 1000)
        res[label] = {n: (float(np.mean(v)), float(np.median(v)), float(np.percentile(v, 95))) for n, v in ts.items()}
    return res


# ------------------------------------------------------------- 실행
def main():
    quick = '--quick' in sys.argv
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    n_check = 100 if quick else 1000
    n_grid = 5 if quick else 50
    n_neg = 200 if quick else 2000
    procs = int(sys.argv[sys.argv.index('--procs') + 1]) if '--procs' in sys.argv else max(1, min(8, (os.cpu_count() or 4) // 2))
    OUT_DIR = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else DEFAULT_OUT
    t_all = time.time()
    md = []
    env = get_env()
    print('환경', env)

    with mp.Pool(procs, initializer=_init) as pool:
        # ---- 1) 구현 점검
        per = n_check // 20
        tasks = [(c, per, c % 2) for c in range(20)]               # 홀수 묶음이 눕힌 것: 세로 500 + 눕힘 500
        cnt_tot, cnt_v, cnt_l = {}, {}, {}
        skips_chk = {}
        chk_by_m = {}
        for r in pool.imap_unordered(work_check, tasks):
            add_counts(cnt_tot, {n: Counter(c) for n, c in r['cnt'].items()})
            add_counts(cnt_l if r['lie'] else cnt_v, {n: Counter(c) for n, c in r['cnt'].items()})
            add_counts(skips_chk, {n: Counter(c) for n, c in r['skips'].items()})
            for m_, d_ in r['by_m'].items():
                add_counts(chk_by_m.setdefault(float(m_), {}), {n: Counter(c) for n, c in d_.items()})
        print(f'[1] 구현 점검 끝 {time.time() - t_all:.0f}초')

        # ---- 2) 격자
        conds = [(m, b, nz, rt) for m in sg.M_GRID for b in sg.BLUR_GRID for nz in sg.NOISE_GRID for rt in sg.ROT_GRID]
        grid = []
        for r in pool.imap_unordered(work_grid, [(i, c, n_grid) for i, c in enumerate(conds)], chunksize=4):
            grid.append(r)
        grid.sort(key=lambda r: conds.index(tuple(r['cond'])))
        print(f'[2] 격자 끝 {time.time() - t_all:.0f}초')

        # ---- 3) 음성
        negs = {k: {} for k in sg.KINDS}
        chunk_n = 100 if n_neg >= 100 else n_neg
        tasks = [(k, c, chunk_n) for k in sg.KINDS for c in range(n_neg // chunk_n)]
        for r in pool.imap_unordered(work_neg, tasks):
            add_counts(negs[r['kind']], {n: Counter(c) for n, c in r['acc'].items()})
        print(f'[3] 음성 끝 {time.time() - t_all:.0f}초')

    # ---- 4) 시간
    timing = timing_pass()
    print(f'[4] 시간 끝 {time.time() - t_all:.0f}초')
    diag = diagnose_check(60 if quick else 600)
    print(f'[5] 점검 원인 분해 끝 {time.time() - t_all:.0f}초')

    # ---------------- 보고서 쓰기
    md.append('# E14 구현 점검과 참고 표 (데스크탑 참고, 판정 아님)\n')
    md.append('- "논문 기법에서 딴 자체 구현"의 합성 시험이다(재현 아님). 모든 수치는 데스크탑에서 잰 **참고**다. 고정값은 바꾸지 않았다.')
    md.append(f'- 시드: 구현 점검 {SEED_CHECK}, 격자 {SEED_GRID}, 음성 {SEED_NEG}, 시간 {SEED_TIME} (이미지마다 default_rng([시드, 조건 번호, 번호])). 멀티프로세스 {procs}개{"  **(--quick 축소판)**" if quick else ""}.')
    md.append('- 열: T1 신호 복원, T2 변형 투표, T3 1D 디블러, T4 ZBar(원 이미지). **참고 열**(기법 아님): T2any = 보기 하나라도 읽으면 받아들임, '
              'Z0 = zxing(B0 옵션) 원 이미지, Zr = up4,clahe + zxing, T4r = up4,clahe + ZBar. up4,clahe 준비는 데스크탑 시험용 자체 결정(×4 INTER_CUBIC, CLAHE 2.0·8×8)이라 보드 Zr 준비와 같다는 보장이 없다.')
    md.append('- 칸의 표기: 정독률 % (오독 수). 정독 = 읽은 것이 모두 원래 번호, 오독 = 다른 번호를 하나라도 읽음, 나머지는 못 읽음.\n')
    md.append('## 환경\n\n| 항목 | 값 |\n|---|---|')
    for k, v in env.items():
        md.append(f'| {k} | {v} |')
    md.append('\n- pyzbar 는 휠에 묶인 ZBar 라 보드(시스템 libzbar 0.23.93)와 판이 다를 수 있다. T4 데스크탑 수치는 동작 확인용이다.')
    md.append('- `cpu_s`(thread_time)는 Windows 에서 해상도가 거칠다(약 15.6 ms 틱). 시간은 wall(perf_counter) 기준으로만 읽는다.\n')

    # 1)
    md.append('## 1. 구현 점검 (깨끗한 합성 양성 %d장)\n' % n_check)
    md.append('조건: 모듈 폭 {2.0, 2.5, 3.0} 중 무작위, 블러 0.5, 잡음 2, 회전 0, 7자리 무작위, 절반은 90° 눕힘(반시계·시계 번갈아). 기준: T1·T3·T4 ≥ 90%, T2 ≥ 80%.\n')
    md.append('| 기법 | 정독 | 정독률 | 오독 | 기준 | 판정 | 세로 | 눕힘 |\n|---|---|---|---|---|---|---|---|')
    check_rows = {}
    for n in ALL:
        c = cnt_tot[n]
        tot = sum(c.values())
        p = pct(c.get('ok', 0), tot)
        line = PASS_LINE.get(n)
        verdict = ('통과' if p >= line else '**못 미침**') if line else '(참고)'
        check_rows[n] = dict(ok=c.get('ok', 0), mis=c.get('mis', 0), n=tot, pct=p, line=line, verdict=verdict)
        md.append(f"| {n} | {c.get('ok', 0)}/{tot} | {p:.1f}% | {c.get('mis', 0)} | {'≥ %d%%' % line if line else '-'} | {verdict} | {cell(cnt_v[n])} | {cell(cnt_l[n])} |")
    print('구현 점검:', {n: (round(r['pct'], 1), r['verdict']) for n, r in check_rows.items()})
    md.append('\n### 1-1. 모듈 폭별 (같은 %d장을 나눈 것)\n' % n_check)
    md.append('| 모듈 폭(px) | ×3 단위 | ' + ' | '.join(ALL) + ' |\n|' + '---|' * (len(ALL) + 2))
    for m_ in sorted(chk_by_m):
        md.append(f'| {m_} | {3 * m_:g} | ' + ' | '.join(cell(chk_by_m[m_][n]) for n in ALL) + ' |')
    md.append('\n### 1-2. T1·T3 가 기준에 못 미친 원인 분해 (진단, 모듈 코드는 그대로)\n')
    md.append(f'같은 조건(모듈 폭 {{2.0, 2.5, 3.0}}, 블러 0.5, 잡음 2, 회전 0)의 별도 {len(diag)}장(시드 [{SEED_CHECK}, 9999, 번호], 세로)에서 아래를 견준다. 정독률 %, 칸 = 그 변형으로 읽은 비율.\n')
    md.append('- **규칙 그대로**: 구현 그대로. **참 m**: m 추정 대신 round(3·모듈 폭)을 준다(×3 단위). **Otsu만(T1)**: 적응 이진화·모폴로지 없이 Otsu 이진화만 다시 그림(m 추정은 그대로, 여기서는 여백에만 쓰임).')
    md.append('- m 추정이 ±1 안 = 추정 m 이 참 3·모듈 폭에서 1 이하로 다름. m 2배 근처 = 참의 1.7배 이상.')
    md.append('- ZBar 분해: 원 이미지 / ×4 만 / CLAHE 만 / ×4 + CLAHE (이 CLAHE 는 데스크탑 자체 결정, 보드 Zr 준비와 다를 수 있음).\n')
    keys = ['m_ok', 'm2x', 't1_rule', 't1_truem', 't1_otsu_only', 't3_rule', 't3_truem', 'zb_raw', 'zb_up4', 'zb_clahe', 'zb_up4clahe']
    labels = ['m ±1 안', 'm 2배 근처', 'T1 규칙', 'T1 참 m', 'T1 Otsu만', 'T3 규칙', 'T3 참 m', 'ZBar 원', 'ZBar ×4', 'ZBar CLAHE', 'ZBar ×4+CLAHE']
    md.append('| 모듈 폭 | 장수 | ' + ' | '.join(labels) + ' |\n|' + '---|' * (len(labels) + 2))
    for mp_ in (2.0, 2.5, 3.0, 'all'):
        sel = [r for r in diag if mp_ == 'all' or r['mpx'] == mp_]
        if sel:
            md.append(f"| {'전체' if mp_ == 'all' else mp_} | {len(sel)} | " + ' | '.join(f"{100 * np.mean([r[k] for r in sel]):.1f}%" for k in keys) + ' |')
    f1 = [r for r in diag if not r['t1_rule']]
    f3 = [r for r in diag if not r['t3_rule']]
    md.append(f"\n- T1 가 못 읽은 {len(f1)}장 중 **참 m 을 주면 읽히는 것 {sum(r['t1_truem'] for r in f1)}장**, 그중 m 추정이 ±1 안이었던 것 {sum(r['m_ok'] for r in f1)}장.")
    md.append(f"- T3 가 못 읽은 {len(f3)}장 중 **참 m 을 주면 읽히는 것 {sum(r['t3_truem'] for r in f3)}장**, 그중 m 추정이 ±1 안이었던 것 {sum(r['m_ok'] for r in f3)}장.")
    md.append('- 해석: 1-1절 7번 m 추정 규칙(중앙값 이하 run 의 최빈값, 자체 결정)이 모듈 폭의 ×3 단위가 정수에서 멀 때(2.5 px = 7.5) 기본 run 이 두 길이(7, 8)로 갈라져 표를 잃고, 한 길이로 모이는 2 모듈 run(15)이 최빈값이 되어 m 이 2배가 되는 것이 주원인이다. '
              '단계별 시험에서 구현은 독립 구현과 일치했으므로 버그가 아니라 규칙의 성질이다. 고치지 않았다(결과 전 고정값). 이 규칙을 바꿀지는 계획 세션이 결정한다.')
    md.append('- ZBar: 원 이미지·×4 는 100% 읽는데 CLAHE 가 들어가면 크게 떨어진다(이 합성에서 CLAHE 가 평평한 여백의 잡음을 키우는 것으로 보인다). T4 의 입력은 보드 Zr 과 같은 준비 이미지이므로, **T4 수치는 보드 준비로 보드에서 다시 봐야 한다.**')

    # 2)
    md.append('\n## 2. 참고 격자 표 (조건마다 %d장, 540조건)\n' % n_grid)
    md.append('격자: 모듈 폭 ' + ' '.join(str(m) for m in sg.M_GRID) + ' px × 블러 ' + ' '.join(str(b) for b in sg.BLUR_GRID) + ' × 잡음 ' + ' '.join(str(x) for x in sg.NOISE_GRID)
              + ' × 회전 ' + ' '.join(str(x) for x in sg.ROT_GRID) + '. 막대 세로, 7자리 무작위. 전체 540조건의 기법별 정독·오독·미독은 `synth_grid.csv`.\n')
    by_m = {m: {} for m in sg.M_GRID}
    by_mb = {}
    band = {}
    allc = {}
    sig_all, sig_band, sig_ge2 = Counter(), Counter(), Counter()
    skips_grid = {n: Counter() for n in ALL}
    for r in grid:
        m, b, nz, rt = r['cond']
        cc = {n: Counter(c) for n, c in r['cnt'].items()}
        add_counts(by_m[m], cc)
        add_counts(by_mb.setdefault((m, b), {}), cc)
        add_counts(allc, cc)
        if m in M_BAND:
            add_counts(band, cc)
        sg_ = Counter({int(k): v for k, v in r['sig'].items()})
        sig_all.update(sg_)
        (sig_band if m in M_BAND else sig_ge2 if m >= 2.0 else Counter()).update(sg_)
        for n, c in r['skips'].items():
            skips_grid[n].update(c)
    hdr = '| ' + ' | '.join(['모듈 폭(px)'] + list(ALL)) + ' |\n|' + '---|' * (len(ALL) + 1)
    md.append('### 2-1. 모듈 폭별 (블러·잡음·회전 모두 합침, 칸당 %d장)\n' % (60 * n_grid))
    md.append(hdr)
    for m in sg.M_GRID:
        mark = ' ←' if m in M_BAND else ''
        md.append(f'| {m}{mark} | ' + ' | '.join(cell(by_m[m][n]) for n in ALL) + ' |')
    md.append('| 전체 | ' + ' | '.join(cell(allc[n]) for n in ALL) + ' |')
    md.append('\n### 2-2. 모듈 폭 1.5~1.8 px 칸 (따로)\n')
    md.append('블러별(잡음·회전 합침, 칸당 %d장):\n' % (15 * n_grid))
    md.append(hdr.replace('모듈 폭(px)', '모듈 폭 / 블러'))
    for m in M_BAND:
        for b in sg.BLUR_GRID:
            md.append(f'| {m} / {b} | ' + ' | '.join(cell(by_mb[(m, b)][n]) for n in ALL) + ' |')
    md.append(f'| **1.5~1.8 전체** ({4 * 60 * n_grid}장) | ' + ' | '.join(cell(band[n]) for n in ALL) + ' |')
    md.append('\n※ 모듈 폭 1.0·1.25 px 는 ZBar·zxing 도 거의 못 읽는 영역이라 표에는 남기되 해석에서 뺀다(계획서 격자 그대로).')

    # 3)
    md.append('\n## 3. 참고 음성 (종류마다 %d장)\n' % n_neg)
    md.append('칸 = **수락 수 (그중 원래 번호가 아닌 것)**. 받아들임의 기준은 디코더의 체크섬·시작/정지 검증뿐이고 책 번호 형식은 쓰지 않으므로, '
              'SHELF·LEN 은 실제 Code128 이라 읽히는 것이 정상이다(원래 번호대로 읽으면 "같음"). EAN·TEXT·STRIPE·CUT 은 Code128 번호가 없어 무엇이든 읽으면 오수락이다. '
              'TWO 는 두 번호 중 하나를 낸 것은 오수락이 아니고 따로 센다(괄호 앞 수락 − 괄호 안 = 그 두 번호 중 하나를 읽은 수), 그 두 번호가 아닌 출력이 오수락이다.\n')
    md.append('| 종류 | ' + ' | '.join(ALL) + ' |\n|' + '---|' * (len(ALL) + 1))
    neg_tot = {n: Counter() for n in ALL}
    for k in sg.KINDS:
        cells = []
        for n in ALL:
            c = negs[k][n]
            cells.append(f"{c.get('accept', 0)} ({c.get('other', 0)})")
            neg_tot[n].update(c)
        md.append(f'| {k} | ' + ' | '.join(cells) + ' |')
    md.append('| 합계 | ' + ' | '.join(f"{neg_tot[n].get('accept', 0)} ({neg_tot[n].get('other', 0)})" for n in ALL) + ' |')
    md.append('\n오수락 수(원래 번호가 아닌 출력을 낸 것 = 괄호 안 값)를 종류에서 EAN·TEXT·STRIPE·CUT 과 TWO 만 보면:\n')
    md.append('| 기법 | EAN+TEXT+STRIPE+CUT | TWO(두 번호가 아닌 출력) | 합 |\n|---|---|---|---|')
    for n in ALL:
        a = sum(negs[k][n].get('accept', 0) for k in ('EAN', 'TEXT', 'STRIPE', 'CUT'))
        b = negs['TWO'][n].get('other', 0)
        md.append(f'| {n} | {a} | {b} | {a + b} |')
    md.append(f'\n(음성 {len(sg.KINDS)}종 × {n_neg}장. 계획서의 관문용 음성 12만 장 오수락 계산은 보드가 한다. 여기 수는 참고다.)')

    # 4)
    md.append('\n## 4. 시도 안 함 사유, T3 가 고른 σ, 시간\n')
    md.append('### 4-1. 시도 안 함 사유 (격자 %d장 기준, 기법별 호출 수)\n' % (540 * n_grid))
    md.append('| 기법 | ' + ' | '.join(tc.SKIP_LABEL[k] for k in tc.SKIP_LABEL) + ' | 시도함 |\n|' + '---|' * (len(tc.SKIP_LABEL) + 2))
    for n in ALL:
        tot = sum(allc[n].values())
        sk = skips_grid[n]
        md.append(f'| {n} | ' + ' | '.join(str(sk.get(k, 0)) for k in tc.SKIP_LABEL) + f' | {tot - sum(sk.values())} |')
    md.append('\n### 4-2. T3 가 고른 σ (격자, 시도한 장)\n')
    md.append('| 구간 | σ=0.4·m | 0.7·m | 1.0·m | 1.4·m | 합 |\n|---|---|---|---|---|---|')
    for lab, s in (('전체', sig_all), ('모듈 1.5~1.8 px', sig_band), ('모듈 ≥ 2.0 px', sig_ge2)):
        tt = sum(s.values())
        md.append(f'| {lab} | ' + ' | '.join(f'{s.get(k, 0)} ({pct(s.get(k, 0), tt):.0f}%)' for k in range(4)) + f' | {tt} |')
    md.append('\n### 4-3. 호출 시간 (ms, 데스크탑 CPU, 한 프로세스·cv2 스레드 1개, 기법별 300장; 참고)\n')
    md.append('| 표본 | 기법 | 평균 | 중앙값 | P95 |\n|---|---|---|---|---|')
    for lab in timing:
        for n in ALL:
            a, b, c = timing[lab][n]
            md.append(f'| {lab} | {n} | {a:.2f} | {b:.2f} | {c:.2f} |')
    md.append('\n※ 이 시간은 데스크탑(Ryzen)이라 보드(Jetson Orin Nano)와 다르다. 보드 시간 관문은 보드가 14b 에서 다시 잰다.')
    md.append(f'\n(실행 {time.strftime("%Y-%m-%d %H:%M")}, 총 {time.time() - t_all:.0f}초)')

    if quick:
        print('\n'.join(md[:40]))
        print('--quick: 결과 파일은 쓰지 않는다')
        return 0
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, 'synth_check.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    with open(os.path.join(OUT_DIR, 'synth_grid.csv'), 'w', encoding='utf-8') as f:
        f.write('m,blur,noise,rot,n,' + ','.join(f'{n}_ok,{n}_mis,{n}_none' for n in ALL) + '\n')
        for r in grid:
            m, b, nz, rt = r['cond']
            n_ = sum(r['cnt']['T1'].values())
            f.write(f'{m},{b},{nz},{rt},{n_},' + ','.join(f"{r['cnt'][n].get('ok', 0)},{r['cnt'][n].get('mis', 0)},{r['cnt'][n].get('none', 0)}" for n in ALL) + '\n')
    with open(os.path.join(OUT_DIR, 'synth_check.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(env=env, check=check_rows, timing=timing, sigma=dict(all=dict(sig_all), band=dict(sig_band), ge2=dict(sig_ge2)),
                       negatives={k: {n: dict(c) for n, c in v.items()} for k, v in negs.items()}), f, ensure_ascii=False, indent=1, default=str)
    print('쓴 파일:', os.path.join(OUT_DIR, 'synth_check.md'))
    return 0


if __name__ == '__main__':
    mp.freeze_support()
    sys.exit(main())
