#!/usr/bin/env python3
"""E14 14b-3 합성 오수락 (계획서 2절 "오수락 관문", 14b 3번). 정확도만 잰다(해독 시간은 이 실행에서 쓰지 않는다).

양성 108,000장(540조건 x 200장, 시드 20261216)과 음성 120,000장(SHELF·LEN·EAN·TEXT·STRIPE 각 2만 + CUT 1만 + TWO 1만, 시드 20261217)은 **E13 13b 와 같은 이미지**다.
E13 의 e13_synth.py 와 같은 시드·같은 생성 순서로 다시 만든다(해독기가 난수를 쓰지 않으므로 같은 이미지). 기법 T1·T2·T3·T4 와 참고 행 T0 를 모두 같은 이미지에 돌린다.
대조군 Zr 의 값은 E13 13b 기록(results/e13/synth/*.pkl 의 zz = 같은 합성 이미지에 zxing up4,clahe)에서 같은 정의로 센다. 동일성 점검: ti % 10 == 0 인 작업에서 내 zxing up4,clahe 결과와 E13 의 zz,
번호·조건이 같은지 본다.

  run [--procs N]       작업(양성 540 + 음성 500 = 1,040개, 작업마다 200장)을 pool 로 돌려 results/e14/board/synth/*.pkl 에 저장(있으면 건너뜀)
  report                오수락 관문 표 -> results/e14/board/gate_14b3.md, gate_14b3.json (집계는 보드 CPU 만 쓰고 가볍다)
  repeat [--procs N]    ·c 반복 오독 점검(참고, 관문 아님, 8-5절): 양성 오독이 난 장마다 같은 번호·같은 조건으로 새 시드(20261601부터) 이미지 20장을 만들어 같은 틀린 문자열이 다시 나오는 비율
사용: venv-dbr/bin/python exp/tech_b_synth.py run --procs 4
"""
import argparse
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import synth_gen as sg  # noqa: E402
import tech_common as tc  # noqa: E402
import tech_b_lib as B  # noqa: E402
import e13_synth as E  # noqa: E402  (시드·조건·작업 목록만 가져온다. 해독은 하지 않는다)

OUT = ROOT / 'results/e14/board'
SYN = OUT / 'synth'
NAMES = ('T0', 'T1', 'T2', 'T3', 'T4')
SEED_REPEAT = 20261601
N_REPEAT = 20
FRAMES = 4337
_R = None


def _init():
    global _R
    cv2.setNumThreads(1)
    try:                                      # ZBar 의 C 경고(체크섬 어서션)가 stderr 로 쏟아지지 않게 한다
        os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
    except OSError:
        pass
    from tech_t1_signal import T1Reader
    from tech_t2_vote import T2Reader
    from tech_t3_deblur import T3Reader
    _R = dict(T0=B.T0Reader(), T1=T1Reader(), T2=T2Reader('vote'), T3=T3Reader(), T4=B.T4Reader(True))


def read_all(img, names=NAMES):
    r = {}
    for n in names:
        rd = _R[n]
        out = rd.read(img)
        extra = None
        if n == 'T2':
            extra = rd.last_info.get('status')
        elif n == 'T3':
            extra = rd.last_info.get('sigma_k')
        r[n] = (tuple(sorted({t for _f, t, _p in out})), rd.last_skip, extra)
    return r


def zr_mine(img):
    return tuple(sorted({b.text for b in tc.zx_read(B.pre_up4_clahe(img)) if b.text}))


def gen_task(kind, ti):
    """e13_synth._task 와 같은 이미지 생성(해독은 호출자가). yield (i, cond, truth, img, meta)"""
    if kind == 'POS':
        m, blur, noise, rot = E.CONDS[ti]
        rng = np.random.default_rng(np.random.SeedSequence([E.SEED_POS, ti]))
        for i in range(E.PER_COND):
            num = sg.rand_number(rng)
            img = sg.make_positive(rng, num, m, blur, noise, rot)
            yield i, (m, blur, noise, rot), [num], img, None
    else:
        rng = np.random.default_rng(np.random.SeedSequence([E.SEED_NEG, E.KIND_ID[kind], ti]))
        for i in range(E.NEG_PER):
            cond = sg.sample_condition(rng)
            img, meta = sg.make_negative(rng, kind, *cond)
            yield i, cond, list(meta['texts']), img, meta


def _task(args):
    kind, ti = args
    f = SYN / f'{kind}_{ti:04d}.pkl'
    if f.exists():
        return str(f), 0.0
    t0 = time.time()
    recs = []
    for i, cond, truth, img, meta in gen_task(kind, ti):
        rec = dict(i=i, cond=cond, truth=truth, r=read_all(img))
        if ti % 10 == 0:
            rec['zr'] = zr_mine(img)
        recs.append(rec)
    tmp = f.with_suffix('.tmp')
    with open(tmp, 'wb') as fh:
        pickle.dump(recs, fh)
    tmp.rename(f)
    return str(f), time.time() - t0


def all_tasks():
    tasks = [('POS', ti) for ti in range(len(E.CONDS))]
    for kind, n in E.NEG_PLAN:
        tasks += [(kind, ti) for ti in range(n)]
    return tasks


def cmd_run(a):
    SYN.mkdir(parents=True, exist_ok=True)
    tasks = all_tasks()
    todo = [t for t in tasks if not (SYN / f'{t[0]}_{t[1]:04d}.pkl').exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f'작업 {len(tasks)}개 중 할 것 {len(todo)}개, 프로세스 {a.procs}', flush=True)
    t0, done = time.time(), 0
    with Pool(a.procs, initializer=_init) as pool:
        for fn, dt in pool.imap_unordered(_task, todo):
            done += 1
            if done % 20 == 0 or done == len(todo):
                el = time.time() - t0
                print(f'  {done}/{len(todo)} {el:.0f}s (남은 시간 약 {el / done * (len(todo) - done):.0f}s)', flush=True)
    print('끝', f'{time.time() - t0:.0f}s')


# ------------------------------------------------------------------ 집계
def cp_upper(x, n, alpha=0.05):
    """Clopper-Pearson 한쪽 95% 상한"""
    from scipy.stats import beta
    return float(beta.ppf(1 - alpha, x + 1, n - x)) if x < n else 1.0


def pos_class(texts, truth):
    if not texts:
        return 'none'
    return 'ok' if all(t == truth[0] for t in texts) else 'mis'


def neg_class(kind, texts, truth):
    """계획서 2절 종류별 정의. none / same(넣은 문자열만 읽음, 오수락 아님) / fa(오수락)"""
    if not texts:
        return 'none'
    if kind in ('EAN', 'TEXT', 'STRIPE', 'CUT'):
        return 'fa'
    return 'same' if all(t in set(truth) for t in texts) else 'fa'


def load_mine():
    out = []
    for f in sorted(SYN.glob('*.pkl')):
        kind, ti = f.name.split('_')[0], int(f.stem.split('_')[1])
        for r in pickle.load(open(f, 'rb')):
            r['kind'], r['ti'] = kind, ti
            out.append(r)
    return out


def tally(recs, getter):
    """getter(rec) -> texts tuple. -> dict(pos=Counter, neg={kind: Counter}, anynum)"""
    pos = Counter()
    neg = defaultdict(Counter)
    for r in recs:
        t = getter(r)
        if t is None:
            continue
        if r['kind'] == 'POS':
            pos[pos_class(t, r['truth'])] += 1
        else:
            c = neg[r['kind']]
            c['n'] += 1
            c[neg_class(r['kind'], t, r['truth'])] += 1
            c['any'] += bool(t)
    return pos, neg


def cmd_report(a):
    mine = load_mine()
    n_pos = sum(1 for r in mine if r['kind'] == 'POS')
    n_neg = len(mine) - n_pos
    print(f'내 기록 {len(mine)}장 (양성 {n_pos}, 음성 {n_neg})')
    # ---- E13 기록(대조군 Zr = zz, 동일성 점검용)
    e13 = {}
    for f in sorted(E.SYN.glob('*.pkl')):
        kind, ti = f.name.split('_')[0], int(f.stem.split('_')[1])
        for r in pickle.load(open(f, 'rb')):
            e13[(kind, ti, r['i'])] = dict(truth=r['truth'], cond=r['cond'], zz=tuple(r['zz']), kind=kind)
    ctrl = [dict(kind=v['kind'], truth=v['truth'], zz=v['zz']) for v in e13.values()]
    # 동일성 점검(ti % 10 == 0 인 작업): 번호·조건·Zr 문자열
    same = Counter()
    for r in mine:
        if 'zr' not in r:
            continue
        e = e13.get((r['kind'], r['ti'], r['i']))
        same['n'] += 1
        if e is None:
            same['missing'] += 1
            continue
        same['truth'] += list(e['truth']) == list(r['truth'])
        same['cond'] += tuple(e['cond']) == tuple(r['cond'])
        same['zz'] += tuple(e['zz']) == tuple(r['zr'])
    rows = {}
    for n in NAMES:
        rows[n] = tally(mine, lambda r, n=n: r['r'][n][0])
    rows['Zr'] = tally(ctrl, lambda r: r['zz'])
    NPOS, NNEG = 108000, 120000
    L = ['# E14 14b-3 합성 오수락 관문 (보드, E13 13b 와 같은 이미지)', '',
         f'- 양성 {n_pos:,}장(540조건 x 200, 시드 20261216), 음성 {n_neg:,}장(시드 20261217). 이 표에 쓴 기록 수가 108,000 / 120,000 이 아니면 아직 덜 돈 것이다.',
         f'- 대조군 Zr = E13 13b 기록의 zz(합성 이미지에 zxing up4,clahe, 방향·소각도 준비 없이). 같은 정의로 센다. E13 기록 {len(ctrl):,}장.',
         f'- 이미지·Zr 동일성(ti % 10 == 0 작업, {same["n"]}장): 번호 같음 {same["truth"]}, 조건 같음 {same["cond"]}, 내 zxing up4,clahe 문자열 = E13 zz {same["zz"]}, E13 기록 없음 {same["missing"]}.',
         '- 오수락 정의(계획서 2절, 8-4절 2번): EAN·TEXT·STRIPE·CUT 는 무엇이든 출력하면 오수락(CUT 에서 원래 번호를 낸 것도 오수락). SHELF·LEN·TWO 는 넣은 문자열에 없는 출력만 오수락. 양성 오독 = 다른 번호로 읽음.',
         '- 기대 오수락 = Clopper-Pearson 한쪽 95% 상한 x k x 4,337. 양성·음성 모두 0.5 이하여야 그 k 의 관문 통과(원 출력). 한 장에서 문자열이 둘 이상 나오면 하나라도 틀린 것이면 오독으로 센다.', '']
    summ = {}
    L += ['## 요약', '', '| 기법 | 양성 정독 | 양성 오독 | 양성 못 읽음 | 양성 오독 상한 | 음성 오수락 합 | 음성 상한 | 기대 오수락 양성 k=1/2/4 | 기대 오수락 음성 k=1/2/4 | 관문 k=1 | k=2 | k=4 |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for n in list(NAMES) + ['Zr']:
        pos, neg = rows[n]
        x = pos['mis']
        fa = sum(neg[k]['fa'] for k in neg)
        up, un = cp_upper(x, NPOS), cp_upper(fa, NNEG)
        ep = [up * k * FRAMES for k in (1, 2, 4)]
        en = [un * k * FRAMES for k in (1, 2, 4)]
        gate = ['통과' if (ep[i] <= 0.5 and en[i] <= 0.5) else '넘음' for i in range(3)]
        summ[n] = dict(pos=dict(pos), fa=fa, up=up, un=un, ep=ep, en=en, gate=gate, neg={k: dict(v) for k, v in neg.items()})
        L.append(f'| {n}{" (참고 행)" if n == "T0" else (" (대조군, E13 기록)" if n == "Zr" else "")} | {pos["ok"]} ({100 * pos["ok"] / NPOS:.1f}%) | {x} | {pos["none"]} | {up:.2e} | {fa} | {un:.2e} | '
                 + ' / '.join(f'{v:.2f}' for v in ep) + ' | ' + ' / '.join(f'{v:.2f}' for v in en) + ' | ' + ' | '.join(gate) + ' |')
    L += ['', '## 음성 종류별 (n, 무엇이든 받아들인 수(E13식, 참고), 오수락(계획서 2절 정의), 넣은 문자열만 읽음(오수락 아님))', '',
          '| 기법 | ' + ' | '.join(['SHELF', 'LEN', 'EAN', 'TEXT', 'STRIPE', 'CUT', 'TWO']) + ' |', '|---|' + '---|' * 7]
    for n in list(NAMES) + ['Zr']:
        neg = rows[n][1]
        L.append(f'| {n} | ' + ' | '.join(f'{neg[k]["n"]}, {neg[k]["any"]}, **{neg[k]["fa"]}**, {neg[k]["same"]}' for k in ['SHELF', 'LEN', 'EAN', 'TEXT', 'STRIPE', 'CUT', 'TWO']) + ' |')
    # 시도 안 함 사유, T2 상태, T3 σ
    L += ['', '## 시도 안 함 사유 (양성 / 음성 장수, 리더가 알려준 것)', '', '| 기법 | 양성 | 음성 |', '|---|---|---|']
    for n in NAMES:
        sp = Counter(r['r'][n][1] for r in mine if r['kind'] == 'POS' and r['r'][n][1])
        sn = Counter(r['r'][n][1] for r in mine if r['kind'] != 'POS' and r['r'][n][1])
        L.append(f'| {n} | {dict(sp)} | {dict(sn)} |')
    t2p = Counter(r['r']['T2'][2] for r in mine if r['kind'] == 'POS' and r['r']['T2'][1] is None)
    t2n = Counter(r['r']['T2'][2] for r in mine if r['kind'] != 'POS' and r['r']['T2'][1] is None)
    sig = Counter(r['r']['T3'][2] for r in mine if r['kind'] == 'POS' and r['r']['T3'][2] is not None)
    sigb = Counter(r['r']['T3'][2] for r in mine if r['kind'] == 'POS' and r['r']['T3'][2] is not None and 1.5 <= r['cond'][0] <= 1.8)
    tot = sum(sig.values()) or 1
    totb = sum(sigb.values()) or 1
    L += ['', f'- T2 상태(시도한 장): 양성 {dict(t2p)}, 음성 {dict(t2n)}',
          f'- T3 가 고른 σ(양성, 0.4·m / 0.7·m / 1.0·m / 1.4·m): 전체 ' + ' / '.join(f'{100 * sig[k] / tot:.0f}%' for k in range(4)) + f' ({tot:,}장), 모듈 1.5~1.8 px ' + ' / '.join(f'{100 * sigb[k] / totb:.0f}%' for k in range(4)) + f' ({totb:,}장)', '']
    # 양성 조건 표(모듈 폭 1.5~1.8 px 칸은 따로)
    L += ['## 양성 정독률 (모듈 폭별 %, 블러 0.5/1.0/1.5/2.0 전체 합)', '', '| 기법 | ' + ' | '.join(f'm={m}' for m in sg.M_GRID) + ' | 1.5~1.8 px |', '|---|' + '---|' * (len(sg.M_GRID) + 1)]
    for n in list(NAMES) + ['Zr']:
        if n == 'Zr':
            cs = [(r['cond'], r['truth'], e13[(r['kind'], r['ti'], r['i'])]['zz']) for r in mine if r['kind'] == 'POS']
        else:
            cs = [(r['cond'], r['truth'], r['r'][n][0]) for r in mine if r['kind'] == 'POS']
        cells = []
        for m in sg.M_GRID:
            s = [(t, tr) for c, tr, t in cs if c[0] == m]
            cells.append(f'{100 * sum(1 for t, tr in s if t and all(x == tr[0] for x in t)) / max(1, len(s)):.1f}')
        sb = [(t, tr) for c, tr, t in cs if 1.5 <= c[0] <= 1.8]
        cells.append(f'{100 * sum(1 for t, tr in sb if t and all(x == tr[0] for x in t)) / max(1, len(sb)):.1f}')
        L.append(f'| {n} | ' + ' | '.join(cells) + ' |')
    (OUT / 'gate_14b3.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    (OUT / 'gate_14b3.json').write_text(json.dumps(dict(summ=summ, same=dict(same), n_pos=n_pos, n_neg=n_neg), ensure_ascii=False), encoding='utf-8')
    print('\n'.join(L))


# ------------------------------------------------------------------ ·c 반복 오독 점검
def _rep_task(args):
    name, ti, i, cond, truth, wrong = args
    m, blur, noise, rot = cond
    hit = 0
    for j in range(N_REPEAT):
        rng = np.random.default_rng(np.random.SeedSequence([SEED_REPEAT, ti, i, j]))
        img = sg.make_positive(rng, truth[0], m, blur, noise, rot)
        r = read_all(img, (name,))
        hit += any(t == wrong for t in r[name][0])
    return dict(name=name, ti=ti, i=i, cond=cond, truth=truth, wrong=wrong, hit=hit)


def cmd_repeat(a):
    mine = load_mine()
    jobs = []
    for r in mine:
        if r['kind'] != 'POS':
            continue
        for n in NAMES:
            t = r['r'][n][0]
            if t and not all(x == r['truth'][0] for x in t):
                for w in t:
                    if w != r['truth'][0]:
                        jobs.append((n, r['ti'], r['i'], r['cond'], r['truth'], w))
    print(f'양성 오독 {len(jobs)}건 -> 각 {N_REPEAT}장 다시 만들기', flush=True)
    res = []
    with Pool(a.procs, initializer=_init) as pool:
        res = list(pool.imap_unordered(_rep_task, jobs, chunksize=1))
    L = ['# E14 14b-3 ·c 반복 오독 점검 (참고, 관문 아님, 8-5절)', '',
         f'- 양성 오독이 난 장마다 같은 번호·같은 조건으로 새 시드({SEED_REPEAT}부터, SeedSequence([{SEED_REPEAT}, 작업, 번호, 반복])) 이미지 {N_REPEAT}장을 만들어 같은 틀린 문자열이 다시 나오는 비율을 센다.',
         '- 결정적 해독이 이웃 프레임에서 같은 오독을 되풀이하면 ·c(같은 자리 2프레임 합의)가 이를 막지 못한다. 실제 이웃 프레임은 이보다 더 닮았으므로 이 비율은 하한이다.', '',
         '| 기법 | 오독 장수 | 다시 만든 장수 | 같은 틀린 문자열이 다시 나온 장 | 비율 | 한 번이라도 다시 나온 원본 장 수 | 원본 장당 최대 반복 |', '|---|---|---|---|---|---|---|']
    for n in NAMES:
        rs = [r for r in res if r['name'] == n]
        tot = len(rs) * N_REPEAT
        h = sum(r['hit'] for r in rs)
        L.append(f'| {n} | {len(rs)} | {tot} | {h} | {100 * h / tot:.1f}% | {sum(1 for r in rs if r["hit"] > 0)} | {max((r["hit"] for r in rs), default=0)} |' if rs else f'| {n} | 0 | 0 | 0 | - | 0 | 0 |')
    L += ['']
    (OUT / 'repeat_14b3.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    (OUT / 'repeat_14b3.json').write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('run')
    r.add_argument('--procs', type=int, default=4)
    r.add_argument('--limit', type=int)
    sp.add_parser('report')
    q = sp.add_parser('repeat')
    q.add_argument('--procs', type=int, default=4)
    a = ap.parse_args()
    {'run': cmd_run, 'report': cmd_report, 'repeat': cmd_repeat}[a.cmd](a)
