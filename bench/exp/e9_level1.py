#!/usr/bin/env python3
"""E9 9b: 1단계 분석 — 기존 기록 18회(6개 설정 x 3회)의 frames.csv / tegrastats.log / summary.json / obs.json 만 읽는다. 보드 측정 없음.
계획서 plans/E9_profile_nd9_20261214.md 단계 2(9b)의 A1~A6. 새로 재지 않으므로 단계별(gray/tile/roi...) 시간은 여기서 알 수 없다(9e).

사용: venv-lab/bin/python exp/e9_level1.py [--out results/e9]
출력: <out>/level1_auto.md (표·판정 줄), <out>/level1_*.csv, <out>/level1_timeline_e7mot1.png, <out>/level1_dec_by_k.png
판정 규칙은 결과를 보기 전에 아래 상수·함수 docstring 에 적어 두었다(계획서 3절 Q1~Q6 포함). 값은 전부 계산하고 손으로 적지 않는다.
"""
import argparse
import glob
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

BENCH = Path(__file__).resolve().parent.parent
CONFIGS = ['nd9_hyb_row2_rm10_w3', 'e7_base', 'e7_obs', 'e7_mot', 'e8_mot', 'e8_live']
FPS = 30.0
TG_DT = 0.5                     # tegrastats --interval 500
Q3_CONTENT, Q3_SYSTEM = 0.7, 0.3  # 계획서 Q3
ANOM_REF_WIN = 30               # A4: 느려진 구간 = 1초(30프레임) 이동평균 qwait 가 '나머지 17회의 같은 값의 최댓값'을 넘는 프레임들
ANOM_MERGE = 30                 # 구간 병합: 떨어진 간격이 30프레임(1초) 이내면 하나로
ANOM_PRE, ANOM_POST = 2.0, 1.0  # tegrastats 비교 구간 = 느려진 구간 시작 2초 전 ~ 끝 1초 뒤
BASE_GUARD = 5.0                # 기준(평소) 표본 = 모든 느려진 구간에서 5초 넘게 떨어진 표본
PLAN_TABLE = {                  # 계획서 2절 표(계획 세션이 계산한 값). 검산용. (P95, wait, qwait, dec, lag, tail wait, tail qwait, tail dec) 의 (min, max) 문자열
    'nd9_hyb_row2_rm10_w3': ('84.1~84.8', '0.27', '0.36~0.37', '64.3~64.5', '65.0~65.1', '0.5', '1.6~1.9', '88.7~89.3'),
    'e7_base': ('84.8~90.1', '0.27~0.35', '0.38~0.68', '64.5~66.4', '65.2~67.4', '0.6~0.7', '2.1~6.6', '89.5~95.3'),
    'e7_obs': ('84.9~86.0', '0.29', '0.38~0.43', '64.6~64.9', '65.3~65.7', '0.5~0.6', '1.8~2.4', '90.0~91.6'),
    'e7_mot': ('95.3~111.3', '7.5~8.0', '0.5~3.2', '66.4~69.1', '74.4~80.3', '8.8~11.7', '3.5~54.3', '93.1~111.9'),
    'e8_mot': ('94.1~97.6', '7.5~7.6', '0.5~0.6', '66.2~66.8', '74.2~75.0', '8.4~9.1', '2.9~5.0', '91.5~95.1'),
    'e8_live': ('93.9~95.7', '7.5', '0.5~0.6', '66.1~66.4', '74.1~74.5', '8.4~8.6', '2.9~4.7', '91.4~92.9'),
}
COLS = ['P95', 'wait', 'qwait', 'dec', 'lag', 'tail_wait', 'tail_qwait', 'tail_dec']
INK, INK2, GRID = '#191919', '#666666', '#e3e3e3'
BLUE, ORANGE, GRAY, AQUA = '#257de0', '#f47230', '#8a8a8a', '#00b894'
avail = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(n for n in ('Noto Sans CJK KR', 'Noto Sans CJK JP', 'NanumGothic', 'DejaVu Sans') if n in avail)
plt.rcParams.update({'font.family': FONT, 'axes.unicode_minus': False, 'font.size': 8, 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6})

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=str(BENCH / 'results/e9'))
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- 읽기
def parse_tegrastats(path):
    rows = []
    for ln in Path(path).read_text().splitlines():
        m = re.search(r'CPU \[([^\]]+)\]', ln)
        if not m:
            continue
        cores = [c for c in m.group(1).split(',') if 'off' not in c]
        util = [int(c.split('%')[0]) for c in cores]
        clk = [int(c.split('@')[1]) for c in cores]
        g = lambda pat: float(re.search(pat, ln).group(1)) if re.search(pat, ln) else np.nan
        rows.append(dict(ram=g(r'RAM (\d+)/'), cpu=np.mean(util), clk_mean=np.mean(clk), clk_min=min(clk), clk_max=max(clk),
                         gr3d=g(r'GR3D_FREQ (\d+)%'), tj=g(r'tj@([\d.]+)C'), vdd_in=g(r'VDD_IN (\d+)mW'), util=util, clk=clk))
    df = pd.DataFrame(rows)
    df['t'] = np.arange(len(df)) * TG_DT   # 초 단위 시각 스탬프만 있어(줄 2개/초) 줄 번호 x 0.5 s 를 쓴다. 측정 시작과의 어긋남은 약 1초 이내로 본다
    return df


def load_runs():
    runs = []
    for n in CONFIGS:
        for i, d in enumerate(sorted(glob.glob(str(BENCH / f'results/exp/{n}/rep*/')))):
            d = Path(d)
            fr = pd.read_csv(d / 'frames.csv')
            assert (fr.k.values == np.arange(len(fr))).all(), f'{d}: frames.csv 의 k 가 0..N-1 이 아니다'
            summ = json.load(open(d / 'summary.json'))
            obs = json.load(open(d / 'obs.json')) if (d / 'obs.json').exists() else None
            mot = pd.read_csv(d / 'motion.csv') if (d / 'motion.csv').exists() else None
            tgf = parse_tegrastats(d / 'tegrastats.log')
            n_all = len(tgf)
            tgf = tgf[tgf.t <= summ['duration_s']].reset_index(drop=True)  # 측정 끝 뒤 0.6초 대기 중의 유휴 표본(CPU 0%)은 뺀다
            runs.append(dict(cfg=n, rep=i + 1, dir=d, name=f'{n}-{i + 1}', fr=fr, summ=summ, obs=obs, mot=mot, tg=tgf, tg_dropped=n_all - len(tgf)))
    return runs


runs = load_runs()
assert len(runs) == 18, len(runs)
NK = len(runs[0]['fr'])
md = []
P = md.append


def fmt(v, d=1):
    return f'{v:.{d}f}'


def tbl(header, rows_):
    P('| ' + ' | '.join(header) + ' |')
    P('|' + '|'.join(['---'] * len(header)) + '|')
    for r in rows_:
        P('| ' + ' | '.join(str(x) for x in r) + ' |')
    P('')


# ---------------------------------------------------------------- A1: lag 분해
a1 = []
for r in runs:
    f = r['fr']
    p95 = float(np.percentile(f.lag, 95))
    tail = f[f.lag >= p95]
    rest = f.lag - f.wait - f.qwait - f.dec_cpu
    r['p95'] = p95
    r['tail_idx'] = tail.index.values
    a1.append(dict(run=r['name'], cfg=r['cfg'], rep=r['rep'], n=len(f), P95=p95, P95_summary=r['summ']['lag_p95_ms'],
                   wait=f.wait.mean(), qwait=f.qwait.mean(), dec=f.dec_cpu.mean(), rest=rest.mean(), lag=f.lag.mean(),
                   n_tail=len(tail), tail_wait=tail.wait.mean(), tail_qwait=tail.qwait.mean(), tail_dec=tail.dec_cpu.mean(),
                   tail_rest=(tail.lag - tail.wait - tail.qwait - tail.dec_cpu).mean(), tail_lag=tail.lag.mean(),
                   dec_share=f.dec_cpu.mean() / f.lag.mean() * 100, dec0=int((f.dec_cpu == 0).sum())))
A1 = pd.DataFrame(a1)
A1.to_csv(OUT / 'level1_a1_lag_decomp.csv', index=False, float_format='%.3f')
P('## A1. lag 분해 (평균과 꼬리 프레임; 꼬리 = 그 회차의 lag >= P95)\n')
P('`rest` = lag − wait − qwait − dec (큐에 넣는 시간, finalize 락 대기 등. 설명 안 되는 부분). 단위 ms.\n')
tbl(['회차', 'P95', 'wait', 'qwait', 'dec', 'rest', 'lag', 'dec/lag %', '꼬리 n', '꼬리 wait', '꼬리 qwait', '꼬리 dec', '꼬리 rest', '꼬리 lag', 'dec=0 프레임'],
    [[x['run'], fmt(x['P95']), fmt(x['wait'], 2), fmt(x['qwait'], 2), fmt(x['dec']), fmt(x['rest'], 2), fmt(x['lag']), fmt(x['dec_share']), x['n_tail'],
      fmt(x['tail_wait']), fmt(x['tail_qwait']), fmt(x['tail_dec']), fmt(x['tail_rest'], 2), fmt(x['tail_lag']), x['dec0']] for x in a1])
bad = A1[(A1.P95 - A1.P95_summary).abs() > 0.05]
P(f'- frames.csv 로 다시 계산한 P95 가 summary.json 의 `lag_p95_ms` 와 0.05 ms 넘게 다른 회차: {len(bad)}개' + (f' ({", ".join(bad.run)})' if len(bad) else ' (frames.csv 값은 소수 둘째 자리로 반올림돼 있다)') + '\n')

P('### 계획서 2절 표 검산 (설정별 3회의 최솟값~최댓값을 계획서와 같은 자리 수로 반올림해 비교)\n')
vals = {'P95': 'P95', 'wait': 'wait', 'qwait': 'qwait', 'dec': 'dec', 'lag': 'lag', 'tail_wait': 'tail_wait', 'tail_qwait': 'tail_qwait', 'tail_dec': 'tail_dec'}
chk_rows, mism = [], []
for cfg in CONFIGS:
    sub = A1[A1.cfg == cfg]
    line = [cfg]
    for col, plan in zip(COLS, PLAN_TABLE[cfg]):
        lo_s, hi_s = (plan.split('~') + [plan])[:2]
        dec_ = len(lo_s.split('.')[1]) if '.' in lo_s else 0
        mine = (round(sub[vals[col]].min(), dec_), round(sub[vals[col]].max(), dec_))
        theirs = (float(lo_s), float(hi_s))
        ok = abs(mine[0] - theirs[0]) < 1e-9 and abs(mine[1] - theirs[1]) < 1e-9
        if not ok:
            mism.append(f'{cfg} {col}: 계획서 {plan} / 이번 계산 {mine[0]}~{mine[1]}')
        mine_s = f'{mine[0]:.{dec_}f}' + ('' if mine[0] == mine[1] else f'~{mine[1]:.{dec_}f}')
        line.append(f'{mine_s} ({"일치" if ok else "불일치: 계획서 " + plan})')
    chk_rows.append(line)
tbl(['설정'] + COLS, chk_rows)
P(f'- 검산 결과: 48칸 중 불일치 {len(mism)}칸' + ('. ' + '; '.join(mism) if mism else ' (모두 일치)') + '\n')

# 설정별 요약(평균 +- 범위)
P('### 설정별 평균(3회 평균) — H1 용\n')
g = A1.groupby('cfg', sort=False)
tbl(['설정', 'lag 평균', 'dec 평균', 'dec/lag %', 'wait 평균', 'qwait 평균', 'rest 평균', '꼬리 dec 평균', '꼬리 lag 평균'],
    [[c, fmt(g.get_group(c).lag.mean()), fmt(g.get_group(c).dec.mean()), fmt(g.get_group(c).dec_share.mean()), fmt(g.get_group(c).wait.mean(), 2),
      fmt(g.get_group(c).qwait.mean(), 2), fmt(g.get_group(c).rest.mean(), 2), fmt(g.get_group(c).tail_dec.mean()), fmt(g.get_group(c).tail_lag.mean())] for c in CONFIGS])
h1_all = bool((A1.dec_share >= 85).all())
h1_tail = bool(((A1.tail_dec > A1.tail_wait) & (A1.tail_dec > A1.tail_qwait)).all())
h1_tailmax = bool(((A1.tail_dec - A1.tail_dec.min()) >= 0).all())
P(f'- **H1 판정 규칙**: 18회 모두에서 dec/lag >= 85% 이고, 꼬리 프레임에서 dec 가 wait·qwait 보다 크면 "확인". → dec/lag 최소 {A1.dec_share.min():.1f}% (최대 {A1.dec_share.max():.1f}%), 꼬리에서 dec 가 가장 큰 회차 {int(((A1.tail_dec > A1.tail_wait) & (A1.tail_dec > A1.tail_qwait)).sum())}/18 → **{"확인" if h1_all and h1_tail else "일부만 확인"}**\n')

# Q2(lag 성분 수준): 꼬리 프레임 평균 − 전체 평균. 가장 큰 성분을 꼬리 원인으로 적는다(단계별 gray/tile/roi... 은 9e)
P('### Q2 (lag 성분 수준): 꼬리 프레임 평균에서 전체 평균을 뺀 값\n')
q2rows = []
for c in CONFIGS:
    sub = A1[A1.cfg == c]
    inc = {k_: (sub['tail_' + k_] - sub[k_]).mean() for k_ in ('wait', 'qwait', 'dec')}
    tot = sum(inc.values())
    top = max(inc, key=inc.get)
    q2rows.append([c, fmt(inc['wait'], 1), fmt(inc['qwait'], 1), fmt(inc['dec'], 1), fmt(inc['dec'] / tot * 100, 0), top])
tbl(['설정', '꼬리−전체: wait ms', 'qwait ms', 'dec ms', 'dec 몫 %(세 성분 증가분 합 기준)', '가장 큰 성분'], q2rows)
P('- 위 증가분은 lag 의 성분(wait, qwait, dec) 수준이다. dec 안에서 어느 단계(gray, tile, roi_find, roi_dec…)가 커지는지는 이번 기록으로 알 수 없고 9e 에서 본다.\n')

# ---------------------------------------------------------------- A2: 같은 k 의 dec 를 실행끼리 비교
dec_mat = np.vstack([r['fr'].dec_cpu.values for r in runs])
n = len(runs)
rho = np.full((n, n), np.nan)
for i in range(n):
    for j in range(n):
        m_ = (dec_mat[i] > 0) & (dec_mat[j] > 0)
        rho[i, j] = spearmanr(dec_mat[i][m_], dec_mat[j][m_])[0]
names = [r['name'] for r in runs]
pd.DataFrame(rho, index=names, columns=names).to_csv(OUT / 'level1_a2_spearman_dec.csv', float_format='%.4f')
iu = np.triu_indices(n, 1)
pairs = rho[iu]
within = [(i, j) for i in range(n) for j in range(i + 1, n) if runs[i]['cfg'] == runs[j]['cfg']]
adj = [(i, j) for (i, j) in within if runs[j]['rep'] - runs[i]['rep'] == 1]
mot1 = names.index('e7_mot-1')
P('## A2. 같은 프레임 k 의 dec 를 실행끼리 비교한 Spearman ρ (Q3)\n')
P('두 회차 모두에서 dec > 0(작업이 버려지지 않은 프레임)인 k 만 쓴다. 18x18 행렬은 `level1_a2_spearman_dec.csv`.\n')
tbl(['묶음', '쌍 수', '최솟값', '중앙값', '최댓값'],
    [['전체(18회 중 2회)', len(pairs), fmt(pairs.min(), 3), fmt(np.median(pairs), 3), fmt(pairs.max(), 3)],
     ['같은 설정 안(3회끼리)', len(within), fmt(min(rho[i, j] for i, j in within), 3), fmt(np.median([rho[i, j] for i, j in within]), 3), fmt(max(rho[i, j] for i, j in within), 3)],
     ['이웃한 회차끼리(r1-r2, r2-r3)', len(adj), fmt(min(rho[i, j] for i, j in adj), 3), fmt(np.median([rho[i, j] for i, j in adj]), 3), fmt(max(rho[i, j] for i, j in adj), 3)],
     ['e7_mot-1 대 나머지 17회', n - 1, fmt(min(rho[mot1, j] for j in range(n) if j != mot1), 3), fmt(np.median([rho[mot1, j] for j in range(n) if j != mot1]), 3), fmt(max(rho[mot1, j] for j in range(n) if j != mot1), 3)]])
med = float(np.median(pairs))
q3 = '내용' if med >= Q3_CONTENT else ('시스템' if med <= Q3_SYSTEM else '혼합')
P(f'- **Q3 판정 규칙**: ρ >= {Q3_CONTENT} 이면 내용, <= {Q3_SYSTEM} 이면 시스템, 사이면 혼합. 전체 쌍의 중앙값으로 판정하고 최솟값도 같이 적는다. → 중앙값 {med:.3f}, 최솟값 {pairs.min():.3f}, 0.7 미만인 쌍 {int((pairs < Q3_CONTENT).sum())}개 → **{q3}**\n')
P(f'- 이웃한 회차끼리: 중앙값 {np.median([rho[i, j] for i, j in adj]):.3f} (계획서 H2: 0.92~0.94), e7_mot-1 과 e7_mot-2: {rho[mot1, names.index("e7_mot-2")]:.3f} (계획서: 0.86)\n')

# 보조: 느린 흐름(영상 내용이 서서히 바뀌는 것)을 빼고도 같은 k 끼리 닮는가 — 각 회차 dec 에서 31프레임 이동중앙값을 뺀 값(고주파 성분)으로 다시 계산
hp = np.vstack([pd.Series(np.where(d_ > 0, d_, np.nan)).sub(pd.Series(np.where(d_ > 0, d_, np.nan)).rolling(31, center=True, min_periods=11).median()).values for d_ in dec_mat])
rho_hp = []
for i, j in zip(*iu):
    m_ = ~np.isnan(hp[i]) & ~np.isnan(hp[j])
    rho_hp.append(spearmanr(hp[i][m_], hp[j][m_])[0])
rho_hp = np.array(rho_hp)
P(f'- 보조(느린 흐름 제거): 각 회차 dec 에서 31프레임(1초) 이동중앙값을 뺀 값으로 같은 비교를 하면 153쌍의 ρ 는 최솟값 {rho_hp.min():.3f}, 중앙값 {np.median(rho_hp):.3f}, 최댓값 {rho_hp.max():.3f}.\n')

# ---------------------------------------------------------------- A3: 꼬리 프레임이 영상의 어디에 몰리나
ev_dirs = sorted(glob.glob(str(BENCH / 'results/exp/e8_live/rep*/events.jsonl')))
labels_all = []
for p in ev_dirs:
    labels_all.append([(e['k'], e['shelf']) for e in map(json.loads, open(p, encoding='utf-8')) if e.get('ev') == 'label'])
labels = labels_all[-1]
same_labels = all(l == labels for l in labels_all)
lab_k = np.array([k for k, _ in labels])
lab_n = [s for _, s in labels]


def shelf_of(k):
    i = int(np.searchsorted(lab_k, k, side='right')) - 1
    return lab_n[i] if i >= 0 else '(라벨 전)'


shelf = np.array([shelf_of(k) for k in range(NK)])
BIN = 150  # 5초
bins = np.arange(NK) // BIN
tail_cnt = np.zeros(NK)
for r in runs:
    tail_cnt[r['tail_idx']] += 1
dec_ok = np.where(dec_mat > 0, dec_mat, np.nan)
dec_k = np.nanmean(dec_ok, axis=0)
obs_runs = [r for r in runs if r['obs'] is not None]
ncode = np.zeros((len(obs_runs), NK))
for a, r in enumerate(obs_runs):
    for _, lst in r['obs'].items():
        for kk, _, _ in lst:
            ncode[a, kk] += 1
nc_k = ncode.mean(axis=0)
mot1_tail = np.zeros(NK)
mot1_tail[runs[mot1]['tail_idx']] = 1
P('## A3. 꼬리 프레임이 영상의 어디에 몰리나\n')
P(f'서가 구간 = E8 `events.jsonl`의 label 이벤트가 처음 뜬 프레임부터 다음 label 전까지(e8_live 3회의 label 이벤트가 서로 {"같다" if same_labels else "다르다"}). 첫 label(k={lab_k[0]}) 전은 "(라벨 전)". 꼬리 프레임 수는 18회 합이다(회차마다 약 {int(np.mean([len(r["tail_idx"]) for r in runs]))}개).\n')
rowsA3 = []
tot_tail = tail_cnt.sum()
for s in ['(라벨 전)'] + lab_n:
    m_ = shelf == s
    if not m_.any():
        continue
    rowsA3.append([s, int(np.where(m_)[0].min()), int(np.where(m_)[0].max()), int(m_.sum()), int(tail_cnt[m_].sum()), fmt(tail_cnt[m_].sum() / tot_tail * 100),
                   fmt(m_.sum() / NK * 100), fmt(tail_cnt[m_].sum() / tot_tail / (m_.sum() / NK), 2), fmt(np.nanmean(dec_k[m_])), fmt(nc_k[m_].mean(), 2)])
tbl(['서가 구간', '시작 k', '끝 k', '프레임 수', '꼬리 프레임(18회 합)', '꼬리 몫 %', '프레임 몫 %', '꼬리 몫/프레임 몫', '평균 dec ms', '프레임당 읽은 코드(obs 12회 평균)'], rowsA3)
bin_df = pd.DataFrame(dict(bin=np.arange(bins.max() + 1)))
bin_df['k_from'] = bin_df.bin * BIN
bin_df['k_to'] = np.minimum(bin_df.bin * BIN + BIN - 1, NK - 1)
bin_df['shelf'] = [shelf[k] for k in bin_df.k_from]
bin_df['tail18'] = [tail_cnt[bins == b].sum() for b in bin_df.bin]
bin_df['tail_e7mot1'] = [mot1_tail[bins == b].sum() for b in bin_df.bin]
bin_df['dec_mean'] = [np.nanmean(dec_k[bins == b]) for b in bin_df.bin]
bin_df['ncode'] = [nc_k[bins == b].mean() for b in bin_df.bin]
bin_df.to_csv(OUT / 'level1_a3_bins.csv', index=False, float_format='%.3f')
top = bin_df.sort_values('tail18', ascending=False).head(8)
P('꼬리 프레임이 가장 많은 5초(150프레임) 구간 8개:\n')
tbl(['k 범위', '서가 구간(시작 k 기준)', '꼬리 프레임(18회 합)', '그중 e7_mot-1', '평균 dec ms', '프레임당 읽은 코드'],
    [[f'{int(x.k_from)}~{int(x.k_to)}', x.shelf, int(x.tail18), int(x.tail_e7mot1), fmt(x.dec_mean), fmt(x.ncode, 2)] for x in top.itertuples()])
top_share = top.tail18.sum() / tot_tail * 100
P(f'- 위 8개 구간(전체 {len(bin_df)}개 중, 프레임 몫 {8 * BIN / NK * 100:.0f}%)이 꼬리 프레임의 {top_share:.0f}%를 차지한다.\n')
rho_nc, p_nc = spearmanr(dec_k, nc_k)
rho_nc_runs = [spearmanr(r['fr'].dec_cpu.values[r['fr'].dec_cpu.values > 0], ncode[a][r['fr'].dec_cpu.values > 0])[0] for a, r in enumerate(obs_runs)]
P(f'- 프레임당 읽은 코드 수(obs 12회 평균)와 평균 dec(18회 평균, k 별)의 Spearman ρ = {rho_nc:.3f}. 회차별로 보면 {min(rho_nc_runs):.3f}~{max(rho_nc_runs):.3f}.\n')
cnt_rows = []
nc_one = ncode.mean(axis=0)
for lo, hi, lab in [(0, 0.001, '0개'), (0.001, 1.5, '약 1개 이하(평균 코드 수 0~1.5)'), (1.5, 2.5, '1.5~2.5'), (2.5, 99, '2.5 이상')]:
    m_ = (nc_one >= lo) & (nc_one < hi)
    if m_.any():
        cnt_rows.append([lab, int(m_.sum()), fmt(np.nanmean(dec_k[m_])), fmt(np.nanpercentile(dec_k[m_], 95))])
tbl(['읽은 코드 수 구간(obs 12회 평균)', '프레임 수', '평균 dec ms', 'dec P95 ms'], cnt_rows)

# ---------------------------------------------------------------- A4: e7_mot 1회차 시간선 (Q5)
r1 = runs[mot1]
others = [r for r in runs if r is not r1]


def roll_q(r):
    return r['fr'].qwait.rolling(ANOM_REF_WIN, center=True, min_periods=ANOM_REF_WIN // 2).mean()


ref_max = max(roll_q(r).max() for r in others)
rq1 = roll_q(r1)
flag = (rq1 > ref_max).values
segs = []
for k in np.where(flag)[0]:
    if segs and k - segs[-1][1] <= ANOM_MERGE:
        segs[-1][1] = k
    else:
        segs.append([k, k])
P('## A4. e7_mot 1회차 시간선 (Q5)\n')
P(f'**느려진 구간의 정의(결과를 보기 전에 정함)**: e7_mot-1 에서 qwait 의 1초(30프레임) 이동평균이 "나머지 17회 어느 곳에서든의 같은 값의 최댓값({ref_max:.1f} ms)"을 넘는 프레임들. 간격 {ANOM_MERGE}프레임 이내는 하나로 합친다.\n')
P(f'**Q5 후보 규칙(결과를 보기 전에 정함)**: tegrastats 표본(0.5초)을 시각 = 줄 번호 x 0.5 s 로 놓고, 느려진 구간 [시작 −{ANOM_PRE:.0f}s, 끝 +{ANOM_POST:.0f}s]의 평균이 같은 회차의 "평소" 표본(모든 느려진 구간에서 {BASE_GUARD:.0f}초 넘게 떨어진 표본)의 [1%, 99%] 분위수 범위 밖이면 그 지표를 후보로 적는다. 범위 안이면 변화 없음. 아무 지표도 범위 밖이 아니면 "미확인". 시각 어긋남(줄 번호 기준)은 약 1초 이내다.\n')
if not segs:
    P('- 느려진 구간이 없다(규칙을 만족하는 프레임 없음).\n')
a4_rows = []
CTRL = [runs[names.index('e7_mot-2')], runs[names.index('e7_mot-3')]]
METRICS = [('ram', 'RAM 사용 MB', True), ('cpu', '코어 평균 CPU %', True), ('clk_mean', '코어 평균 클럭 MHz', True), ('clk_min', '가장 낮은 코어 클럭 MHz', True),
           ('tj', 'tj °C', True), ('gr3d', 'GR3D %', True), ('vdd_in', 'VDD_IN mW (전력, 결과값이라 후보 규칙 밖)', False)]
seg_t = [(a_ / FPS, b_ / FPS) for a_, b_ in segs]


def stats_for(run, t0, t1):
    """그 회차의 tegrastats 에서: 구간 평균, 평소 표본의 [P1,P99], 후보 여부. 평소 = 모든 느려진 구간(시각 기준)에서 BASE_GUARD 초 넘게 떨어진 표본(측정 구간 안만)."""
    g_ = run['tg']
    sel_ = (g_.t >= t0 - ANOM_PRE) & (g_.t <= t1 + ANOM_POST)
    base_ = g_[(g_.t < min(a for a, _ in seg_t) - BASE_GUARD) | (g_.t > max(b for _, b in seg_t) + BASE_GUARD)]
    out_ = {}
    for col, _, _ in METRICS:
        v = g_[col][sel_].mean()
        lo, hi = base_[col].quantile(0.01), base_[col].quantile(0.99)
        out_[col] = (v, base_[col].mean(), lo, hi, bool(v < lo or v > hi), g_[col][sel_].max(), '위' if v > hi else ('아래' if v < lo else ''))
    return out_, int(sel_.sum()), len(base_)


for si, (k0, k1) in enumerate(segs, 1):
    t0, t1 = k0 / FPS, k1 / FPS
    fseg = r1['fr'].iloc[k0:k1 + 1]
    same_k_others = np.nanmean(dec_ok[[i for i in range(n) if i != mot1]][:, k0:k1 + 1])
    same_k_mot = np.nanmean(dec_ok[[names.index('e7_mot-2'), names.index('e7_mot-3')]][:, k0:k1 + 1])
    st1, nsel1, nbase1 = stats_for(r1, t0, t1)
    stc = [stats_for(c, t0, t1) for c in CTRL]
    P(f'### 구간 {si}: k {k0}~{k1} ({t0:.1f}~{t1:.1f} s, {k1 - k0 + 1}프레임; tegrastats 비교 표본 {nsel1}개, 평소 표본 {nbase1}개)\n')
    P('각 칸 = 구간 평균 / 그 회차 평소 [P1, P99]. **후보?** 는 구간 평균이 그 회차 자신의 평소 범위 밖인가. 오른쪽 두 열은 **대조**: e7_mot-2·3 의 같은 시각 구간에 같은 규칙을 적용한 값(그 회차 자신의 평소와 비교; 이 구간은 둘 다 느려지지 않았다).\n')
    tbl(['지표', 'e7_mot-1 구간 평균', 'e7_mot-1 평소 [P1, P99]', 'e7_mot-1 후보?', 'e7_mot-1 구간 최댓값', 'e7_mot-2 구간 평균 / 평소 [P1, P99] / 범위 밖? / 구간 최댓값', 'e7_mot-3 구간 평균 / 평소 [P1, P99] / 범위 밖? / 구간 최댓값'],
        [[lab, fmt(st1[col][0]), f'[{st1[col][2]:.1f}, {st1[col][3]:.1f}]', (f'예({st1[col][6]})' if st1[col][4] else '아니오') if cd else '-', fmt(st1[col][5])] +
         [f'{c[0][col][0]:.1f} / [{c[0][col][2]:.1f}, {c[0][col][3]:.1f}] / {"예(" + c[0][col][6] + ")" if c[0][col][4] else "아니오"} / 최대 {c[0][col][5]:.1f}' for c in stc]
         for col, lab, cd in METRICS])
    cand = [f"{lab}({st1[col][6]})" for col, lab, cd in METRICS if cd and st1[col][4]]
    cand_ctrl = [[f"{lab}({c[0][col][6]})" for col, lab, cd in METRICS if cd and c[0][col][4]] for c in stc]
    P(f'- 이 구간 프레임: qwait 평균 {fseg.qwait.mean():.1f} ms (최대 {fseg.qwait.max():.1f}), dec 평균 {fseg.dec_cpu.mean():.1f} ms (최대 {fseg.dec_cpu.max():.1f}), lag 평균 {fseg.lag.mean():.1f} (최대 {fseg.lag.max():.1f}), 버려진 job(dec=0) {int((fseg.dec_cpu == 0).sum())}개')
    P(f'- 같은 k 구간의 dec 평균: 나머지 17회 {same_k_others:.1f} ms, e7_mot-2·3 {same_k_mot:.1f} ms → e7_mot-1 은 같은 내용에서 dec 가 {fseg.dec_cpu[fseg.dec_cpu > 0].mean() / same_k_others:.2f}배(17회 평균 대비). 즉 내용 때문이 아니라 실행 환경이 느려진 구간이다')
    P(f'- **Q5 후보(규칙 적용)**: {", ".join(cand) if cand else "없음 → 미확인"}')
    P(f'- 대조(같은 시각, 같은 규칙): e7_mot-2 범위 밖 {", ".join(cand_ctrl[0]) or "없음"}; e7_mot-3 범위 밖 {", ".join(cand_ctrl[1]) or "없음"}')
    # RAM·CPU 가 평소 범위를 처음 벗어나 계속 머문 시각(느려진 구간 시작과의 선후)
    for col, lab in [('ram', 'RAM'), ('cpu', 'CPU%')]:
        g_ = r1['tg']
        base_ = g_[(g_.t < min(a for a, _ in seg_t) - BASE_GUARD) | (g_.t > max(b for _, b in seg_t) + BASE_GUARD)]
        hi_ = base_[col].quantile(0.99)
        above = (g_[col] > hi_).values
        # 마지막으로 평소 상한 아래에 있던 표본 다음 표본부터 끝까지 계속 위(없으면 -)
        idx_below = np.where(~above)[0]
        t_on = g_.t.values[idx_below[-1] + 1] if len(idx_below) and idx_below[-1] + 1 < len(g_) else None
        P(f'- {lab}: 평소 상한(P99) {hi_:.1f} 를 넘어 끝까지 머문 시작 시각 ' + (f'{t_on:.1f} s (느려진 구간 시작 {t0:.1f} s보다 {t0 - t_on:+.1f} s 앞)' if t_on is not None else '없음'))
    P('')
    a4_rows.append(dict(seg=si, k0=k0, k1=k1, cand=cand))
P(f'- e7_mot-1 전체 느려진 프레임 수: {int(flag.sum())} (1초 이동평균 qwait > {ref_max:.1f} ms), 구간 수 {len(segs)}\n')
p95_wo = np.percentile(r1['fr'].lag.drop(index=np.where(flag)[0]), 95) if flag.any() else np.nan
P(f'- 참고: e7_mot-1 에서 느려진 프레임을 빼고 다시 구한 lag P95 = {p95_wo:.1f} ms (원래 {r1["p95"]:.1f}). 다른 e7_mot 회차 P95: {", ".join(fmt(runs[names.index(f"e7_mot-{i}")]["p95"]) for i in (2, 3))}\n')
h4_tail = A1.set_index('run').loc['e7_mot-1', 'tail_qwait']
h4_other = A1[A1.run != 'e7_mot-1'].tail_qwait.max()
P(f'- **H4 판정 규칙**: e7_mot-1 의 꼬리 qwait 가 나머지 17회 꼬리 qwait 최댓값의 3배 이상이면 "큐가 밀림 확인". → e7_mot-1 {h4_tail:.1f} ms, 나머지 최댓값 {h4_other:.1f} ms ({h4_tail / h4_other:.1f}배) → **{"확인" if h4_tail >= 3 * h4_other else "미확인"}**. 해독이 느려진 이유(왜)는 Q5 후보 표로만 본다.\n')

# ---- A4 보조: 같은 시각의 시스템 저널(journalctl, 조회만). tegrastats 첫 줄 시각(초 단위)을 실행 시작으로 본다(어긋남 약 1초) ----
import datetime as dt  # noqa: E402
import subprocess  # noqa: E402


def journal_events(run):
    ln = (run['dir'] / 'tegrastats.log').read_text().splitlines()
    pt = lambda l: dt.datetime.strptime(re.match(r'(\d\d)-(\d\d)-(\d{4}) (\d\d:\d\d:\d\d)', l).expand(r'\3-\1-\2 \4'), '%Y-%m-%d %H:%M:%S')
    t0_, t1_ = pt(ln[0]), pt(ln[-1])
    out_ = subprocess.run(['journalctl', '--since', t0_.strftime('%Y-%m-%d %H:%M:%S'), '--until', (t1_ + dt.timedelta(seconds=1)).strftime('%Y-%m-%d %H:%M:%S'),
                           '--no-pager', '-o', 'short-precise'], capture_output=True, text=True).stdout.splitlines()
    ev = {'tracker': [], 'ssh 로그인': [], 'tailscaled': [], 'wpa_supplicant': [], 'cron': [], '기타': []}
    for l_ in out_:
        m = re.match(r'\w+ +\d+ (\d\d:\d\d:\d\d)\.\d+ \S+ ([^\[:]+)', l_)
        if not m:
            continue
        off = (dt.datetime.strptime(f'{t0_:%Y-%m-%d} {m.group(1)}', '%Y-%m-%d %H:%M:%S') - t0_).total_seconds()
        prog = m.group(2).strip()
        if 'run-' in l_ and ('Started' in l_ or 'Consumed' in l_):
            continue  # 측정 프로세스 자신의 systemd scope 시작·종료
        if prog.startswith('tracker'):
            ev['tracker'].append(off)
        elif prog == 'sshd' and ('Accepted' in l_ or 'Failed password' in l_):
            ev['ssh 로그인'].append(off)
        elif prog == 'tailscaled':
            ev['tailscaled'].append(off)
        elif prog == 'wpa_supplicant':
            ev['wpa_supplicant'].append(off)
        elif prog == 'CRON':
            ev['cron'].append(off)
        else:
            ev['기타'].append(off)
    return t0_, ev


P('### A4 보조: 같은 시각의 시스템 저널 (journalctl 조회, 18회 전체)\n')
P('측정 프로세스 밖의 활동이 측정 구간에 있었는지 본다. 시각은 실행 시작(tegrastats 첫 줄)부터의 초, 어긋남 약 1초. `peak` = 그 회차에서 qwait 1초 이동평균이 가장 큰 곳(값 ms @ 시각 s). tracker = GNOME 파일 색인(tracker-miner-fs-3/tracker-extract-3), 줄 하나 = 색인 프로세스 하나 시작.\n')
jrows = []
jtr = {}
for r in runs:
    t0_, ev = journal_events(r)
    rq = roll_q(r)
    kpk = int(rq.idxmax())
    jtr[r['name']] = ev['tracker']
    jrows.append([r['name'], f'{t0_:%m-%d %H:%M:%S}', f'{rq.max():.1f} @ {kpk / FPS:.0f}', ', '.join(f'{x:.0f}' for x in ev['tracker']) or '-',
                  ', '.join(f'{x:.0f}' for x in ev['ssh 로그인']) or '-', len(ev['tailscaled']), len(ev['wpa_supplicant']), len(ev['cron']), len(ev['기타'])])
tbl(['회차', '시작', 'peak qwait ms @ s', 'tracker 색인 시작(s)', 'ssh 로그인(s)', 'tailscaled 줄', 'wpa_supplicant 줄', 'cron 줄', '기타 줄'], jrows)
k_on = segs[0][0] / FPS if segs else None
if k_on is not None:
    near = [(nm, [x for x in v if abs(x - k_on) <= 3]) for nm, v in jtr.items()]
    P(f'- e7_mot-1 의 느려진 구간 시작({k_on:.1f} s) ±3 s 안에 tracker 색인이 시작된 회차: ' + (', '.join(f'{nm}({", ".join(f"{x:.0f}" for x in v)} s)' for nm, v in near if v) or '없음'))
    n_tr = sum(1 for v in jtr.values() if v)
    P(f'- tracker 색인 시작이 한 번이라도 있었던 회차: {n_tr}/18. 그중 e7_mot-1 이 아닌 회차는 {n_tr - (1 if jtr["e7_mot-1"] else 0)}개이고 그 회차들의 qwait peak 는 위 표와 같다(느려진 구간 규칙을 넘은 회차는 e7_mot-1 뿐).\n')

# 그림: 시간선
if segs:
    fig, axs = plt.subplots(6, 1, figsize=(8.2, 9), sharex=True)
    t = np.arange(NK) / FPS
    for rr, col, lab in [(r1, ORANGE, 'e7_mot-1'), (runs[names.index('e7_mot-2')], BLUE, 'e7_mot-2')]:
        for ax, key, yl in [(axs[0], 'lag', 'lag ms'), (axs[1], 'qwait', 'qwait ms'), (axs[2], 'dec_cpu', 'dec ms')]:
            ax.plot(t, rr['fr'][key].rolling(15, center=True, min_periods=5).mean(), color=col, lw=0.9, label=lab)
            ax.set_ylabel(yl + ' (0.5초 평균)')
        for ax, key, yl in [(axs[3], 'ram', 'RAM MB'), (axs[4], 'cpu', '코어 평균 CPU %'), (axs[5], 'clk_min', '최저 코어 클럭 MHz')]:
            ax.plot(rr['tg'].t, rr['tg'][key], color=col, lw=0.9)
            ax.set_ylabel(yl)
    for ax in axs:
        for k0, k1 in segs:
            ax.axvspan(k0 / FPS, k1 / FPS, color=ORANGE, alpha=0.15, lw=0)
    axs[0].legend(loc='upper left', frameon=False)
    axs[-1].set_xlabel('시간 s (프레임 k / 30; tegrastats 는 줄 번호 x 0.5 s)')
    fig.tight_layout()
    fig.savefig(OUT / 'level1_timeline_e7mot1.png', dpi=140, facecolor='white')
    plt.close(fig)

# ---------------------------------------------------------------- A5: 이동량의 몫 (H3)
P('## A5. 이동량의 몫 (H3)\n')
cfgm = A1.groupby('cfg', sort=False).mean(numeric_only=True)
mot_ms = {c: np.mean([r['summ']['motion_ms_mean'] for r in runs if r['cfg'] == c]) for c in CONFIGS if any(r['summ'].get('motion_ms_mean') for r in runs if r['cfg'] == c)}
tbl(['설정', 'wait 평균', 'dec 평균', 'lag 평균', 'P95 평균', 'summary 의 motion_ms_mean'],
    [[c, fmt(cfgm.loc[c, 'wait'], 2), fmt(cfgm.loc[c, 'dec']), fmt(cfgm.loc[c, 'lag']), fmt(cfgm.loc[c, 'P95']), fmt(mot_ms[c], 2) if c in mot_ms else '-'] for c in CONFIGS])
dw = cfgm.loc['e7_mot', 'wait'] - cfgm.loc['e7_obs', 'wait']
dd = cfgm.loc['e7_mot', 'dec'] - cfgm.loc['e7_obs', 'dec']
dl = cfgm.loc['e7_mot', 'lag'] - cfgm.loc['e7_obs', 'lag']
dw8 = cfgm.loc['e8_mot', 'wait'] - cfgm.loc['e7_obs', 'wait']
P(f'- 같은 날(12-13) 대조: e7_obs → e7_mot: wait +{dw:.2f} ms, dec +{dd:.2f} ms, lag 평균 +{dl:.2f} ms. e7_mot 의 motion_ms_mean {mot_ms["e7_mot"]:.2f} ms. (e8_mot 은 e7_obs 와 날이 다르지만 wait +{dw8:.2f} ms, motion_ms_mean {mot_ms["e8_mot"]:.2f} ms)')
P(f'- **H3 판정 규칙**: (e7_mot wait − e7_obs wait)가 motion_ms_mean 과 1 ms 이내이면 "wait 증가 = 이동량 시간"으로 확인. → 차이 {abs(dw - mot_ms["e7_mot"]):.2f} ms → **{"확인" if abs(dw - mot_ms["e7_mot"]) <= 1 else "미확인"}**. dec 증가분(+{dd:.2f} ms)은 이동량 계산과 같은 CPU를 쓰는 데서 오는 경쟁으로 추정되나 이번 기록으로는 확인할 수 없다.')
P('- 원인이 되는 코드 위치(`exp/expbench.py` 입력 스레드 `reader()`, 이 계획 이전 버전 기준): `tcap = perf()`(191행) 직후 `if args.motion == \'thread\':` 블록(192~202행: `gray480` + `cv2.phaseCorrelate`)이 돌고, 그 뒤에야 `slot[0] = (k, tcap, f)`(204행)로 프레임을 넘긴다. `lag`는 `tcap`부터 재므로 이동량 시간이 그대로 wait 에 들어간다. **고치지 않았다.**\n')

# ---------------------------------------------------------------- A6: CPU 사용·클럭
P('## A6. CPU 사용과 클럭 (tegrastats 500 ms)\n')
a6 = []
for r in runs:
    tgf = r['tg']
    clk = np.array(tgf.clk.tolist())
    utl = np.array(tgf.util.tolist())
    a6.append(dict(run=r['name'], cfg=r['cfg'], n=len(tgf), cpu_mean=utl.mean(), cpu_min_core=utl.mean(axis=0).min(), cpu_max_core=utl.mean(axis=0).max(),
                   clk_mean=clk.mean(), at_max_pct=float((clk >= 1497).mean() * 100), all_max_pct=float((clk.min(axis=1) >= 1497).mean() * 100),
                   clk_min_seen=int(clk.min()), ram_max=tgf.ram.max(), tj_max=tgf.tj.max(), gr3d_mean=tgf.gr3d.mean(), vdd_mean=tgf.vdd_in.mean() / 1000))
A6 = pd.DataFrame(a6)
A6.to_csv(OUT / 'level1_a6_cpu_clock.csv', index=False, float_format='%.3f')
tbl(['설정', '코어 평균 CPU %(3회 평균)', '코어별 평균 CPU 최저~최고 %', '평균 클럭 MHz', '클럭 1497 이상인 (표본, 코어) 비율 %', '6코어 모두 1497인 표본 비율 %', '관찰된 최저 클럭 MHz', 'tj 최대 °C', 'RAM 최대 MB', 'GR3D 평균 %'],
    [[c, fmt(A6[A6.cfg == c].cpu_mean.mean()), f'{A6[A6.cfg == c].cpu_min_core.mean():.0f}~{A6[A6.cfg == c].cpu_max_core.mean():.0f}', fmt(A6[A6.cfg == c].clk_mean.mean(), 0),
      fmt(A6[A6.cfg == c].at_max_pct.mean()), fmt(A6[A6.cfg == c].all_max_pct.mean()), int(A6[A6.cfg == c].clk_min_seen.min()), fmt(A6[A6.cfg == c].tj_max.max()),
      fmt(A6[A6.cfg == c].ram_max.max(), 0), fmt(A6[A6.cfg == c].gr3d_mean.mean())] for c in CONFIGS])
P('- 클럭은 tegrastats 의 `@MHz`, CPU%는 같은 줄의 코어별 사용률이다. governor 는 schedutil(15W 모드 상한 1497.6 MHz).\n')

# ---------------------------------------------------------------- 그림: k 별 평균 dec
fig, axs = plt.subplots(3, 1, figsize=(8.2, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1, 1]))
kk = np.arange(NK)
sm = lambda a, w=15: pd.Series(a).rolling(w, center=True, min_periods=3).mean().values
axs[0].plot(kk, sm(dec_k), color=BLUE, lw=0.9)
axs[0].set_ylabel('프레임 k 의 dec ms\n(18회 평균, 0.5초 이동평균)')
axs[1].plot(kk, sm(nc_k), color=AQUA, lw=0.9)
axs[1].set_ylabel('읽힌 코드 수\n(obs 12회 평균)')
axs[2].bar(bin_df.k_from + BIN / 2, bin_df.tail18, width=BIN * 0.9, color=ORANGE)
axs[2].set_ylabel('꼬리 프레임 수\n(5초 구간, 18회 합)')
axs[2].set_xlabel('프레임 k')
for ax in axs:
    for kx, s in labels:
        ax.axvline(kx, color=GRAY, lw=0.5, alpha=0.6)
for kx, s in labels:
    axs[0].text(kx + 8, axs[0].get_ylim()[1] * 0.98, s.replace('4F-1-', '').replace('-F', ''), fontsize=6, color=INK2, va='top', rotation=90)
fig.tight_layout()
fig.savefig(OUT / 'level1_dec_by_k.png', dpi=140, facecolor='white')
plt.close(fig)

(OUT / 'level1_auto.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
print('wrote', OUT / 'level1_auto.md', f'({len(md)}줄)')
