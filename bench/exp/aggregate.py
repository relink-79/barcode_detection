#!/usr/bin/env python3
"""results/exp 의 모든 반복 결과를 모아 평균±표준편차 표, CSV/JSON(원자료), 그래프(PNG), Baseline 대비 개선율, Pareto 프런티어를 만든다.
사용: aggregate.py [--curves baseline,async_w2,...]
출력: results/exp/{all_runs.csv, summary.csv, summary.json, summary_table.md, improvement_vs_baseline.md, plots/*.png}
색: 검증한 파랑(#257de0)·주황(#f47230) 두 슬롯 + 중립 회색. 주황은 3:1 미만이라 기준선에는 직접 라벨, 모든 값은 표(summary_table.md)로도 제공.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from matrix import E  # noqa: E402

ROOT = HERE.parent / 'results' / 'exp'
PL = ROOT / 'plots'
PL.mkdir(parents=True, exist_ok=True)
INK, SEC, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#9c9c9c'
plt.rcParams.update({'font.family': ['NanumGothic', 'DejaVu Sans'], 'axes.unicode_minus': False, 'text.color': INK, 'axes.labelcolor': SEC,
                     'xtick.color': SEC, 'ytick.color': SEC, 'axes.edgecolor': AXIS, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'axes.axisbelow': True, 'font.size': 10})
ap = argparse.ArgumentParser()
ap.add_argument('--curves', default='baseline')
args = ap.parse_args()

# ---------- 원자료 ----------
rows = []
for f in sorted(ROOT.glob('*/rep*/summary.json')):
    s = json.loads(f.read_text())
    s['rep'], s['dir'] = f.parent.name, str(f.parent.relative_to(ROOT))
    for k, v in list(s.items()):
        if isinstance(v, dict):
            s.update({f'{k}.{kk}': vv for kk, vv in v.items()}); del s[k]
        elif isinstance(v, list):
            del s[k]
    s['group'] = E.get(s['name'], ('?', []))[0]
    rows.append(s)
if not rows:
    sys.exit('결과 없음')
df = pd.DataFrame(rows)
df.to_csv(ROOT / 'all_runs.csv', index=False)
num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != 'frames_total']
g = df.groupby('name', sort=False)
mean, std, cnt = g[num].mean(), g[num].std(ddof=1).fillna(0.0), g.size()
order = [n for n in E if n in mean.index] + [n for n in mean.index if n not in E]
mean, std, cnt = mean.loc[order], std.loc[order], cnt.loc[order]
grp = {n: E.get(n, ('?', []))[0] for n in order}
out = {n: {c: dict(mean=float(mean.loc[n, c]), std=float(std.loc[n, c])) for c in num} | dict(n=int(cnt[n]), group=grp[n]) for n in order}
(ROOT / 'summary.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
pd.concat({'mean': mean, 'std': std}, axis=1).to_csv(ROOT / 'summary.csv')

# ---------- 표 ----------
COLS = [('proc_fps', '처리 fps', 1), ('dropped', '건너뜀 프레임', 0), ('unique_code128', '고유 Code128', 1), ('unique_total', '고유 전체', 1),
        ('new_code128_per_s', '신규 코드/초', 2), ('first_code_s', '첫 코드(초)', 1), ('lag_p50_ms', '지연 p50', 0), ('lag_p95_ms', 'p95', 0),
        ('lag_p99_ms', 'p99', 0), ('power_mean_w', '평균 전력 W', 1), ('power_max_w', '최대 W', 1), ('energy_j', '에너지 J', 0),
        ('energy_j_per_code128', 'J/코드', 2), ('tj_max', '최고 °C', 0), ('oc_events', '과전류', 0)]
pm = lambda n, c, d: f'{mean.loc[n, c]:.{d}f}±{std.loc[n, c]:.{d}f}' if cnt[n] > 1 else f'{mean.loc[n, c]:.{d}f}'
md = ['| 설정 | 그룹 | 반복 | ' + ' | '.join(h for _, h, _ in COLS) + ' |', '|' + '---|' * (3 + len(COLS))]
for n in order:
    md.append(f'| {n} | {grp[n]} | {cnt[n]} | ' + ' | '.join(pm(n, c, d) if c in mean.columns else '-' for c, _, d in COLS) + ' |')
(ROOT / 'summary_table.md').write_text('\n'.join(md) + '\n')

# ---------- Baseline 대비 ----------
imp = []
if 'baseline' in mean.index:
    KEY = [('proc_fps', '처리 fps', +1), ('unique_code128', '고유 Code128', +1), ('unique_total', '고유 전체', +1), ('new_code128_per_s', '신규 코드/초', +1),
           ('lag_p95_ms', '지연 p95', -1), ('delay_med_s', '신규 코드 지연(중앙값,s)', -1), ('power_mean_w', '평균 전력', -1), ('energy_j', '에너지', -1),
           ('energy_j_per_code128', 'J/코드', -1), ('oc_events', '과전류', -1)]
    imp = ['| 설정 | ' + ' | '.join(h for _, h, _ in KEY) + ' |', '|' + '---|' * (1 + len(KEY))]
    b = 'baseline'
    for n in order:
        if n == b:
            continue
        cells = []
        for c, _, better in KEY:
            if c not in mean.columns or pd.isna(mean.loc[n, c]) or pd.isna(mean.loc[b, c]) or mean.loc[b, c] == 0:
                cells.append('-'); continue
            d = (mean.loc[n, c] - mean.loc[b, c]) / abs(mean.loc[b, c]) * 100
            se = np.sqrt(std.loc[n, c] ** 2 / cnt[n] + std.loc[b, c] ** 2 / cnt[b])
            sig = abs(mean.loc[n, c] - mean.loc[b, c]) > 2 * se and cnt[n] > 1 and cnt[b] > 1
            cells.append(f'{d:+.0f}%' + ('' if sig else '†'))
        imp.append(f'| {n} | ' + ' | '.join(cells) + ' |')
    imp.append('')
    imp.append('† = 반복 간 흔들림(2×표준오차)보다 차이가 작아 구분되지 않음. 부호는 값의 증감(좋고 나쁨 아님): fps·코드 수는 +가, 지연·전력·에너지·과전류는 −가 좋다.')
    (ROOT / 'improvement_vs_baseline.md').write_text('\n'.join(imp) + '\n')

# ---------- 그래프 ----------
def bars(col, title, fname, unit=''):
    if col not in mean.columns:
        return
    v, e = mean[col].values, std[col].values
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(order) + 1.4))
    y = np.arange(len(order))[::-1]
    colors = [ORANGE if n == 'baseline' else BLUE for n in order]
    ax.barh(y, v, xerr=e if cnt.max() > 1 else None, color=colors, height=0.62, ecolor=INK, error_kw=dict(lw=1, capsize=2))
    ax.set_yticks(y); ax.set_yticklabels(order, fontsize=8)
    ax.set_title(title, loc='left', color=INK, fontsize=11)
    ax.set_xlabel(unit)
    if 'baseline' in order:
        bv = mean.loc['baseline', col]
        ax.axvline(bv, color=ORANGE, lw=1.2, ls='--')
        ax.annotate(f'baseline {bv:.1f}', (bv, y[0] + 0.55), fontsize=8, color=INK, xytext=(4, 0), textcoords='offset points', va='bottom')
    ax.grid(axis='y', visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)], labels=['baseline', '실험 설정'], frameon=False, loc='lower right', fontsize=8)
    fig.tight_layout(); fig.savefig(PL / fname, dpi=130); plt.close(fig)


bars('proc_fps', '전체 처리 FPS (입력 30fps 실시간, 평균±표준편차)', 'fps.png', 'frames/s')
bars('unique_code128', '고유 Code128 인식 수 (정확도 아님 · 정답 라벨 없음)', 'unique_code128.png', '개')
bars('power_mean_w', '평균 소비전력 (VDD_IN)', 'power.png', 'W')
bars('energy_j', '실험 전체 에너지', 'energy.png', 'J')
bars('energy_j_per_code128', '고유 Code128 1개 인식당 에너지', 'energy_per_code.png', 'J/code')
bars('lag_p95_ms', 'End-to-End 지연 p95 (캡처→처리 완료)', 'latency_p95.png', 'ms')
bars('oc_events', '과전류 이벤트 수 (실험 1회당)', 'oc_events.png', '건')


def frontier(xs, ys):  # x 작을수록, y 클수록 좋음. 비지배 점 인덱스
    keep = []
    for i in range(len(xs)):
        if not any((xs[j] <= xs[i] and ys[j] >= ys[i]) and (xs[j] < xs[i] or ys[j] > ys[i]) for j in range(len(xs))):
            keep.append(i)
    return keep


def pareto(xcol, xlabel, fname, title):
    if xcol not in mean.columns:
        return
    xs, ys = mean[xcol].values, mean['unique_code128'].values
    keep = set(frontier(xs, ys))
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    for i, n in enumerate(order):
        col = ORANGE if n == 'baseline' else (BLUE if i in keep else GRAY)
        ax.errorbar(xs[i], ys[i], xerr=std[xcol].values[i] if cnt.max() > 1 else None, yerr=std['unique_code128'].values[i] if cnt.max() > 1 else None,
                    fmt='o', ms=8, color=col, mec='white', mew=1.5, ecolor=col, elinewidth=1, alpha=1)
        if i in keep or n == 'baseline':
            ax.annotate(n, (xs[i], ys[i]), xytext=(6, 5 if i % 2 else -11), textcoords='offset points', fontsize=8, color=INK)
    fk = sorted(keep, key=lambda i: xs[i])
    ax.step([xs[i] for i in fk], [ys[i] for i in fk], where='post', color=BLUE, lw=1.2, alpha=0.6)
    ax.set_xlabel(xlabel); ax.set_ylabel('고유 Code128 (개)')
    ax.set_title(title, loc='left', color=INK, fontsize=11)
    ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=BLUE, ms=8), plt.Line2D([], [], marker='o', ls='', color=GRAY, ms=8), plt.Line2D([], [], marker='o', ls='', color=ORANGE, ms=8)],
              labels=['Pareto 프런티어(다른 설정에 지배되지 않음)', '지배됨', 'baseline'], frameon=False, loc='lower right', fontsize=8)
    fig.tight_layout(); fig.savefig(PL / fname, dpi=130); plt.close(fig)
    return [order[i] for i in fk]


f1 = pareto('power_mean_w', '평균 소비전력 (W) — 왼쪽일수록 좋음', 'pareto_power.png', '인식 수 vs 소비전력 (위·왼쪽이 좋음)')
f2 = pareto('energy_j_per_code128', '고유 Code128 1개당 에너지 (J) — 왼쪽일수록 좋음', 'pareto_energy.png', '인식 수 vs 에너지 효율 (위·왼쪽이 좋음)')
(ROOT / 'pareto.json').write_text(json.dumps(dict(by_power=f1, by_energy_per_code=f2), ensure_ascii=False, indent=1))

# 누적 인식 곡선 (반복 1회차)
fig, ax = plt.subplots(figsize=(8, 4.6))
pal = [ORANGE, BLUE, '#00b894']
for i, n in enumerate([c for c in args.curves.split(',') if c in order][:3]):
    d = sorted((ROOT / n).glob('rep*'))[0]
    t = sorted(c['first_t'] for c in json.loads((d / 'codes.json').read_text()) if '128' in c['format'])
    ax.step(t, np.arange(1, len(t) + 1), where='post', color=pal[i], lw=2, label=n)
ax.set_xlabel('경과 시간 (초, 영상 145초)'); ax.set_ylabel('누적 고유 Code128')
ax.set_title('시간에 따른 신규 코드 인식 (반복 1회)', loc='left', color=INK, fontsize=11)
ax.legend(frameon=False, fontsize=9, loc='upper left')
fig.tight_layout(); fig.savefig(PL / 'cumulative_codes.png', dpi=130); plt.close(fig)
print(f'설정 {len(order)}개, 반복 {len(df)}회 집계 → {ROOT}')
print('Pareto(전력):', f1)
print('Pareto(J/코드):', f2)
