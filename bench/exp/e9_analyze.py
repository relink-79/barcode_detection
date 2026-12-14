#!/usr/bin/env python3
"""E9 9e: e9_prof 3회의 단계별 시간 기록(frames_prof.csv, roi_prof.csv, prof_meta.json)과 frames.csv 로 Q1~Q4, Q6 과 MAX_ROIS 분석을 만든다. 보드 측정 없음.
계획서 plans/E9_profile_nd9_20261214.md 3절 해석 규칙과 6절 단계 5(9e). 표의 판정 줄은 규칙을 계산한 것이다.
 Q1 병목 = 평균 dec 에서 비중이 가장 큰 최상위 단계(두 단계 차이가 5%p 이내면 둘 다)
 Q2 꼬리 원인 = 꼬리 프레임(lag >= 그 회차 P95) 평균 − 전체 평균 이 가장 큰 단계
 Q3 내용 대 시스템: 같은 k 의 단계별 시간을 회차끼리 비교한 Spearman ρ  >= 0.7 내용, <= 0.3 시스템, 사이 혼합
 Q4 기다림: zxing 단계에서 (벽시계 − 스레드 CPU)/벽시계 의 평균 >= 20% 이면 "기다림이 크다"(OpenCV 단계는 보고만)
 Q6 못 읽은 ROI 에 쓴 시간 비율(보고만)
사용: venv-lab/bin/python exp/e9_analyze.py [--out results/e9]
출력: <out>/analysis_9e.md, q1_stage_table.csv, q6_roi_size_bins.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--out', default=str(ROOT / 'results/e9'))
args = ap.parse_args()
OUT = Path(args.out)
dirs = sorted((ROOT / 'results/exp/e9_prof').glob('rep*/'))
dirs_off = sorted((ROOT / 'results/exp/e9_off').glob('rep*/'))
assert len(dirs) == 3 and len(dirs_off) == 3
MAX_ROIS = 40
TH_CONTENT, TH_SYSTEM, TH_WAIT = 0.7, 0.3, 0.20
md = []
P = md.append


def tbl(header, rows):
    P('| ' + ' | '.join(header) + ' |')
    P('|' + '|'.join(['---'] * len(header)) + '|')
    for r in rows:
        P('| ' + ' | '.join(str(x) for x in r) + ' |')
    P('')


# ---------------------------------------------------------------- 읽기
runs = []
for i, d in enumerate(dirs):
    fp = pd.read_csv(d / 'frames_prof.csv')
    fr = pd.read_csv(d / 'frames.csv')
    rp = pd.read_csv(d / 'roi_prof.csv')
    meta = json.load(open(d / 'prof_meta.json'))
    summ = json.load(open(d / 'summary.json'))
    m = fr.merge(fp, on='k', how='inner', suffixes=('', '_p')).sort_values('k').reset_index(drop=True)
    assert len(m) == len(fr) == len(fp) == 4337, (len(m), len(fr), len(fp))
    # 단계(ms): 최상위 + 세부
    m['tile_up'], m['tile_zx'] = m.tile_up_w, m.tile_zx_w
    m['tile_oth'] = m.tile_w - m.tile_up_w - m.tile_zx_w
    m['find_oth'] = m.roi_find_w - m.rf_resize_w - m.rf_grad_w - m.rf_thresh_w - m.rf_box_w
    m['rdec_up'], m['rdec_zx'] = m.roi_up_w, m.roi_zx_w
    m['rdec_oth'] = m.roi_dec_w - m.roi_up_w - m.roi_zx_w
    m['other'] = m.dec_ms - m.stage_sum_ms
    m['zx'] = m.tile_zx_w + m.roi_zx_w
    m['zx_c'] = m.tile_zx_c + m.roi_zx_c
    p95 = np.percentile(m.lag, 95)
    m['is_tail'] = m.lag >= p95
    runs.append(dict(i=i + 1, dir=d, m=m, rp=rp, meta=meta, summ=summ, p95=p95))
ALL = pd.concat([dict(r)['m'].assign(run=r['i']) for r in runs], ignore_index=True)
TOP = [('gray', 'gray_w', 'gray (cvtColor)'), ('tile', 'tile_w', 'tile (타일 2개 해독)'), ('roi_find', 'roi_find_w', 'roi_find (ROI 찾기)'),
       ('skipcov', 'skipcov_w', 'skipcov (타일이 읽은 ROI 거르기)'), ('roi_dec', 'roi_dec_w', 'roi_dec (ROI 해독)'), ('other', 'other', '나머지(설명 안 되는 시간)')]
SUB = [('tile_zx', 'tile: zxing', 'tile'), ('tile_oth', 'tile: 나머지(슬라이스 등)', 'tile'),
       ('rf_resize_w', 'roi_find: resize(INTER_AREA 960 폭)', 'roi_find'), ('rf_grad_w', 'roi_find: 기울기(Sobel·abs·subtract·blur)', 'roi_find'),
       ('rf_thresh_w', 'roi_find: 임계(Otsu 2번)', 'roi_find'), ('rf_box_w', 'roi_find: 박스(닫힘·연결요소·필터)', 'roi_find'), ('find_oth', 'roi_find: 나머지', 'roi_find'),
       ('rdec_up', 'roi_dec: 확대(INTER_CUBIC x2)', 'roi_dec'), ('rdec_zx', 'roi_dec: zxing', 'roi_dec'), ('rdec_oth', 'roi_dec: 나머지(영역 만들기·병합)', 'roi_dec')]

P('# E9 9e 분석 (exp/e9_analyze.py)\n')
P(f'입력: e9_prof 3회 {", ".join(d.name for d in dirs)} (job {len(ALL)}개 = 4,337프레임 x 3). 시간은 모두 벽시계 ms 이고, e9_prof 는 계측이 켜져 있어 같은 영상의 e9_off 3회보다 lag 평균이 +1.16 ms(+1.6%, 74.15 → 75.31), P95 가 +1.50 ms 크다(V3). 값은 계측 포함이라 절대값보다 비율을 위주로 읽는다.\n')

# ---------------------------------------------------------------- Q1
P('## Q1. 프레임당 dec 는 어느 단계에 쓰이나\n')
dec_mean = ALL.dec_ms.mean()
per_run_dec = [r['m'].dec_ms.mean() for r in runs]
P(f'평균 dec {dec_mean:.2f} ms (회차별 {", ".join(f"{v:.2f}" for v in per_run_dec)}), P50 {ALL.dec_ms.median():.1f}, P95 {ALL.dec_ms.quantile(.95):.1f}, 최대 {ALL.dec_ms.max():.1f} ms\n')
rows, csv = [], []
for key, col, label in TOP:
    v = ALL[col]
    pr = [r['m'][col].mean() for r in runs]
    rows.append([label, f'{v.mean():.2f}', f'{v.mean() / dec_mean * 100:.1f}', f'{v.median():.2f}', f'{v.quantile(.95):.2f}', f'{min(pr):.2f}~{max(pr):.2f}'])
    csv.append(dict(level='top', stage=key, mean_ms=v.mean(), share_pct=v.mean() / dec_mean * 100, p50_ms=v.median(), p95_ms=v.quantile(.95), run_min=min(pr), run_max=max(pr)))
tbl(['단계(최상위, 서로 겹치지 않음)', '평균 ms', '비중 %', 'P50', 'P95', '회차별 평균 범위'], rows)
rows = []
for col, label, parent in SUB:
    v = ALL[col]
    pr = [r['m'][col].mean() for r in runs]
    rows.append([label, f'{v.mean():.2f}', f'{v.mean() / dec_mean * 100:.1f}', f'{v.median():.2f}', f'{v.quantile(.95):.2f}', f'{min(pr):.2f}~{max(pr):.2f}'])
    csv.append(dict(level='sub', stage=col, parent=parent, mean_ms=v.mean(), share_pct=v.mean() / dec_mean * 100, p50_ms=v.median(), p95_ms=v.quantile(.95), run_min=min(pr), run_max=max(pr)))
P('세부 단계(위 최상위 단계의 안쪽):\n')
tbl(['세부 단계', '평균 ms', '비중 %(dec 기준)', 'P50', 'P95', '회차별 평균 범위'], rows)
pd.DataFrame(csv).to_csv(OUT / 'q1_stage_table.csv', index=False, float_format='%.4f')
shares = sorted([(ALL[c].mean() / dec_mean * 100, k) for k, c, _ in TOP], reverse=True)
b1, b2 = shares[0], shares[1]
q1 = f'{b1[1]} {b1[0]:.1f}%' + (f', {b2[1]} {b2[0]:.1f}% (차이 {b1[0] - b2[0]:.1f}%p <= 5%p 이므로 둘 다)' if b1[0] - b2[0] <= 5 else f' (2위 {b2[1]} {b2[0]:.1f}%, 차이 {b1[0] - b2[0]:.1f}%p)')
P(f'- **Q1 판정(규칙: 비중이 가장 큰 최상위 단계, 차이 5%p 이내면 둘 다)**: {q1}\n')
zx_share = (ALL.tile_zx.mean() + ALL.rdec_zx.mean()) / dec_mean * 100
up_share = ALL.rdec_up.mean() / dec_mean * 100
P(f'- zxing 호출(타일 + ROI)의 합은 dec 의 {zx_share:.1f}%(타일 {ALL.tile_zx.mean() / dec_mean * 100:.1f}% + ROI {ALL.rdec_zx.mean() / dec_mean * 100:.1f}%), OpenCV 쪽(gray + roi_find + ROI 확대)은 {(ALL.gray_w.mean() + ALL.roi_find_w.mean() + ALL.rdec_up.mean()) / dec_mean * 100:.1f}%다.')
P(f'- 프레임 단계 합 / dec: 평균 {(ALL.stage_sum_ms / ALL.dec_ms).mean():.4f} (V4). 나머지는 평균 {ALL.other.mean():.3f} ms.\n')

# ROI 수와 MAX_ROIS
P('### 프레임당 ROI 수와 MAX_ROIS(40)\n')
nc = ALL.n_cand
rows = [['n_cand (MAX_ROIS 로 자르기 전 후보 수)'] + [f'{x:.1f}' for x in (nc.min(), nc.median(), nc.mean(), nc.quantile(.95), nc.max())],
        ['n_roi_raw (자른 뒤, skipcov 전)'] + [f'{x:.1f}' for x in (ALL.n_roi_raw.min(), ALL.n_roi_raw.median(), ALL.n_roi_raw.mean(), ALL.n_roi_raw.quantile(.95), ALL.n_roi_raw.max())],
        ['n_roi_dec (skipcov 뒤, 실제 해독)'] + [f'{x:.1f}' for x in (ALL.n_roi_dec.min(), ALL.n_roi_dec.median(), ALL.n_roi_dec.mean(), ALL.n_roi_dec.quantile(.95), ALL.n_roi_dec.max())],
        ['그중 읽힌 ROI 수(roi_ok)'] + [f'{x:.1f}' for x in (ALL.roi_ok.min(), ALL.roi_ok.median(), ALL.roi_ok.mean(), ALL.roi_ok.quantile(.95), ALL.roi_ok.max())]]
tbl(['프레임당', '최솟값', '중앙값', '평균', 'P95', '최댓값'], rows)
P(f'- skipcov 가 거른 ROI: 프레임당 평균 {(ALL.n_roi_raw - ALL.n_roi_dec).mean():.2f}개 ({(ALL.n_roi_raw - ALL.n_roi_dec).sum() / ALL.n_roi_raw.sum() * 100:.1f}%).\n')
hit = ALL.n_cand > MAX_ROIS
at = ALL.n_cand == MAX_ROIS
rows = []
for name, mask in (('n_cand > 40 (MAX_ROIS 에 걸려 잘림)', hit), ('n_cand <= 40 (안 걸림)', ~hit)):
    s = ALL[mask]
    rows.append([name, len(s), f'{len(s) / len(ALL) * 100:.1f}', f'{s.n_roi_dec.mean():.1f}', f'{s.roi_dec_w.mean():.2f}', f'{s.roi_dec_w.median():.2f}', f'{s.roi_dec_w.quantile(.95):.2f}',
                 f'{s.dec_ms.mean():.2f}', f'{s.roi_dec_w.mean() / s.dec_ms.mean() * 100:.1f}', f'{s.is_tail.mean() * 100:.1f}'])
tbl(['프레임 묶음', '프레임 수(3회 합)', '비율 %', '해독 ROI 평균', 'roi_dec 평균 ms', 'roi_dec P50', 'roi_dec P95', 'dec 평균 ms', 'roi_dec/dec %', '꼬리 프레임 비율 %'], rows)
per_run_hit = [int((r['m'].n_cand > MAX_ROIS).sum()) for r in runs]
P(f'- MAX_ROIS 에 걸린 프레임: 회차별 {per_run_hit} (prof_meta.json 의 frames_max_rois {[r["meta"]["frames_max_rois"] for r in runs]}와 같다). n_cand 가 정확히 40 인 프레임 {int(at.sum())}개.')
nt = ALL[ALL.is_tail]
P(f'- 꼬리 프레임 {len(nt)}개 중 MAX_ROIS 에 걸린 프레임 {int((nt.n_cand > MAX_ROIS).sum())}개 ({(nt.n_cand > MAX_ROIS).mean() * 100:.1f}%). 전체 프레임 중 걸린 비율은 {hit.mean() * 100:.1f}%.')
rho_n = spearmanr(ALL.n_roi_dec, ALL.roi_dec_w)[0]
P(f'- 해독 ROI 수와 roi_dec 시간의 Spearman ρ = {rho_n:.3f}. 해독 ROI 수와 dec 의 ρ = {spearmanr(ALL.n_roi_dec, ALL.dec_ms)[0]:.3f}.\n')
# ROI 수당 roi_dec 비용
cost_rows = []
for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 39), (39, 41)):
    s = ALL[(ALL.n_roi_dec >= lo) & (ALL.n_roi_dec < hi)] if hi != 41 else ALL[ALL.n_roi_dec >= 39]
    if len(s):
        cost_rows.append([f'{lo}~{hi - 1}' if hi != 41 else '39 이상', len(s), f'{s.roi_dec_w.mean():.2f}', f'{(s.roi_dec_w / s.n_roi_dec.replace(0, np.nan)).mean():.3f}', f'{s.dec_ms.mean():.2f}'])
P('해독 ROI 수 구간별 평균:\n')
tbl(['해독 ROI 수', '프레임 수', 'roi_dec 평균 ms', 'ROI 하나당 ms(프레임별 평균)', 'dec 평균 ms'], cost_rows)

# ---------------------------------------------------------------- Q2
P('## Q2. P95 꼬리 프레임(lag >= 그 회차 P95)은 어느 단계가 커져서 생기나\n')
cols = [('wait', 'wait (이동량 포함)', 'lag 성분'), ('qwait', 'qwait', 'lag 성분'), ('dec_ms', 'dec 합', 'lag 성분')] + \
       [(c, l, 'dec 단계') for c, _, l in [(c_, None, l_) for _, c_, l_ in TOP]] + [(c, l, '세부') for c, l, _ in SUB]
rows, q2 = [], {}
for col, label, kind in cols:
    inc = [(r['m'][col][r['m'].is_tail].mean() - r['m'][col].mean()) for r in runs]
    q2[col] = (np.mean(inc), kind, label)
    rows.append([kind, label, f'{ALL[col].mean():.2f}', f'{np.mean([r["m"][col][r["m"].is_tail].mean() for r in runs]):.2f}', f'{np.mean(inc):+.2f}', f'{min(inc):+.2f}~{max(inc):+.2f}'])
tbl(['종류', '성분/단계', '전체 평균 ms', '꼬리 평균 ms', '꼬리 − 전체', '회차별 범위'], rows)
tail_n = [int(r['m'].is_tail.sum()) for r in runs]
lag_inc = np.mean([r['m'].lag[r['m'].is_tail].mean() - r['m'].lag.mean() for r in runs])
top_stage = max(((v[0], k) for k, v in q2.items() if v[1] == 'dec 단계'), key=lambda x: x[0])
top_sub = max(((v[0], k) for k, v in q2.items() if v[1] == '세부'), key=lambda x: x[0])
P(f'- 꼬리 프레임 수 {tail_n}, lag 증가분(꼬리 − 전체) 평균 {lag_inc:.1f} ms.')
P(f'- **Q2 판정(규칙: 꼬리 − 전체 가 가장 큰 단계)**: 최상위 단계 중 **{q2[top_stage[1]][2]}** (+{top_stage[0]:.2f} ms, dec 증가분 {q2["dec_ms"][0]:.2f} ms 의 {top_stage[0] / q2["dec_ms"][0] * 100:.0f}%). 세부 단계 중 **{q2[top_sub[1]][2]}** (+{top_sub[0]:.2f} ms).')
P(f'- lag 성분으로는 dec +{q2["dec_ms"][0]:.1f}, wait {q2["wait"][0]:+.1f}, qwait {q2["qwait"][0]:+.1f} ms (level1.md 의 e9 이전 기록과 같은 모양이다).\n')

# ---------------------------------------------------------------- Q3
P('## Q3. 비용을 정하는 것이 내용인가 시스템인가 (같은 k 의 단계별 시간을 회차끼리 비교한 Spearman ρ, 3쌍)\n')
rows = []
for col, label in [('dec_ms', 'dec 합')] + [(c, l) for _, c, l in [(k, c, l) for k, c, l in TOP]] + [(c, l) for c, l, _ in SUB] + [('n_cand', 'n_cand (ROI 후보 수)'), ('n_roi_dec', 'n_roi_dec')]:
    rs = [spearmanr(runs[a]['m'][col], runs[b]['m'][col])[0] for a, b in ((0, 1), (0, 2), (1, 2))]
    mean_r = np.nanmean(rs)
    cls = '내용' if mean_r >= TH_CONTENT else ('시스템' if mean_r <= TH_SYSTEM else '혼합')
    rows.append([label, ' / '.join(f'{x:.3f}' if not np.isnan(x) else 'n/a' for x in rs), f'{mean_r:.3f}' if not np.isnan(mean_r) else 'n/a', cls])
tbl(['단계', 'ρ (r1-r2 / r1-r3 / r2-r3)', '평균 ρ', '규칙(>=0.7 내용, <=0.3 시스템)'], rows)

# ---------------------------------------------------------------- Q4
P('## Q4. 워커가 기다리는가 (zxing 단계의 (벽시계 − 스레드 CPU)/벽시계)\n')
rows = []
for r in runs:
    m = r['m']
    ok = m.zx > 0
    fr_ratio = ((m.zx[ok] - m.zx_c[ok]) / m.zx[ok]).mean() * 100
    agg = (m.zx.sum() - m.zx_c.sum()) / m.zx.sum() * 100
    rp = r['rp']
    rz = rp[(rp.zx_ms > 0)]
    reg_ratio = ((rz.zx_ms - rz.zx_cpu_ms) / rz.zx_ms).mean() * 100
    rows.append([f'e9_prof-{r["i"]}', f'{fr_ratio:.1f}', f'{agg:.1f}', f'{reg_ratio:.1f}', f'{m.zx.sum() / 1000:.1f}', f'{m.zx_c.sum() / 1000:.1f}'])
tbl(['회차', '프레임별 평균 비율 %', '합계 비율 % ((합 − CPU합)/합)', '영역별 평균 비율 %', 'zx 벽시계 합 s', 'zx 스레드 CPU 합 s'], rows)
mean_zx_ratio = np.mean([float(x[1]) for x in rows])
P(f'- **Q4 판정(규칙: zxing 단계 평균 >= {TH_WAIT * 100:.0f}% 이면 "기다림이 크다")**: 프레임별 평균 {mean_zx_ratio:.1f}% → **{"기다림이 크다 → 3단계(py-spy) 제안, 실행은 별도 승인" if mean_zx_ratio >= TH_WAIT * 100 else "기다림이 크지 않다"}**\n')
P('OpenCV 단계는 내부 스레드(병렬 프레임워크 pthreads, `getNumThreads` 6)가 쓴 CPU 가 호출 스레드의 CPU 시간에 잡히지 않으므로 비율을 해석하지 않고 보고만 한다:\n')
rows = []
for col_w, col_c, label in [('gray_w', 'gray_c', 'gray'), ('roi_find_w', 'roi_find_c', 'roi_find'), ('rf_resize_w', 'rf_resize_c', ' - resize'), ('rf_grad_w', 'rf_grad_c', ' - 기울기'),
                            ('rf_thresh_w', 'rf_thresh_c', ' - 임계'), ('rf_box_w', 'rf_box_c', ' - 박스'), ('roi_up_w', 'roi_up_c', 'roi 확대(up)'), ('dec_ms', 'dec_cpu_ms', 'dec 전체(워커 스레드)')]:
    w, c = ALL[col_w].sum(), ALL[col_c].sum()
    rows.append([label, f'{ALL[col_w].mean():.2f}', f'{ALL[col_c].mean():.2f}', f'{(w - c) / w * 100:.1f}'])
tbl(['단계', '벽시계 평균 ms', '스레드 CPU 평균 ms', '(벽시계 − CPU)/벽시계 %'], rows)

# 워커 동시 실행(Gantt 요약)
P('### 워커 3개의 동시 실행 (job 시작·끝 시각의 합집합)\n')
rows = []
for r in runs:
    fp = r['m']
    ev = sorted([(t, 1) for t in fp.t_start_ms] + [(t, -1) for t in fp.t_end_ms])
    t_prev, c = ev[0][0], 0
    acc = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    for t, d in ev:
        acc[min(max(c, 0), 3)] += t - t_prev
        c += d
        t_prev = t
    span = sum(acc.values())
    busy_total = fp.dec_ms.sum()
    rows.append([f'e9_prof-{r["i"]}', f'{span / 1000:.1f}'] + [f'{acc[k] / span * 100:.1f}' for k in (0, 1, 2, 3)] +
                [f'{busy_total / span:.2f}', f'{fp.dec_cpu_ms.sum() / span:.2f}', f'{r["meta"]["mean_cores"]:.2f}', f'{r["meta"]["process_cpu_s"]:.0f}'])
tbl(['회차', '구간 s', '일하는 워커 0개 %', '1개 %', '2개 %', '3개 %', '평균 일하는 워커 수(dec 합/구간)', '워커 스레드 CPU 코어 수', '프로세스 전체 평균 사용 코어 수', '프로세스 CPU s'], rows)
P('- 평균 사용 코어 수 = `time.process_time()` 차이 / 실행 시간. 프로세스 전체에는 워커 3개 외에 입력(영상 읽기·이동량) 스레드, 센서 스레드, OpenCV 내부 스레드의 CPU 가 들어 있다.\n')

# ---------------------------------------------------------------- Q6
P('## Q6. ROI 해독 시간 중 아무것도 못 읽은 ROI 에 쓰인 비율 (보고만)\n')
rp_all = pd.concat([r['rp'].assign(run=r['i']) for r in runs], ignore_index=True)
roi = rp_all[rp_all.kind == 'roi'].copy()
roi['t'] = roi.up_ms + roi.zx_ms
roi['area'] = roi.w * roi.h
tot_dec = ALL.dec_ms.sum()
read, unread = roi[roi.nfound > 0], roi[roi.nfound == 0]
P(f'ROI 기록 {len(roi):,}개 (프레임당 평균 {len(roi) / len(ALL):.1f}개). 읽힌 ROI(nfound>0) {len(read):,}개 ({len(read) / len(roi) * 100:.1f}%), 못 읽은 ROI {len(unread):,}개 ({len(unread) / len(roi) * 100:.1f}%).\n')
tbl(['묶음', '개수', 'ROI 시간 합 s (확대 + zx)', 'ROI 시간 중 %', 'dec 합 중 %', 'ROI 하나당 평균 ms', 'P50', 'P95', '평균 넓이 px²', '평균 zx ms', '평균 확대 ms'],
    [[n, len(s), f'{s.t.sum() / 1000:.1f}', f'{s.t.sum() / roi.t.sum() * 100:.1f}', f'{s.t.sum() / tot_dec * 100:.1f}', f'{s.t.mean():.3f}', f'{s.t.median():.3f}', f'{s.t.quantile(.95):.3f}', f'{s.area.mean():.0f}', f'{s.zx_ms.mean():.3f}', f'{s.up_ms.mean():.3f}']
     for n, s in (('읽힌 ROI', read), ('못 읽은 ROI', unread), ('전체 ROI', roi))])
tile = rp_all[rp_all.kind == 'tile']
P(f'- 타일(프레임당 2개) {len(tile):,}개 중 읽힌 것 {int((tile.nfound > 0).sum()):,}개. 타일 zx 시간 합 {tile.zx_ms.sum() / 1000:.1f} s (dec 합 중 {tile.zx_ms.sum() / tot_dec * 100:.1f}%).')
P(f'- **못 읽은 ROI 에 쓴 시간(확대 + zx)은 dec 합의 {unread.t.sum() / tot_dec * 100:.1f}%, ROI 해독 시간(roi_dec)의 {unread.t.sum() / ALL.roi_dec_w.sum() * 100:.1f}%** (roi_dec 합 중 영역 기록으로 설명되는 부분: {roi.t.sum() / ALL.roi_dec_w.sum() * 100:.1f}%).')
nof = ALL[ALL.n_found == 0]
P(f'- 프레임 전체에서 아무 코드도 못 읽은 프레임: {len(nof):,}개 ({len(nof) / len(ALL) * 100:.1f}%); 그 프레임들의 dec 는 dec 합의 {nof.dec_ms.sum() / tot_dec * 100:.1f}%, 평균 {nof.dec_ms.mean():.1f} ms (읽은 프레임 평균 {ALL[ALL.n_found > 0].dec_ms.mean():.1f} ms).\n')
# 크기별
roi['wbin'] = pd.cut(roi.w, [0, 60, 100, 150, 250, 450, 10000], right=False)
rows, csv = [], []
for b, s in roi.groupby('wbin', observed=True):
    rows.append([str(b), len(s), f'{len(s) / len(roi) * 100:.1f}', f'{(s.nfound > 0).mean() * 100:.1f}', f'{s.zx_ms.mean():.3f}', f'{s.up_ms.mean():.3f}', f'{s.t.mean():.3f}', f'{s.t.sum() / 1000:.1f}', f'{s.t.sum() / roi.t.sum() * 100:.1f}',
                 f'{s[s.nfound == 0].t.sum() / s.t.sum() * 100:.1f}'])
    csv.append(dict(width_bin=str(b), n=len(s), read_pct=(s.nfound > 0).mean() * 100, zx_ms_mean=s.zx_ms.mean(), up_ms_mean=s.up_ms.mean(), time_s=s.t.sum() / 1000))
tbl(['ROI 폭 w(px, 여백 포함)', '개수', '비율 %', '읽힌 비율 %', 'zx 평균 ms', '확대 평균 ms', '합계 평균 ms', '시간 합 s', 'ROI 시간 중 %', '그중 못 읽은 ROI 시간 %'], rows)
pd.DataFrame(csv).to_csv(OUT / 'q6_roi_size_bins.csv', index=False, float_format='%.4f')
c_read, c_un = read.zx_ms.median(), unread.zx_ms.median()
P(f'- zx 시간 중앙값: 읽힌 ROI {c_read:.3f} ms, 못 읽은 ROI {c_un:.3f} ms. ROI 의 넓이와 zx 시간의 Spearman ρ = {spearmanr(roi.area, roi.zx_ms)[0]:.3f}, 넓이와 확대 시간 ρ = {spearmanr(roi.area, roi.up_ms)[0]:.3f}.\n')
# MAX_ROIS 프레임의 ROI 읽힘
hit_k = set(zip(ALL[hit].run, ALL[hit].k))
roi['hit'] = [(a, b) in hit_k for a, b in zip(roi.run, roi.k)]
P('### MAX_ROIS 에 걸린 프레임과 못 읽은 ROI\n')
rows = []
for name, s in (('걸린 프레임의 ROI', roi[roi.hit]), ('안 걸린 프레임의 ROI', roi[~roi.hit])):
    rows.append([name, len(s), f'{(s.nfound > 0).mean() * 100:.1f}', f'{s.t.mean():.3f}', f'{s[s.nfound == 0].t.sum() / s.t.sum() * 100:.1f}'])
tbl(['묶음', 'ROI 수', '읽힌 비율 %', 'ROI 하나당 평균 ms', 'ROI 시간 중 못 읽은 ROI %'], rows)

# ---------------------------------------------------------------- MAX_ROIS 구간별 (계획 세션 요청)
P('## MAX_ROIS(40) 상세 (구간별, 걸린 프레임 대 안 걸린 프레임, 상한 때문에 해독하지 못한 후보 수)\n')
P('`n_cand` = 필터를 통과한 ROI 후보 수(MAX_ROIS 로 자르기 전). 걸린 프레임 = n_cand > 40. 상한 때문에 해독하지 못한 후보 = 걸린 프레임의 (n_cand − 40) 합이다(후보는 넓이 큰 순서로 정렬해 앞 40개만 해독한다). 아래는 e9_prof 3회 합이다.\n')
ALL['dropped_by_cap'] = (ALL.n_cand - MAX_ROIS).clip(lower=0)
segs = [('k < 600 (오프라인 점검 구간과 같음)', ALL.k < 600), ('k 0~540 (서가 라벨 전)', ALL.k <= 540), ('k 541~1683 (서가 A-1~A-5)', (ALL.k >= 541) & (ALL.k <= 1683)),
        ('k 1684~3061 (A-6 구간 + 이동)', (ALL.k >= 1684) & (ALL.k <= 3061)), ('k 3062~4336 (서가 B-1~B-6)', ALL.k >= 3062), ('전체 실행', ALL.k >= 0)]
rows = []
for name, mask in segs:
    s_ = ALL[mask]
    h_ = s_.n_cand > MAX_ROIS
    rows.append([name, len(s_), int(h_.sum()), f'{h_.mean() * 100:.1f}', f'{s_.n_cand.mean():.1f}', f'{s_.dropped_by_cap.sum():,}', f'{s_.dropped_by_cap[h_].mean():.2f}' if h_.any() else '-', f'{s_.dec_ms.mean():.1f}'])
tbl(['구간(프레임 수는 3회 합)', '프레임 수', 'MAX_ROIS 에 걸린 프레임', '비율 %', 'n_cand 평균', '상한 때문에 해독 못한 후보(합)', '걸린 프레임당 평균', 'dec 평균 ms'], rows)
per_run_ratio = [f'{int((r["m"].n_cand > MAX_ROIS).sum())}/{len(r["m"])} ({(r["m"].n_cand > MAX_ROIS).mean() * 100:.1f}%)' for r in runs]
first600 = [f'{int((r["m"].n_cand[r["m"].k < 600] > MAX_ROIS).sum())}/600' for r in runs]
P(f'- 회차별 전체 실행: {", ".join(per_run_ratio)}. 회차별 k < 600: {", ".join(first600)} (오프라인 점검 앞 600프레임은 347/600 = 57.8%).\n')
rows = []
for name, mask in (('걸린 프레임 (n_cand > 40)', hit), ('안 걸린 프레임 (n_cand <= 40)', ~hit)):
    s_ = ALL[mask]
    rows.append([name, len(s_), f'{s_.n_roi_dec.mean():.1f}', f'{s_.roi_dec_w.mean():.2f}', f'{s_.roi_dec_w.quantile(.95):.2f}', f'{s_.dec_ms.mean():.2f}', f'{s_.dec_ms.quantile(.95):.1f}', f'{s_.lag.mean():.1f}', f'{s_.lag.quantile(.95):.1f}',
                 f'{s_.wait.mean():.2f}', f'{s_.qwait.mean():.2f}', f'{s_.is_tail.mean() * 100:.1f}'])
tbl(['프레임 묶음', '프레임 수', '해독 ROI 평균', 'roi_dec 평균 ms', 'roi_dec P95', 'dec 평균 ms', 'dec P95', 'lag 평균 ms', 'lag P95', 'wait', 'qwait', '꼬리 프레임 비율 %'], rows)
for name, mask in (('전체 실행', ALL.k >= 0), ('k < 600', ALL.k < 600), ('k >= 3062', ALL.k >= 3062)):
    s_ = ALL[mask]
    h_ = s_.n_cand > MAX_ROIS
    if h_.any() and (~h_).any():
        P(f'- {name}: 걸린 프레임 대 안 걸린 프레임 평균 roi_dec {s_.roi_dec_w[h_].mean():.1f} 대 {s_.roi_dec_w[~h_].mean():.1f} ms, dec {s_.dec_ms[h_].mean():.1f} 대 {s_.dec_ms[~h_].mean():.1f} ms, lag {s_.lag[h_].mean():.1f} 대 {s_.lag[~h_].mean():.1f} ms.')
P('')

# ---------------------------------------------------------------- P95 12회 집계 (계획 세션 요청, 보고만)
P('## 같은 설정의 P95 집계 12회 (e7_mot, e8_mot, e8_live, e9_off 각 3회. e9_prof 는 계측이 켜져 있어 제외. 보고만 하며 E7 판정은 바꾸지 않는다)\n')
rows, vals = [], []
for n in ('e7_mot', 'e8_mot', 'e8_live', 'e9_off'):
    ds = sorted((ROOT / 'results/exp' / n).glob('rep*/'))
    v = [json.load(open(d / 'summary.json'))['lag_p95_ms'] for d in ds]
    vals += v
    rows.append([n, ', '.join(f'{x:.1f}' for x in v), f'{min(v):.1f}~{max(v):.1f}', f'{np.mean(v):.1f}', sum(x <= 100 for x in v)])
tbl(['설정', '회차별 P95 ms', '범위', '평균', '100 ms 이하 회차'], rows)
va = np.array(vals)
P(f'- 12회: 최솟값 {va.min():.1f}, 중앙값 {np.median(va):.1f}, 평균 {va.mean():.1f}, 최댓값 {va.max():.1f} ms. **100 ms 이하 {int((va <= 100).sum())}/12회**, 100 ms 초과 {int((va > 100).sum())}회({", ".join(f"{x:.1f}" for x in va[va > 100])}). 3회 이상을 모으면 평균·P95 로 쓸 수 있는 표본이 늘어난다는 뜻이고, 개별 회차의 사건(e7_mot-1)은 위 level1.md 에 있다.')
P(f'- 참고: 이 값들은 같은 영상·같은 nd9 설정이지만 날짜·시간대(12-13 02시대, 16시대, 12-14 02시대)가 다르다. 이동량이 켜진 설정(e7_mot, e8_*, e9_off)만이므로 같은 조건의 반복이다.\n')

# ---------------------------------------------------------------- 그림용 값 저장
fig = {}
for tag, mask in (('all', np.ones(len(ALL), bool)), ('tail', ALL.is_tail.values)):
    s = ALL[mask]
    fig[tag] = dict(n=int(mask.sum()), wait=s.wait.mean(), qwait=s.qwait.mean(), dec=s.dec_ms.mean(), lag=s.lag.mean(), gray=s.gray_w.mean() + s.skipcov_w.mean() + s.other.mean() + s.tile_oth.mean() + s.rdec_oth.mean() + s.find_oth.mean(),
                    tile=s.tile_zx.mean() + s.tile_up.mean(), find_resize=s.rf_resize_w.mean() + s.rf_thresh_w.mean(), find_grad=s.rf_grad_w.mean(), find_box=s.rf_box_w.mean(), roi_up=s.rdec_up.mean(), roi_zx=s.rdec_zx.mean())
(OUT / 'fig_values.json').write_text(json.dumps(fig, indent=1))
(OUT / 'analysis_9e.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
print('wrote', OUT / 'analysis_9e.md', f'({len(md)}줄)')
