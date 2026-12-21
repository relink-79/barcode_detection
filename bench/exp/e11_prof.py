#!/usr/bin/env python3
"""E11 11d: e11_prof(= e11_mfsx + --prof) 3회의 단계별 시간 기록으로 V2~V4 와 단계 분해, 전후 비교 그림 값을 만든다. 보드 측정 없음.
계획서 plans/E11_nd9_speedup_20261215.md 4절 11d, 9-9절(정의는 결과 보기 전에 고정).
 V2 코드 집합(형식+텍스트)이 계측을 끈 실행(11c 의 e11_mfsx 3회)과 같다 (310개). obs 일치는 참고
 V3 계측 비용: P95 평균 − 11c e11_mfsx 의 P95 평균 ≤ +5 ms, 전력 평균 차 ≤ +0.15 W (켠 실행은 성능으로 세지 않는다)
 V4 크리티컬 패스 / dec 의 프레임 평균 ≥ 0.97. 크리티컬 패스 = gray + max(타일, ROI 찾기) + skipcov + max(워커 ROI, 보조 ROI)  (strict, 판정). lat = 맡긴 뒤 보조가 시작하기까지를 더한 값(참고)
단계 분해: 워커 스레드 시간선, 보조 스레드 시간선, 크리티컬 패스 구간, 겹쳐서 숨긴 시간(= min(타일, 찾기) + min(워커 ROI, 보조 ROI)), E9(e9_prof) 대비.
사용: venv-lab/bin/python exp/e11_prof.py [--out results/e11/prof] [--prof DIR ...] [--ctrl DIR ...] [--smoke]
출력: <out>/analysis_11d.md, fig_values_e11.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--out', default=str(ROOT / 'results/e11/prof'))
ap.add_argument('--prof', nargs='*', default=None)
ap.add_argument('--ctrl', nargs='*', default=None)
ap.add_argument('--smoke', action='store_true', help='형식 확인용: 폴더 수·4,337프레임 가정을 풀고 V2~V4 판정을 하지 않는다')
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
dirs = [Path(p) for p in args.prof] if args.prof else sorted((ROOT / 'results/exp/e11_prof').glob('rep*/'))
ctrl = [Path(p) for p in args.ctrl] if args.ctrl else sorted((ROOT / 'results/exp/e11_mfsx').glob('rep*/'))
if not args.smoke:
    assert len(dirs) == 3 and len(ctrl) == 3, (len(dirs), len(ctrl))
TH_V3_P95, TH_V3_W, TH_V4 = 5.0, 0.15, 0.97
J = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
md = []
P = md.append


def tbl(header, rows):
    P('| ' + ' | '.join(header) + ' |')
    P('|' + '|'.join(['---'] * len(header)) + '|')
    for r in rows:
        P('| ' + ' | '.join(str(x) for x in r) + ' |')
    P('')


def cores_used(d):
    """tegrastats CPU 사용률 합 / 100 (켜진 코어만)의 평균 (e11_live.cores_used 와 같다)"""
    tot = []
    for ln in (Path(d) / 'tegrastats.log').read_text().splitlines():
        m_ = re.search(r'CPU \[([^\]]*)\]', ln)
        if m_:
            tot.append(sum(int(x.split('%')[0]) for x in m_.group(1).split(',') if '%' in x) / 100)
    return float(np.mean(tot)) if tot else float('nan')


def load(d):
    fp = pd.read_csv(d / 'frames_prof.csv')
    fr = pd.read_csv(d / 'frames.csv')
    m = fr.merge(fp, on='k', how='inner', suffixes=('', '_p')).sort_values('k').reset_index(drop=True)
    if not args.smoke:
        assert len(m) == len(fr) == len(fp) == 4337, (d, len(m), len(fr), len(fp))
    w = lambda c: m[c]
    # 크리티컬 패스 (strict = 판정, lat = 핸드오프 지연 포함, 참고)
    m['p_tile_find'] = np.maximum(w('tile_w'), w('roi_find_w'))
    m['p_roi'] = np.maximum(w('rdec_w_w'), w('rdec_a_w'))
    m['crit'] = w('gray_w') + m.p_tile_find + w('skipcov_w') + m.p_roi
    m['crit_lat'] = w('gray_w') + np.maximum(w('tile_w'), w('find_lat_w') + w('roi_find_w')) + w('skipcov_w') + np.maximum(w('rdec_w_w'), w('odd_lat_w') + w('rdec_a_w'))
    m['hidden'] = np.minimum(w('tile_w'), w('roi_find_w')) + np.minimum(w('rdec_w_w'), w('rdec_a_w'))
    m['ratio'], m['ratio_lat'] = m.crit / w('dec_ms'), m.crit_lat / w('dec_ms')
    m['find_crit'] = w('roi_find_w') > w('tile_w')
    m['aux_crit'] = w('rdec_a_w') > w('rdec_w_w')
    m['roi_up_wk'], m['roi_zx_wk'] = w('roi_up_w') - w('roi_up_aux_w'), w('roi_zx_w') - w('roi_zx_aux_w')
    # 전후 비교 그림용: 크리티컬 패스 구간을 E9 그림과 같은 범주로 나눈다(합 = dec)
    tc = ~m.find_crit
    m['f_tile'] = np.where(tc, w('tile_zx_w') + w('tile_up_w'), 0.0)
    fp_ = lambda c: np.where(~tc, w(c), 0.0)
    m['f_resize'], m['f_grad'], m['f_box'] = fp_('rf_resize_w') + fp_('rf_thresh_w'), fp_('rf_grad_w'), fp_('rf_box_w')
    m['f_up'] = np.where(m.aux_crit, w('roi_up_aux_w'), m.roi_up_wk)
    m['f_zx'] = np.where(m.aux_crit, w('roi_zx_aux_w'), m.roi_zx_wk)
    m['f_gray'] = w('dec_ms') - m.f_tile - m.f_resize - m.f_grad - m.f_box - m.f_up - m.f_zx  # gray·resize·Otsu·skipcov·핸드오프·나머지(E9 그림의 기타 묶음과 같은 자리)
    m['is_tail'] = m.lag >= np.percentile(m.lag, 95)
    s = J(d / 'summary.json')
    return dict(d=d, m=m, s=s, meta=J(d / 'prof_meta.json') if (d / 'prof_meta.json').exists() else {}, codes={(c['format'], c['text']) for c in J(d / 'codes.json')},
                obs=J(d / 'obs.json') if (d / 'obs.json').exists() else None)


runs = [load(d) for d in dirs]
ALL = pd.concat([r['m'].assign(run=i + 1) for i, r in enumerate(runs)], ignore_index=True)
cs = [dict(d=d, s=J(d / 'summary.json'), codes={(c['format'], c['text']) for c in J(d / 'codes.json')}, obs=J(d / 'obs.json') if (d / 'obs.json').exists() else None, cores=cores_used(d)) for d in ctrl]
mean = lambda c: float(ALL[c].mean())

P('# E11 11d 분석 (exp/e11_prof.py)\n')
P(f'입력: e11_prof {len(runs)}회 {", ".join(d.name for d in dirs)} (job {len(ALL):,}개). 대조군(계측 끔) = 11c 의 e11_mfsx {len(cs)}회 {", ".join(c["d"].name for c in cs)}. '
  f'`--nd` = `{runs[0]["meta"].get("nd_spec", "?")}`, 워커 {runs[0]["meta"].get("workers", "?")}, fpar {runs[0]["meta"].get("fpar", "?")}, rsplit {runs[0]["meta"].get("rsplit", "?")}, motion {runs[0]["meta"].get("motion", "?")}. '
  '시간은 모두 벽시계 ms 이고 계측이 켜져 있으므로 성능으로 세지 않는다.\n')

# ------------------------------------------------------------ V2, V3, V4
P('## 유효성 V2~V4 (계획서 4절 11d, 9-9절)\n')
ctrl_codes = [c['codes'] for c in cs]
rows, v2ok = [], True
for i, r in enumerate(runs):
    eq = [r['codes'] == c for c in ctrl_codes]
    v2ok &= all(eq)
    od = ['-' if (r['obs'] is None or c['obs'] is None) else ('=' if r['obs'] == c['obs'] else f'≠({sum(1 for k in set(r["obs"]) | set(c["obs"]) if r["obs"].get(k) != c["obs"].get(k))}개 코드)') for c in cs]
    rows.append([f'e11_prof-{i + 1}', len(r['codes']), ' / '.join('O' if e else '**X**' for e in eq), ' / '.join(od), r['s']['job_drop'], r['s']['qmax']])
tbl(['회차', '코드 수', 'V2: 대조군 3회와 코드 집합 같음', '(참고) obs 같음 (대조군 1/2/3)', 'job_drop', 'qmax'], rows)
p95_on, p95_off = [r['s']['lag_p95_ms'] for r in runs], [c['s']['lag_p95_ms'] for c in cs]
pw_on, pw_off = [r['s']['power_mean_w'] for r in runs], [c['s']['power_mean_w'] for c in cs]
d95, dpw = float(np.mean(p95_on) - np.mean(p95_off)), float(np.mean(pw_on) - np.mean(pw_off))
v3ok = d95 <= TH_V3_P95 and dpw <= TH_V3_W
tbl(['지표', '계측 켬 (회차별)', '평균', '계측 끔 e11_mfsx (11c, 회차별)', '평균', '차이 (켬 − 끔)', '기준'],
    [['lag P95 ms', ', '.join(f'{x:.1f}' for x in p95_on), f'{np.mean(p95_on):.1f}', ', '.join(f'{x:.1f}' for x in p95_off), f'{np.mean(p95_off):.1f}', f'{d95:+.1f}', f'≤ +{TH_V3_P95} ms'],
     ['평균 lag ms', ', '.join(f'{r["s"]["lag_mean_ms"]:.1f}' for r in runs), f'{np.mean([r["s"]["lag_mean_ms"] for r in runs]):.1f}', ', '.join(f'{c["s"]["lag_mean_ms"]:.1f}' for c in cs), f'{np.mean([c["s"]["lag_mean_ms"] for c in cs]):.1f}',
      f'{np.mean([r["s"]["lag_mean_ms"] for r in runs]) - np.mean([c["s"]["lag_mean_ms"] for c in cs]):+.1f}', '(참고)'],
     ['평균 전력 W', ', '.join(f'{x:.2f}' for x in pw_on), f'{np.mean(pw_on):.2f}', ', '.join(f'{x:.2f}' for x in pw_off), f'{np.mean(pw_off):.2f}', f'{dpw:+.2f}', f'≤ +{TH_V3_W} W'],
     ['사용 코어 (tegrastats)', ', '.join(f'{cores_used(r["d"]):.2f}' for r in runs), f'{np.mean([cores_used(r["d"]) for r in runs]):.2f}', ', '.join(f'{c["cores"]:.2f}' for c in cs), f'{np.mean([c["cores"] for c in cs]):.2f}',
      f'{np.mean([cores_used(r["d"]) for r in runs]) - np.mean([c["cores"] for c in cs]):+.2f}', '(참고)'],
     ['fps / drop% / oc / tj max', ', '.join(f'{r["s"]["proc_fps"]:.2f}/{r["s"]["drop_pct"]:.1f}/{r["s"]["oc_events"]}/{r["s"]["tj_max"]:.0f}' for r in runs), '', '', '', '', '(참고)']])
if not args.smoke and not (v2ok and v3ok):
    # 계획서 9-10절(계획 세션 요청, 결과 전에 정함): V2(코드 집합)나 V3(+5 ms / +0.15 W)가 깨지면 계측이 결과를 바꾼 것이다. 분석·그림 전에 멈추고 보고한다.
    P(f'**V2 {"통과" if v2ok else "미통과"} (코드 집합), V3 {"통과" if v3ok else "미통과"} (P95 {d95:+.1f} ms, 전력 {dpw:+.2f} W) → 계측이 결과를 바꿨다. 분석·그림을 만들지 않고 멈춘다 (계획서 9-10절). 보고한다.**\n')
    (OUT / 'v_check.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))
    sys.exit(10)
v4 = [float(r['m'].ratio.mean()) for r in runs]
v4l = [float(r['m'].ratio_lat.mean()) for r in runs]
v4ok = all(x >= TH_V4 for x in v4) and mean('ratio') >= TH_V4
unexpl = 1 - mean('ratio')  # 설명되지 않는 몫 = 1 − strict 비율 (계획서 9-10절). 단계별 수치는 이 범위 안의 근사다
tbl(['V4 (프레임별 비율의 평균)', '회차별', '3회 합', '기준'],
    [['크리티컬 패스 strict / dec (판정)', ', '.join(f'{x:.4f}' for x in v4), f'{mean("ratio"):.4f}', f'≥ {TH_V4}'],
     ['**설명되지 않는 몫 = 1 − strict**', ', '.join(f'{(1 - x) * 100:.2f}%' for x in v4), f'{unexpl * 100:.2f}% (≈ {mean("dec_ms") - mean("crit"):.2f} ms)', '(V4 미통과여도 이 범위 안의 근사로 읽는다)'],
     ['크리티컬 패스 lat / dec (참고, 핸드오프 지연 포함)', ', '.join(f'{x:.4f}' for x in v4l), f'{mean("ratio_lat"):.4f}', '(참고)'],
     ['핸드오프 지연 find_lat 평균 / P95 ms', ', '.join(f'{r["m"].find_lat_w.mean():.2f} / {r["m"].find_lat_w.quantile(.95):.2f}' for r in runs), f'{mean("find_lat_w"):.2f} / {ALL.find_lat_w.quantile(.95):.2f}', '(원인 분해)'],
     ['핸드오프 지연 odd_lat 평균 / P95 ms', ', '.join(f'{r["m"].odd_lat_w.mean():.2f} / {r["m"].odd_lat_w.quantile(.95):.2f}' for r in runs), f'{mean("odd_lat_w"):.2f} / {ALL.odd_lat_w.quantile(.95):.2f}', '(원인 분해)'],
     ['프레임별 최솟값 / 하위 5% (strict)', '', f'{ALL.ratio.min():.3f} / {ALL.ratio.quantile(.05):.3f}', '(참고)']])
if args.smoke:
    P('**(--smoke: 형식 확인용이라 V2~V4 판정을 하지 않는다)**\n')
else:
    P(f'- **V2 {"통과" if v2ok else "미통과"}** (코드 집합: 계측 켠 3회 × 대조군 3회 모두 같음 = {v2ok}). **V3 {"통과" if v3ok else "미통과"}** (P95 {d95:+.1f} ms, 전력 {dpw:+.2f} W). **V4 {"통과" if v4ok else "미통과"}** (strict {mean("ratio"):.4f}, lat {mean("ratio_lat"):.4f}).\n')
    if not v4ok:
        P(f'- V4 미통과 처리(계획서 9-10절, 결과 전에 정함): 미통과로 적고 다시 돌리거나 정의를 바꾸지 않는다. 11d 는 판정 없는 기술(Q4)이라 11c 판정(e11_mfsx, nd10 후보)은 그대로다. 설명되지 않는 몫은 {unexpl * 100:.2f}% (≈ {mean("dec_ms") - mean("crit"):.2f} ms)이고, '
          f'핸드오프 지연(find_lat {mean("find_lat_w"):.2f} ms + odd_lat {mean("odd_lat_w"):.2f} ms 평균, P95 {ALL.find_lat_w.quantile(.95):.2f} / {ALL.odd_lat_w.quantile(.95):.2f})을 넣은 lat 비율은 {mean("ratio_lat"):.4f} 다. 아래 단계별 수치는 이 범위 안의 근사다.\n')
    else:
        P(f'- 설명되지 않는 몫 {unexpl * 100:.2f}% (≈ {mean("dec_ms") - mean("crit"):.2f} ms). 아래 단계별 수치는 이 범위 안의 근사다.\n')

# ------------------------------------------------------------ 시간선
dec = mean('dec_ms')
P('## 프레임당 단계 시간 (벽시계 ms, 3회 합 평균)\n')
P(f'dec(워커가 decoder 를 부른 시간) 평균 {dec:.2f} ms (P50 {ALL.dec_ms.median():.1f}, P95 {ALL.dec_ms.quantile(.95):.1f}, 최대 {ALL.dec_ms.max():.1f}). 워커는 3개, 워커마다 보조 스레드 1개다.\n')
oth_w = dec - (mean('gray_w') + mean('tile_w') + mean('find_wait_w') + mean('skipcov_w') + mean('rdec_w_w') + mean('odd_wait_w'))
tbl(['스레드', '단계', '평균 ms', '% of dec', 'P95 ms', '스레드 CPU 평균 ms'],
    [['워커', 'gray (cvtColor)', f'{mean("gray_w"):.2f}', f'{mean("gray_w") / dec * 100:.1f}', f'{ALL.gray_w.quantile(.95):.2f}', f'{mean("gray_c"):.2f}'],
     ['워커', '타일 해독 (2개)', f'{mean("tile_w"):.2f}', f'{mean("tile_w") / dec * 100:.1f}', f'{ALL.tile_w.quantile(.95):.2f}', f'{mean("tile_c"):.2f}'],
     ['워커', '쉼: ROI 찾기를 기다림 (find_wait)', f'{mean("find_wait_w"):.2f}', f'{mean("find_wait_w") / dec * 100:.1f}', f'{ALL.find_wait_w.quantile(.95):.2f}', f'{mean("find_wait_c"):.2f}'],
     ['워커', 'skipcov', f'{mean("skipcov_w"):.2f}', f'{mean("skipcov_w") / dec * 100:.1f}', f'{ALL.skipcov_w.quantile(.95):.2f}', f'{mean("skipcov_c"):.2f}'],
     ['워커', 'ROI 해독 (짝수 번째)', f'{mean("rdec_w_w"):.2f}', f'{mean("rdec_w_w") / dec * 100:.1f}', f'{ALL.rdec_w_w.quantile(.95):.2f}', f'{mean("rdec_w_c"):.2f}'],
     ['워커', '쉼: 보조의 홀수 번째 ROI 를 기다림 (odd_wait)', f'{mean("odd_wait_w"):.2f}', f'{mean("odd_wait_w") / dec * 100:.1f}', f'{ALL.odd_wait_w.quantile(.95):.2f}', f'{mean("odd_wait_c"):.2f}'],
     ['워커', '나머지 (dec − 위 합: 영역 만들기·병합·잠금 등)', f'{oth_w:.2f}', f'{oth_w / dec * 100:.1f}', '', ''],
     ['보조', 'ROI 찾기 (roi_find)', f'{mean("roi_find_w"):.2f}', f'{mean("roi_find_w") / dec * 100:.1f}', f'{ALL.roi_find_w.quantile(.95):.2f}', f'{mean("roi_find_c"):.2f}'],
     ['보조', '  - resize / 기울기 / 임계 / 박스', f'{mean("rf_resize_w"):.2f} / {mean("rf_grad_w"):.2f} / {mean("rf_thresh_w"):.2f} / {mean("rf_box_w"):.2f}', '', '', f'{mean("rf_resize_c"):.2f} / {mean("rf_grad_c"):.2f} / {mean("rf_thresh_c"):.2f} / {mean("rf_box_c"):.2f}'],
     ['보조', 'ROI 해독 (홀수 번째, rdec_a)', f'{mean("rdec_a_w"):.2f}', f'{mean("rdec_a_w") / dec * 100:.1f}', f'{ALL.rdec_a_w.quantile(.95):.2f}', f'{mean("rdec_a_c"):.2f}'],
     ['핸드오프', '맡긴 뒤 보조가 시작하기까지: ROI 찾기 / 홀수 ROI (find_lat / odd_lat)', f'{mean("find_lat_w"):.2f} / {mean("odd_lat_w"):.2f}', '', f'{ALL.find_lat_w.quantile(.95):.2f} / {ALL.odd_lat_w.quantile(.95):.2f}', '']])
P(f'- 이 표와 아래 크리티컬 패스 표의 단계별 수치는 설명되지 않는 몫(1 − strict = {(1 - mean("ratio")) * 100:.2f}%, ≈ {mean("dec_ms") - mean("crit"):.2f} ms) 범위 안의 근사다.\n')
wk_busy = mean('gray_w') + mean('tile_w') + mean('skipcov_w') + mean('rdec_w_w')
ax_busy = mean('roi_find_w') + mean('rdec_a_w')
P(f'- 일한 시간 합(프레임당): 워커 {wk_busy:.1f} ms, 보조 {ax_busy:.1f} ms, 합 {wk_busy + ax_busy:.1f} ms. dec {dec:.1f} ms 와 비교하면 겹쳐서 숨긴 시간이 {mean("hidden"):.1f} ms 다 (= min(타일, 찾기) + min(워커 ROI, 보조 ROI)).')
cpu_w, cpu_a = mean('dec_cpu_ms'), mean('roi_find_c') + mean('rdec_a_c')
P(f'- 스레드 CPU 합(프레임당): 워커 스레드 {cpu_w:.1f} ms, 보조 스레드 {cpu_a:.1f} ms. 프로세스 평균 사용 코어 {np.mean([r["meta"].get("mean_cores", np.nan) for r in runs]):.2f} (time.process_time, 입력·센서·OpenCV 내부 스레드 포함).\n')

# ------------------------------------------------------------ 크리티컬 패스
P('## 크리티컬 패스 (strict = gray + max(타일, ROI 찾기) + skipcov + max(워커 ROI, 보조 ROI))\n')
tbl(['구간', '평균 ms', '% of dec', 'P95 ms'],
    [['gray', f'{mean("gray_w"):.2f}', f'{mean("gray_w") / dec * 100:.1f}', f'{ALL.gray_w.quantile(.95):.2f}'],
     ['max(타일, ROI 찾기)', f'{mean("p_tile_find"):.2f}', f'{mean("p_tile_find") / dec * 100:.1f}', f'{ALL.p_tile_find.quantile(.95):.2f}'],
     ['skipcov', f'{mean("skipcov_w"):.2f}', f'{mean("skipcov_w") / dec * 100:.1f}', f'{ALL.skipcov_w.quantile(.95):.2f}'],
     ['max(워커 ROI, 보조 ROI)', f'{mean("p_roi"):.2f}', f'{mean("p_roi") / dec * 100:.1f}', f'{ALL.p_roi.quantile(.95):.2f}'],
     ['**크리티컬 패스 합**', f'{mean("crit"):.2f}', f'{mean("crit") / dec * 100:.1f}', f'{ALL.crit.quantile(.95):.2f}'],
     ['dec (잰 값)', f'{dec:.2f}', '100', f'{ALL.dec_ms.quantile(.95):.2f}'],
     ['겹쳐서 숨긴 시간 (min 쪽)', f'{mean("hidden"):.2f}', f'{mean("hidden") / dec * 100:.1f}', f'{ALL.hidden.quantile(.95):.2f}']])
P(f'- ROI 찾기가 타일보다 오래 걸려 크리티컬인 프레임: {ALL.find_crit.mean() * 100:.1f}% (찾기가 더 긴 경우 평균 {np.mean(ALL.roi_find_w[ALL.find_crit] - ALL.tile_w[ALL.find_crit]):.1f} ms 더 김). 타일이 크리티컬: {(~ALL.find_crit).mean() * 100:.1f}%.')
sp = ALL.n_roi_dec > 1
P(f'- ROI 가 2개 이상이라 나눈 프레임 {sp.mean() * 100:.1f}%. 그중 보조의 홀수 ROI 가 워커의 짝수 ROI 보다 오래 걸려 크리티컬인 프레임: {ALL.aux_crit[sp].mean() * 100:.1f}% (홀수 번째가 하나 더 많을 수 있어 보조가 약간 더 길다).\n')

# ------------------------------------------------------------ E9 대비
q1 = ROOT / 'results/e9/q1_stage_table.csv'
if q1.exists():
    e9 = pd.read_csv(q1)
    g9 = lambda st: float(e9.loc[(e9.level == 'top') & (e9.stage == st), 'mean_ms'].iloc[0])
    fv9 = J(ROOT / 'results/e9/fig_values.json')
    P('## E9(e9_prof, 같은 영상, 한 스레드 순차)와 단계별 비교 (둘 다 계측 켬, 프레임 평균 ms)\n')
    tbl(['구간', 'E9 e9_prof (nd9 원본)', 'E11 e11_prof (mfsx, 크리티컬 패스)', '변화 ms', '비고'],
        [['gray', f'{g9("gray"):.2f}', f'{mean("gray_w"):.2f}', f'{mean("gray_w") - g9("gray"):+.2f}', ''],
         ['타일 해독', f'{g9("tile"):.2f}', f'{mean("tile_w"):.2f}', f'{mean("tile_w") - g9("tile"):+.2f}', 'E11 에서는 ROI 찾기와 겹친다(크리티컬은 둘 중 긴 쪽)'],
         ['ROI 찾기', f'{g9("roi_find"):.2f}', f'{mean("roi_find_w"):.2f} (보조 스레드)', f'{mean("roi_find_w") - g9("roi_find"):+.2f}', '보조 스레드에서 돌아 크리티컬에는 max(타일, 찾기) 로만 들어간다'],
         ['max(타일, 찾기)', f'{g9("tile") + g9("roi_find"):.2f} (합)', f'{mean("p_tile_find"):.2f}', f'{mean("p_tile_find") - g9("tile") - g9("roi_find"):+.2f}', ''],
         ['skipcov', f'{g9("skipcov"):.2f}', f'{mean("skipcov_w"):.2f}', f'{mean("skipcov_w") - g9("skipcov"):+.2f}', ''],
         ['ROI 해독', f'{g9("roi_dec"):.2f}', f'{mean("p_roi"):.2f} (max(워커, 보조))', f'{mean("p_roi") - g9("roi_dec"):+.2f}', 'rsplit=2 + dsc=0'],
         ['dec', f'{fv9["all"]["dec"]:.2f}', f'{dec:.2f}', f'{dec - fv9["all"]["dec"]:+.2f}', ''],
         ['wait (입력 스레드)', f'{fv9["all"]["wait"]:.2f}', f'{mean("wait"):.2f}', f'{mean("wait") - fv9["all"]["wait"]:+.2f}', '--motion post'],
         ['qwait', f'{fv9["all"]["qwait"]:.2f}', f'{mean("qwait"):.2f}', f'{mean("qwait") - fv9["all"]["qwait"]:+.2f}', ''],
         ['lag', f'{fv9["all"]["lag"]:.2f}', f'{mean("lag"):.2f}', f'{mean("lag") - fv9["all"]["lag"]:+.2f}', '']])

# ------------------------------------------------------------ 꼬리
P('## P95 꼬리 프레임 (lag >= 그 회차 P95): 어느 구간이 커서 생기나\n')
cols = [('wait', 'wait'), ('qwait', 'qwait'), ('dec_ms', 'dec'), ('gray_w', 'gray'), ('tile_w', '타일'), ('roi_find_w', 'ROI 찾기(보조)'), ('p_tile_find', 'max(타일, 찾기)'), ('skipcov_w', 'skipcov'),
        ('rdec_w_w', '워커 ROI'), ('rdec_a_w', '보조 ROI'), ('p_roi', 'max(워커, 보조 ROI)'), ('hidden', '숨긴 시간'), ('n_roi_dec', '해독 ROI 수'), ('n_cand', 'n_cand')]
rows = []
for c, lb in cols:
    inc = [r['m'][c][r['m'].is_tail].mean() - r['m'][c].mean() for r in runs]
    rows.append([lb, f'{mean(c):.2f}', f'{np.mean([r["m"][c][r["m"].is_tail].mean() for r in runs]):.2f}', f'{np.mean(inc):+.2f}', f'{min(inc):+.2f}~{max(inc):+.2f}'])
tbl(['성분/구간', '전체 평균', '꼬리 평균', '꼬리 − 전체', '회차별 범위'], rows)
P(f'- 꼬리 프레임 수 {[int(r["m"].is_tail.sum()) for r in runs]}, 꼬리의 ROI 찾기 크리티컬 비율 {ALL.find_crit[ALL.is_tail].mean() * 100:.1f}% (전체 {ALL.find_crit.mean() * 100:.1f}%).\n')

# ------------------------------------------------------------ 그림 값
fig = {}
for tag, mask in (('all', np.ones(len(ALL), bool)), ('tail', ALL.is_tail.values)):
    s = ALL[mask]
    fig[tag] = dict(n=int(mask.sum()), unexpl_pct=float((1 - s.ratio.mean()) * 100), unexpl_ms=float((s.dec_ms - s.crit).mean()),
                    wait=float(s.wait.mean()), qwait=float(s.qwait.mean()), dec=float(s.dec_ms.mean()), lag=float(s.lag.mean()), gray=float(s.f_gray.mean()), tile=float(s.f_tile.mean()),
                    find_resize=float(s.f_resize.mean()), find_grad=float(s.f_grad.mean()), find_box=float(s.f_box.mean()), roi_up=float(s.f_up.mean()), roi_zx=float(s.f_zx.mean()), hidden=float(s.hidden.mean()))
(OUT / 'fig_values_e11.json').write_text(json.dumps(fig, indent=1))
P('## 전후 비교 그림 값 (exp/e11_figure.py 가 읽음)\n')
P('막대는 크리티컬 패스 구간(gray, max(타일, 찾기), skipcov, max(워커 ROI, 보조 ROI))을 E9 그림의 범주로 나눈 것이고 합 = dec 다. 겹쳐서 숨긴 시간은 따로 그린다.\n')
tbl(['행', '프레임 수', 'dec', '기타', '타일 zxing', '찾기 기울기', '찾기 박스', 'ROI 확대', 'ROI zxing', '숨긴 시간', '설명되지 않는 몫 (1 − strict)', 'wait', 'qwait', 'lag'],
    [[t, fig[t]['n'], f'{fig[t]["dec"]:.1f}', f'{fig[t]["gray"] + fig[t]["find_resize"]:.1f}', f'{fig[t]["tile"]:.1f}', f'{fig[t]["find_grad"]:.1f}', f'{fig[t]["find_box"]:.1f}', f'{fig[t]["roi_up"]:.1f}', f'{fig[t]["roi_zx"]:.1f}',
      f'{fig[t]["hidden"]:.1f}', f'{fig[t]["unexpl_pct"]:.2f}% (≈ {fig[t]["unexpl_ms"]:.2f} ms)', f'{fig[t]["wait"]:.1f}', f'{fig[t]["qwait"]:.1f}', f'{fig[t]["lag"]:.1f}'] for t in ('all', 'tail')])
P('`기타` 칸에는 설명되지 않는 몫이 들어 있다(막대 길이 = dec 이므로 dec − 크리티컬 패스 합이 기타에 남는다).\n')
(OUT / 'analysis_11d.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
print('wrote', OUT / 'analysis_11d.md', f'({len(md)}줄)')
