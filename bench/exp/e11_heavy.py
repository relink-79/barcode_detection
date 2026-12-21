#!/usr/bin/env python3
"""E11 11e 용: 무거운 구간(프레임 3955~3970)의 설정·회차별 최대 lag, 구간 평균 lag, 구간 최대 qwait, 실행 전체의 qmax·job_drop·P95. 계획서 9-9절 요청.
11c 의 기존 기록(results/e11/live_runs.jsonl 의 status=ok 18회, frames.csv, summary.json)만 읽는다. 새 보드 측정 없음.
구간은 e11_m 라운드 1 에서 큐가 4 까지 차고 job 1개를 버린 곳이다(프레임 3968 해독 안 됨).
사용: venv-lab/bin/python exp/e11_heavy.py [--lo 3955 --hi 3970]  → results/e11/heavy_interval.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--lo', type=int, default=3955)
ap.add_argument('--hi', type=int, default=3970)
a = ap.parse_args()
recs = [json.loads(x) for x in (ROOT / 'results/e11/live_runs.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
recs = [r for r in recs if r['status'] == 'ok']
order = ['e11_base', 'e11_m', 'e11_mf', 'e11_mfs', 'e11_mfsx', 'e11_last_t2']
L = [f'# E11 무거운 구간 (프레임 {a.lo}~{a.hi}) 설정·회차별 lag, 큐 (11c 기존 기록)', '',
     f'11c 의 status=ok {len(recs)}회. 구간 = 프레임 {a.lo}~{a.hi} ({a.hi - a.lo + 1}프레임): 서가 B 쪽(E9 구간표의 k 3062~4336)에 있고, 오프라인으로 확인한 프레임 3955·3960·3968 은 해독 ROI 가 39·40·36개였다. e11_m 라운드 1 에서 큐가 가득 차 job 1개를 버린 곳(프레임 3968)이다. '
     '최대 lag·평균 lag·최대 qwait 는 이 구간의 프레임 값이고, qmax·job_drop·P95 는 실행 전체 값이다. 새 측정 없음.', '',
     '| 설정 | 회차 | 폴더 | 구간 최대 lag ms | 구간 평균 lag ms | 구간 최대 qwait ms | 구간 평균 dec ms | 큐 최대(qmax) | job_drop | P95 ms (실행 전체) |', '|---|---|---|---|---|---|---|---|---|---|']
agg = {}
for cfg in order:
    for r in sorted((x for x in recs if x['cfg'] == cfg), key=lambda x: x['round']):
        d = ROOT / 'results/exp' / cfg / r['dir']
        fr = pd.read_csv(d / 'frames.csv')
        s = json.loads((d / 'summary.json').read_text())
        w = fr[(fr.k >= a.lo) & (fr.k <= a.hi)]
        row = dict(maxlag=w.lag.max(), meanlag=w.lag.mean(), maxq=w.qwait.max(), dec=w.dec_cpu.mean(), qmax=s['qmax'], jd=s['job_drop'], p95=s['lag_p95_ms'])
        agg.setdefault(cfg, []).append(row)
        L.append(f'| {cfg} | {r["round"]} | {r["dir"]} | {row["maxlag"]:.0f} | {row["meanlag"]:.0f} | {row["maxq"]:.0f} | {row["dec"]:.0f} | {row["qmax"]} | {row["jd"]} | {row["p95"]:.1f} |')
L += ['', '## 설정별 (3회)', '', '| 설정 | 구간 최대 lag (회차별) | 구간 평균 lag 평균 | 구간 최대 qwait 평균 | qmax (회차별) | job_drop 합 | P95 평균 |', '|---|---|---|---|---|---|---|']
for cfg in order:
    rs = agg.get(cfg, [])
    if rs:
        ml = ', '.join('%.0f' % x['maxlag'] for x in rs)
        L.append(f'| {cfg} | {ml} | {np.mean([x["meanlag"] for x in rs]):.0f} | {np.mean([x["maxq"] for x in rs]):.0f} | {", ".join(str(x["qmax"]) for x in rs)} | {sum(x["jd"] for x in rs)} | {np.mean([x["p95"] for x in rs]):.1f} |')
L += ['', '- 해석(측정값만): 큐 길이 한도는 4 이고 `drop_oldest` 라 qmax 가 4 에 닿으면 job 이 버려질 수 있다. e11_m 라운드 1 외에는 qmax 4 가 없었고 job_drop 도 없었다.',
      '- `--motion post` 로 base 의 뒤쪽 대기(wait 7.5 → 0.36 ms)가 줄어 입력이 더 일정하게 들어가고, 이 구간에서 큐가 더 찬다는 가설은 **검증하지 않은 추정**이다(e11_m 한 회차에서만 일어났다).']
(ROOT / 'results/e11/heavy_interval.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L))
