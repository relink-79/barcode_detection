#!/usr/bin/env python3
"""E9 9d 결과표: results/exp/e9_off, e9_prof 3회씩으로 계획서 plans/E9_profile_nd9_20261214.md 단계 4 의 오염 판정, 타당성 기준 V1~V4,
그리고 계획 세션이 요청한 보고(P95 는 범위 안인데 큐가 밀린 회차, 6회 측정 구간의 journalctl 조회)를 만든다. 보드 측정 없음(기록 읽기 + journalctl 조회 한 번).
회차 i 는 e9_off, e9_prof 각각 시각 순서의 i 번째 폴더다(큐: r1 off→prof, r2 prof→off, r3 off→prof).
사용: venv-lab/bin/python exp/e9_table.py [--out results/e9/table_9d.txt]
"""
import argparse
import datetime as dt
import json
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'exp'))
import live_judge  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=str(ROOT / 'results/e9/table_9d.txt'))
a = ap.parse_args()
runs = {n: sorted((ROOT / 'results/exp' / n).glob('rep*/')) for n in ('e9_off', 'e9_prof', 'e8_mot')}
R = 3
assert len(runs['e9_off']) == R and len(runs['e9_prof']) == R, {k: len(v) for k, v in runs.items()}
S = {n: [json.load(open(d / 'summary.json')) for d in runs[n]] for n in runs}
cat = live_judge.load_catalog()
shelves = {e['shelf'] for e in map(json.loads, open(sorted((ROOT / 'results/exp/e8_live').glob('rep*/'))[0] / 'events.jsonl', encoding='utf-8')) if e.get('ev') == 'label'}
books = {c for c, m in cat.items() if m['shelf'] in shelves}
out = []
P = lambda *x: out.append(' '.join(str(v) for v in x))
codes_of = lambda d: {c['text'] for c in json.load(open(d / 'codes.json'))}
tg_time = lambda l: dt.datetime.strptime(re.match(r'(\d\d)-(\d\d)-(\d{4}) (\d\d:\d\d:\d\d)', l).expand(r'\3-\1-\2 \4'), '%Y-%m-%d %H:%M:%S')

P('# E9 9d 결과표 (exp/e9_table.py)')
P(f'회차 {R}개. 폴더(시각순):')
for i in range(R):
    P(f'  회차 {i + 1}: e9_off {runs["e9_off"][i].name} / e9_prof {runs["e9_prof"][i].name}')
P(f'  기준 비교 대상 e8_mot: {", ".join(d.name for d in runs["e8_mot"])}')
P()

# ---------------- 오염 판정
P('## 오염 판정 (계획서 단계 4: 측정 중 단계 0 깨짐 / oc_events > 0 / tj_max > 60 °C / e9_off P95 가 85~121 ms 밖)')
P('측정 중 단계 0 은 큐 로그(results/run_queue_e9.log)에서 회차 시작 전 3번 연속 보드 비움, 가용 메모리 4,368/4,396/4,402 MB(기준 3,800), RustDesk 0건, VS Code 없음으로 확인했고, 회차 종료 직후 재확인 경고("주의")는 없었다.')
bad = []
for n in ('e9_off', 'e9_prof'):
    for i, s in enumerate(S[n]):
        flags = []
        if s['oc_events'] > 0:
            flags.append('oc_events>0')
        if s['tj_max'] > 60:
            flags.append('tj_max>60')
        if n == 'e9_off' and not (85 <= s['lag_p95_ms'] <= 121):
            flags.append('P95 범위 밖')
        bad += [(n, i + 1, f) for f in flags]
        P(f'  {n} 회차 {i + 1}: oc_events {s["oc_events"]}, tj_max {s["tj_max"]:.1f} °C, P95 {s["lag_p95_ms"]:.1f} ms, tj_before {s["tj_before"]:.1f} → ' + ('오염: ' + ', '.join(flags) if flags else '정상'))
P('  →', '오염 회차 없음' if not bad else f'오염 회차 있음 {bad}')
P()

# ---------------- V1
rows = []
for i in range(R):
    c = codes_of(runs['e9_off'][i])
    rows.append((len(books & c), len(books), [c == codes_of(d) for d in runs['e8_mot']], sorted(c - codes_of(runs['e8_mot'][0])), sorted(codes_of(runs['e8_mot'][0]) - c)))
e8_same = len({frozenset(codes_of(d)) for d in runs['e8_mot']}) == 1
v1 = all(r[0] == 284 and r[1] == 301 and all(r[2]) for r in rows)
P('## V1 e9_off 회귀: 각 회 284/301, 코드 집합 = E8 e8_mot 코드 집합')
P(f'  (E8 e8_mot 3회의 코드 집합끼리 {"같다" if e8_same else "다르다"})')
for i, r in enumerate(rows):
    P(f'  회차 {i + 1}: e9_off {r[0]}/{r[1]}, e8_mot 3회와 코드 집합 같음 {r[2]}' + ('' if all(r[2]) else f' (e9_off만 {r[3]}, e8_mot[0]만 {r[4]})'))
P('  →', '충족' if v1 else '미충족')
P()

# ---------------- V2
P('## V2 계측이 결과를 바꾸지 않음: e9_prof 각 회 코드 집합 = 같은 회차 e9_off')
v2 = True
for i in range(R):
    cp, co = codes_of(runs['e9_prof'][i]), codes_of(runs['e9_off'][i])
    ok = cp == co
    v2 &= ok
    P(f'  회차 {i + 1}: e9_prof {len(books & cp)}/{len(books)} (전체 {len(cp)}개), e9_off {len(books & co)}/{len(books)} (전체 {len(co)}개), 코드 집합 같음 {ok}' + ('' if ok else f' (prof만 {sorted(cp - co)}, off만 {sorted(co - cp)})'))
P('  →', '충족' if v2 else '미충족')
P()

# ---------------- V3
P('## V3 계측 비용: 3회 평균 P95 e9_prof − e9_off ≤ 5 ms, 3회 평균 전력 차 ≤ 0.15 W, e9_prof 각 회 30 fps · drop_pct 0%')
res3 = {}
for num, key, lim, unit, name in ((0, 'lag_p95_ms', 5, 'ms', 'P95'), (1, 'power_mean_w', 0.15, 'W', '전력')):
    m = [s[key] for s in S['e9_off']]
    l = [s[key] for s in S['e9_prof']]
    d = st.mean(l) - st.mean(m)
    res3[num] = d <= lim
    P(f'  3회 평균 {name}: e9_off ' + ', '.join(f'{v:.3f}' for v in m) + f' 평균 {st.mean(m):.3f} / e9_prof ' + ', '.join(f'{v:.3f}' for v in l) + f' 평균 {st.mean(l):.3f} → 차이 {d:+.3f} {unit} → {"충족" if res3[num] else "미충족"}')
ok_fps = True
for i, s in enumerate(S['e9_prof']):
    good = round(s['proc_fps']) == 30 and s['drop_pct'] == 0
    ok_fps &= good
    P(f'  e9_prof 회차 {i + 1}: proc_fps {s["proc_fps"]:.2f}, input_fps {s["input_fps_actual"]:.2f}, drop_pct {s["drop_pct"]}, 처리 {s["processed"]}/{s["frames_total"]}, job_drop {s["job_drop"]} → {"충족" if good else "미충족"}')
v3 = res3[0] and res3[1] and ok_fps
P('  →', '충족' if v3 else '미충족')
P('  (참고, 기준 아님) 같은 회차 쌍별 차이: ' + ', '.join(f'r{i + 1} P95 {S["e9_prof"][i]["lag_p95_ms"] - S["e9_off"][i]["lag_p95_ms"]:+.2f} ms, 전력 {S["e9_prof"][i]["power_mean_w"] - S["e9_off"][i]["power_mean_w"]:+.3f} W' for i in range(R)))
P()

# ---------------- V4
P('## V4 분해가 빠짐없음: e9_prof 각 회, 단계 합 / dec 의 프레임 평균 ≥ 0.95 (단계 합 = gray+tile+roi_find+skipcov+roi_dec, dec = 워커가 decoder() 를 부른 벽시계 시간)')
v4 = True
for i, d in enumerate(runs['e9_prof']):
    fp = pd.read_csv(d / 'frames_prof.csv')
    r_ = fp.stage_sum_ms / fp.dec_ms
    ok = r_.mean() >= 0.95
    v4 &= ok
    meta = json.load(open(d / 'prof_meta.json'))
    P(f'  회차 {i + 1}: 프레임 {len(fp)}개, 평균 {r_.mean():.4f}, 최솟값 {r_.min():.4f}, 5% 분위 {r_.quantile(0.05):.4f} → {"충족" if ok else "미충족"}  (MAX_ROIS 초과 후보 프레임 {meta["frames_max_rois"]}개, 평균 사용 코어 {meta["mean_cores"]:.2f})')
P('  →', '충족' if v4 else '미충족')
P()
P('## 타당성 요약')
P(f'  V1 {"충족" if v1 else "미충족"} / V2 {"충족" if v2 else "미충족"} / V3 {"충족" if v3 else "미충족"} / V4 {"충족" if v4 else "미충족"}')
P('  (V1·V2·V4 중 하나라도 미충족이면 분석하지 않고 보고, V3 미충족이면 분해 결과에 "계측이 지연을 바꿈" 표시를 달아 비율 위주로만 보고 — 계획서 단계 4)')
P()

# ---------------- 참고: 지연 구성 (기준 아님)
P('## 참고(기준 아님): 지연 구성과 큐 밀림 (frames.csv, 회차별)')
P('  tail = lag ≥ 그 회차 P95 인 프레임. qroll = qwait 의 1초(30프레임) 이동평균 최댓값. 계획 세션 요청: P95 가 범위 안인데 큐가 크게 밀린 회차가 있는지.')
P('  | 설정 | 회차 | P95 | lag 평균 | wait | qwait 평균 | dec 평균 | tail qwait | tail dec | qwait 최대 | qroll 최대 | job_drop | tail qwait 가 e9_off 3회 중앙값의 3배 이상 |')
P('  |---|---|---|---|---|---|---|---|---|---|---|---|---|')
tq = {}
for n in ('e9_off', 'e9_prof'):
    for i, d in enumerate(runs[n]):
        f = pd.read_csv(d / 'frames.csv')
        p95 = np.percentile(f.lag, 95)
        t = f[f.lag >= p95]
        tq[(n, i)] = t.qwait.mean()
        tq[(n, i, 'row')] = (n, i + 1, p95, f.lag.mean(), f.wait.mean(), f.qwait.mean(), f.dec_cpu.mean(), t.qwait.mean(), t.dec_cpu.mean(), f.qwait.max(),
                             f.qwait.rolling(30, center=True, min_periods=15).mean().max(), S[n][i]['job_drop'])
med = st.median([tq[('e9_off', i)] for i in range(R)])
for n in ('e9_off', 'e9_prof'):
    for i in range(R):
        r = tq[(n, i, 'row')]
        P(f'  | {r[0]} | {r[1]} | {r[2]:.1f} | {r[3]:.1f} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.1f} | {r[7]:.2f} | {r[8]:.1f} | {r[9]:.1f} | {r[10]:.1f} | {r[11]} | {"예" if r[7] >= 3 * med else "아니오"} |')
P(f'  (e9_off 3회 꼬리 qwait 중앙값 {med:.2f} ms. e7_mot-1 의 사건은 꼬리 qwait 54.3 ms, qroll 106.7 ms, job_drop 20 이었다 — level1.md)')
P()

# ---------------- journalctl (한 번 조회)
P('## 6회 측정 구간의 journalctl 조회 (조회 한 번, 계획 세션 승인: 6회가 모두 끝난 뒤)')
wins = []
for n in ('e9_off', 'e9_prof'):
    for i, d in enumerate(runs[n]):
        ln = (d / 'tegrastats.log').read_text().splitlines()
        wins.append((f'{n}-{i + 1}', tg_time(ln[0]), tg_time(ln[-1])))
wins.sort(key=lambda w: w[1])
lo, hi = wins[0][1], wins[-1][2] + dt.timedelta(seconds=1)
txt = subprocess.run(['journalctl', '--since', lo.strftime('%Y-%m-%d %H:%M:%S'), '--until', hi.strftime('%Y-%m-%d %H:%M:%S'), '--no-pager', '-o', 'short-precise'], capture_output=True, text=True).stdout.splitlines()
evs = []
for l_ in txt:
    m = re.match(r'\w+ +\d+ (\d\d:\d\d:\d\d)\.\d+ \S+ ([^\[:]+)', l_)
    if m:
        evs.append((dt.datetime.strptime(f'{lo:%Y-%m-%d} {m.group(1)}', '%Y-%m-%d %H:%M:%S'), m.group(2).strip(), l_))
P(f'  조회 범위 {lo:%m-%d %H:%M:%S} ~ {hi:%H:%M:%S}, 전체 {len(evs)}줄. 시각은 각 회차의 tegrastats 첫 줄(초 단위, 어긋남 약 1초)부터의 초.')
for name, t0, t1 in wins:
    mine = [(round((t - t0).total_seconds()), prog, l_) for t, prog, l_ in evs if t0 <= t <= t1 + dt.timedelta(seconds=1)]
    own = [e for e in mine if 'run-' in e[2] and ('Started' in e[2] or 'Consumed' in e[2])]
    mine = [e for e in mine if e not in own]
    cnt = {}
    for _, prog, _l in mine:
        cnt[prog] = cnt.get(prog, 0) + 1
    P(f'  {name} ({t0:%H:%M:%S}~{t1:%H:%M:%S}, {int((t1 - t0).total_seconds())}초): 측정 프로세스 자신의 systemd scope 줄 {len(own)}개 제외 {len(mine)}줄' + (' → ' + ', '.join(f'{k} {v}' for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])) if mine else ''))
    for off, prog, l_ in mine[:15]:
        P(f'      +{off}s {prog} | {l_.split(" ", 5)[-1][:110]}')
in_any = [e for e in evs if any(t0 <= e[0] <= t1 + dt.timedelta(seconds=1) for _, t0, t1 in wins)]
P(f'  회차 밖(회차 사이 대기 중) 줄: {len(evs) - len(in_any)}개 (보고하지 않음)')
P()
Path(a.out).write_text('\n'.join(out) + '\n', encoding='utf-8')
print('\n'.join(out))
