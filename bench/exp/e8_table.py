"""E8 8c 결과표: results/exp/e8_mot, e8_live 의 회차별 summary.json 으로 기준 1~7 과 보고만 할 값을 만든다. 기준은 계획서 plans/E8_live_judge_20261213.md 단계 3 표 그대로.
회차 i 의 e8_mot 와 e8_live 는 각각 시각 순서의 i 번째 폴더로 짝짓는다. 기준 6 은 e8_live 각 회의 obs.json·motion.csv 로 사후 계산(E7 12-3 명령)을 results/e8/posthoc/<rep>/ 에 만들어
live_eval.py 로 events.jsonl 과 비교한다(8b 기준 1·2·3·6).
사용: venv-lab/bin/python exp/e8_table.py [--out results/e8/table_8c.txt]
"""
import argparse
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / 'venv-lab' / 'bin' / 'python')
sys.path.insert(0, str(ROOT / 'exp'))
import live_judge  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=str(ROOT / 'results' / 'e8' / 'table_8c.txt'))
a = ap.parse_args()
runs = {n: sorted((ROOT / 'results' / 'exp' / n).glob('rep*/')) for n in ('e8_mot', 'e8_live')}
R = min(len(runs['e8_mot']), len(runs['e8_live']))
S = {n: [json.load(open(d / 'summary.json')) for d in runs[n][:R]] for n in runs}
cat = live_judge.load_catalog()
labels = {c.upper() for c in ()}  # 서가 집합은 e8_live 의 label 이벤트에서(회차마다) 얻는다
out = []
P = lambda *x: out.append(' '.join(str(v) for v in x))


def codes_of(d):
    return {c['text'] for c in json.load(open(d / 'codes.json'))}


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q / 100 * (len(v) - 1))))] if v else None


res = {}
P(f'회차 {R}개 (e8_mot {len(runs["e8_mot"])}개, e8_live {len(runs["e8_live"])}개 폴더)')
for i in range(R):
    P(f'  회차 {i + 1}: e8_mot {runs["e8_mot"][i].name} / e8_live {runs["e8_live"][i].name}')
P()

# 기준 1
rows = []
for i in range(R):
    dm, dl = runs['e8_mot'][i], runs['e8_live'][i]
    cm, cl = codes_of(dm), codes_of(dl)
    ev = [json.loads(l) for l in open(dl / 'events.jsonl') if l.strip()]
    shelves = {e['shelf'] for e in ev if e['ev'] == 'label'}
    books = {c for c, m in cat.items() if m['shelf'] in shelves}
    rec = len(books & cl)
    rows.append((rec, len(books), cl == cm, sorted(cl - cm), sorted(cm - cl), len(books & cm)))
res[1] = all(r[0] == 284 and r[1] == 301 and r[2] for r in rows)
P('기준 1  e8_live 각 회 284/301, 코드 집합 = 같은 회차 e8_mot')
for i, r in enumerate(rows):
    P(f'  회차 {i + 1}: e8_live {r[0]}/{r[1]}, e8_mot {r[5]}/{r[1]}, 코드 집합 같음 {r[2]}' + ('' if r[2] else f' (live만 {r[3]}, mot만 {r[4]})'))
P('  →', '충족' if res[1] else '미충족')

# 기준 2
P('기준 2  e8_live 각 회 30 fps(proc_fps 를 정수로 반올림), drop_pct 0%')
ok2 = True
for i, s in enumerate(S['e8_live']):
    good = round(s['proc_fps']) == 30 and s['drop_pct'] == 0
    ok2 &= good
    P(f'  회차 {i + 1}: proc_fps {s["proc_fps"]:.2f}, input_fps {s["input_fps_actual"]:.2f}, drop_pct {s["drop_pct"]}, 처리 {s["processed"]}/{s["frames_total"]}, job_drop {s["job_drop"]}')
res[2] = ok2
P('  →', '충족' if ok2 else '미충족')

# 기준 3
P('기준 3  e8_live 각 회 judge_ms_p95 ≤ 1 ms, judge_ms_total ≤ 1,000 ms')
ok3 = True
for i, s in enumerate(S['e8_live']):
    good = s['judge_ms_p95'] <= 1 and s['judge_ms_total'] <= 1000
    ok3 &= good
    P(f'  회차 {i + 1}: p95 {s["judge_ms_p95"]:.3f} ms, total {s["judge_ms_total"]:.1f} ms, mean {s["judge_ms_mean"]:.3f}, max {s["judge_ms_max"]:.2f}, 호출 {s["judge_calls"]}, 이벤트 {s["judge_events"]}')
res[3] = ok3
P('  →', '충족' if ok3 else '미충족')

# 기준 4, 5
for num, key, lim, unit, name in ((4, 'lag_p95_ms', 5, 'ms', '지연 P95'), (5, 'power_mean_w', 0.15, 'W', '전력')):
    m = [s[key] for s in S['e8_mot']]
    l = [s[key] for s in S['e8_live']]
    diff = st.mean(l) - st.mean(m)
    res[num] = diff <= lim
    P(f'기준 {num}  3회 평균 {name}: e8_live − e8_mot ≤ {lim} {unit}')
    P('  e8_mot ', ', '.join(f'{v:.3f}' for v in m), f'평균 {st.mean(m):.3f}')
    P('  e8_live', ', '.join(f'{v:.3f}' for v in l), f'평균 {st.mean(l):.3f}')
    P(f'  차이 {diff:+.3f} {unit}  → ', '충족' if res[num] else '미충족')

# 기준 6
P('기준 6  e8_live 각 회: events.jsonl 최종 상태 = 같은 회 obs.json·motion.csv 사후 계산 (8b 기준 1·2·3·6)')
ok6 = True
for i in range(R):
    d = runs['e8_live'][i]
    o = ROOT / 'results' / 'e8' / 'posthoc' / d.name
    o.mkdir(parents=True, exist_ok=True)
    run = lambda args_, f: subprocess.run([PY] + args_, stdout=open(o / f, 'w'), stderr=open(o / (f + '.err'), 'w'), cwd=ROOT, check=True)
    run(['exp/nd_order.py', '--obs', str(d / 'obs.json'), '--motion', str(d / 'motion.csv'), '--out', str(o / 'nd')], 'nd_order.txt')
    run(['exp/order_eval.py', '--codes', str(o / 'nd_codes.json'), '--out', str(o / 'order.json')], 'order.txt')
    run(['exp/shelf_assign.py', '--obs', str(o / 'nd_obs.json'), '--out', str(o / 'shelf.json')], 'shelf.txt')
    r = subprocess.run([PY, 'exp/live_eval.py', '--events', str(d / 'events.jsonl'), '--post', str(o), '--obs', str(d / 'obs.json'), '--json', str(o / 'live_eval.json')],
                       cwd=ROOT, capture_output=True, text=True, check=True)
    e = json.load(open(o / 'live_eval.json'))
    ok6 &= e['pass_1_2_3_6']
    P(f'  회차 {i + 1} ({d.name}): 후보 {e["c1_cands"]["live"]}/{e["c1_cands"]["post"]} 일치 {e["c1_cands"]["ok"]}, 서가·분류 {e["c2_assign"]["ok"]} '
      f'(정위치 {e["c2_assign"]["counts"].get("정위치", 0)}, 타서가 {e["c2_assign"]["counts"].get("타서가", 0)}, 미등록 {e["c2_assign"]["counts"].get("미등록", 0)}), '
      f'label/close {e["c3_labels"]["labels"]}/{e["c3_labels"]["closes"]}, 미확인 {e["c6_missing"]["live"]}/{e["c6_missing"]["post"]} 일치 {e["c6_missing"]["ok"]}  → 1·2·3·6 {"충족" if e["pass_1_2_3_6"] else "미충족"}')
    P(f'      참고(8b 4·5번 성격, 기준 아님): 확정 후보가 마지막 관측 전에 켜짐 {e["c4_first_on_before_last_obs"]["ok_n"]}/{e["c4_first_on_before_last_obs"]["of"]}, 잘못 켜진 {e["c5_spurious"]["n"]}권 {e["c5_spurious"]["books"]}, '
      f'지연 중앙값/최대 {e["report"]["delay_median_s"]}/{e["report"]["delay_max_s"]} s, 이벤트 {e["report"]["events"]}개 {e["report"]["bytes"]} B')
res[6] = ok6
P('  →', '충족' if ok6 else '미충족')

# 기준 7
P('기준 7  emit_errors 0')
ok7 = all(s['emit_errors'] == 0 for s in S['e8_live'])
for i, s in enumerate(S['e8_live']):
    P(f'  회차 {i + 1}: emit_errors {s["emit_errors"]}, judge_exceptions {s["judge_exceptions"]}, emit_bytes {s["emit_bytes"]}')
res[7] = ok7
P('  →', '충족' if ok7 else '미충족')

P()
P('종합: ' + ', '.join(f'{k}번 {"충족" if v else "미충족"}' for k, v in sorted(res.items())))
P()
P('보고만 할 것')
P('  절대 P95(ms, 목표 100):')
for n in ('e8_mot', 'e8_live'):
    P('   ', n, ', '.join(f'{s["lag_p95_ms"]:.1f}' for s in S[n]), f'평균 {st.mean(s["lag_p95_ms"] for s in S[n]):.1f}')
for key, name, f in (('cpu_util_mean', 'CPU 평균 사용률(%)', '{:.1f}'), ('power_mean_w', '평균 전력(W)', '{:.3f}'), ('lag_p50_ms', 'P50 지연(ms)', '{:.1f}'), ('lag_p99_ms', 'P99 지연(ms)', '{:.1f}'),
                     ('job_drop', 'job_drop', '{}'), ('tj_max', 'tj_max(°C)', '{:.1f}'), ('oc_events', 'oc_events', '{}'), ('ram_peak_mb', 'RAM 최대(MB)', '{:.0f}')):
    P(f'  {name}:')
    for n in ('e8_mot', 'e8_live'):
        v = [s[key] for s in S[n]]
        P('   ', n, ', '.join(f.format(x) for x in v), f'평균 {st.mean(v):.2f}')
    if key in ('cpu_util_mean',):
        P(f'    차이(live − mot, 평균) {st.mean(s[key] for s in S["e8_live"]) - st.mean(s[key] for s in S["e8_mot"]):+.2f}')
P('  judge_ms 분포(회차별, 호출 1회 단위):')
for i in range(R):
    v = json.load(open(runs['e8_live'][i] / 'judge_ms.json'))
    P(f'    회차 {i + 1}: n {len(v)}, p50 {pct(v, 50):.3f}, p95 {pct(v, 95):.3f}, p99 {pct(v, 99):.3f}, max {max(v):.2f}, 1 ms 초과 {sum(x > 1 for x in v)}개, 합 {sum(v):.0f} ms')
P('  late_obs / late_new_books(마감된 서가의 책이 마감 뒤에 관측된 횟수 / 마감 뒤 처음 읽힌 책 수):')
for i, s in enumerate(S['e8_live']):
    P(f'    회차 {i + 1}: late_obs {s["judge_late_obs"]}, late_new_books {s["judge_late_new_books"]}')
Path(a.out).write_text('\n'.join(out) + '\n')
print('\n'.join(out))
