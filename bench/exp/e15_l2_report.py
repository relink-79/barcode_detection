#!/usr/bin/env python3
"""Summarize E15 L2 live runs using the existing E13/E14 evaluators."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e13_report as R  # noqa: E402
import e14_live as L  # noqa: E402

OUT = ROOT / 'results/e15/l2'
EXP = ROOT / 'results/exp'
NAMES = ('e15_l2_r1', 'e15_l2_a4_1', 'e15_l2_r2', 'e15_l2_a4_2',
         'e15_l2_r3', 'e15_l2_a4_3', 'e15_l2_a2_ref', 'e15_l2_s4_ref')
PAIR = {'e15_l2_r1': 1, 'e15_l2_a4_1': 1, 'e15_l2_r2': 2, 'e15_l2_a4_2': 2,
        'e15_l2_r3': 3, 'e15_l2_a4_3': 3, 'e15_l2_a2_ref': 1, 'e15_l2_s4_ref': 1}
J = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
JL = lambda p: [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]


def run_dir(name):
    xs = sorted((EXP / name).glob('rep*'))
    assert len(xs) == 1 and (xs[0] / 'summary.json').exists(), (name, xs)
    return xs[0]


def text_set(d):
    return {x['text'] for x in J(d / 'codes.json')}


def book_set(texts):
    return {t for t in texts if t in R.GT}


def f1(s):
    return s['lag_p95_ms'] <= 80 and round(s['proc_fps']) == 30 and s['drop_pct'] == 0 and s['job_drop'] == 0


def selection_check(d, arm):
    off = J(ROOT / f'results/e14/offline/{arm}.json')['sel_log']
    live = JL(d / 'fb_sel.jsonl')
    expected, actual = {}, {}
    for k, x1, y1, x2, y2 in off:
        expected.setdefault(int(k), []).append((x1, y1, x2, y2))
    for x in live:
        actual.setdefault(int(x['k']), []).append(tuple(x['box']))
    missing = sorted(set(actual) - set(expected))
    mismatch = sorted(k for k in actual if k in expected and actual[k] != expected[k])
    return dict(live_frames=len(actual), offline_frames=len(expected), matched_frames=sum(actual[k] == expected[k] for k in actual if k in expected),
                common_frames=sum(k in expected for k in actual), missing_from_offline=missing, mismatched_frames=mismatch,
                exact=not missing and not mismatch)


def output_check(d, arm):
    off = J(ROOT / f'results/e14/offline/{arm}.json')
    live = JL(d / 'fb_obs.jsonl')
    key = lambda x: (int(x['k']), tuple(x['roi']), x['text'], None if x['c'] is None else tuple(x['c']))
    a, b = {key(x) for x in live}, {key(x) for x in off['fb_log']}
    texts = text_set(d)
    return dict(live_records=len(live), offline_records=len(off['fb_log']), exact_records=len(a & b),
                live_only=len(a - b), offline_only=len(b - a), combined_texts_equal=texts == set(off['texts']),
                first_frame_equal={x['text']: x['first_frame'] for x in J(d / 'codes.json')} == off['first_frame'])


def main():
    dirs = {n: run_dir(n) for n in NAMES}
    cx = R.Ctx()
    verd_path = L.VERD14D if L.VERD14D.exists() else L.VERD14C
    verdicts = J(verd_path)
    records = {}
    for name, d in dirs.items():
        s = J(d / 'summary.json')
        f = list(csv.DictReader(open(d / 'frames.csv', newline='', encoding='utf-8')))
        dec = [float(x['dec_cpu']) for x in f]
        records[name] = dict(d=d, s=s, dec_mean=float(np.mean(dec)), dec_p95=float(np.percentile(dec, 95)),
                             ph=L.posthoc(d, f'e15_l2_{name}'), texts=text_set(d))

    for name, rec in records.items():
        base_name = f'e15_l2_r{PAIR[name]}'
        base = records[base_name]
        rec['motion_equal'] = (rec['d'] / 'motion.csv').read_bytes() == (base['d'] / 'motion.csv').read_bytes()
        ph = rec['ph']
        rec['F1'] = f1(rec['s'])
        rec['F2'] = ph['pair'] >= .995 and ph['known'] and ph['labels'] == 12 and not ph['cross'] and rec['motion_equal']
        rec['books'] = book_set(rec['texts'])
        rec['F3'] = rec['books'] >= base['books']
        rec['lost'] = sorted(base['books'] - rec['books'])
        if name.startswith('e15_l2_a') or name == 'e15_l2_s4_ref':
            arm = 'Zrrandf_2' if name == 'e15_l2_a2_ref' else 'Zrrandf_4'
            res, _ = L.fb_res(rec['d'], L.ZR2)
            rec['ev'] = R.evaluate_arm(arm, res, dict(texts=sorted(base['texts'])), cx,
                                       {arm: verdicts.get(arm, {})})
            st = J(rec['d'] / 'fb_stats.json')
            rec['fb_stats'] = st
            rec['async'] = rec['s'].get('fb_async')
            rec['selection'] = selection_check(rec['d'], arm)
            rec['outputs'] = output_check(rec['d'], arm)
            tr = rec['ev']['tr']
            rec['F4'] = (rec['ev']['n_loc'] >= 1 and not rec['ev']['new_unl'] and not tr['wrong']
                         and not tr['pend'] and not tr['unk'] and tr['cap_ok'])
            rec['fallback_latency_ok'] = (None if rec['async'] is None else
                                          rec['async']['latency_p95_ms'] is not None and rec['async']['latency_p95_ms'] <= 500)
            rec['fb_drop_ok'] = st['fb_drop'] == 0
            rec['offline_equal_if_no_drop'] = (rec['async'] is None or st['fb_drop'] > 0 or
                                               (rec['outputs']['exact_records'] == rec['outputs']['offline_records']
                                                and rec['outputs']['live_only'] == 0
                                                and rec['outputs']['combined_texts_equal']
                                                and rec['outputs']['first_frame_equal']))
            rec['purpose_more'] = rec['ev']['n_loc'] > 0
            rec['pass'] = (None if rec['async'] is None else
                           all((rec['F1'], rec['F2'], rec['F3'], rec['F4'], rec['fallback_latency_ok'],
                                rec['fb_drop_ok'], rec['selection']['exact'], rec['offline_equal_if_no_drop'])))

    offcheck = J(OUT / 'fbcheck_k4_t1.json')
    assert all(offcheck['checks'].values()) and offcheck['request_rate_per_busy_s'] >= 156
    assert len([n for n in NAMES if n.startswith('e15_l2_r')]) == 3
    assert all(records[n]['selection']['exact'] for n in ('e15_l2_a4_1', 'e15_l2_a4_2', 'e15_l2_a4_3', 'e15_l2_a2_ref'))
    assert records['e15_l2_a2_ref']['fb_stats']['fb_drop'] == 0
    assert records['e15_l2_a2_ref']['outputs']['exact_records'] == records['e15_l2_a2_ref']['outputs']['offline_records']
    assert records['e15_l2_a2_ref']['outputs']['combined_texts_equal'] and records['e15_l2_a2_ref']['outputs']['first_frame_equal']

    rows = []
    for name, rec in records.items():
        s = rec['s']
        row = dict(name=name, pair=PAIR[name], p95=s['lag_p95_ms'], fps=s['proc_fps'], drop=s['drop_pct'], job_drop=s['job_drop'],
                   dec_mean=rec['dec_mean'], dec_p95=rec['dec_p95'], power=s['power_mean_w'], code128=s['unique_code128'],
                   F1=rec['F1'], F2=rec['F2'], F3=rec['F3'], motion_equal=rec['motion_equal'], ph=rec['ph'], lost=rec['lost'])
        if 'async' in rec:
            ev, st, a = rec['ev'], rec['fb_stats'], rec['async']
            row.update(F4=rec['F4'], location_new=ev['n_loc'], new_books=ev['new_books'], new_unlisted=len(ev['new_unl']),
                       wrong=len(ev['tr']['wrong']), pending=len(ev['tr']['pend']) + len(ev['tr']['unk']), cap_ok=ev['tr']['cap_ok'],
                       fb_requests=st['tries'] if a is None else a['requests'], fb_completed=None if a is None else a['completed'],
                       fb_drop=st['fb_drop'], fb_errors=st['fb_async_errors'], fb_qmax=None if a is None else a['qmax'],
                       fb_latency_p95_ms=None if a is None else a['latency_p95_ms'],
                       accepted_latency_p95_ms=None if a is None else a['accepted_latency_p95_ms'],
                       service_req_s=None if a is None else a['request_rate_per_busy_s'], selection=rec['selection'], outputs=rec['outputs'],
                       fallback_latency_ok=rec['fallback_latency_ok'], purpose_more=rec['purpose_more'], pass_=rec['pass'])
        rows.append(row)

    by = {r['name']: r for r in rows}
    pairs = []
    for i in (1, 2, 3):
        b, a = by[f'e15_l2_r{i}'], by[f'e15_l2_a4_{i}']
        pairs.append(dict(pair=i, p95_delta=a['p95'] - b['p95'], lag_mean_delta=records[f'e15_l2_a4_{i}']['s']['lag_mean_ms'] - records[f'e15_l2_r{i}']['s']['lag_mean_ms'],
                          dec_mean_delta=a['dec_mean'] - b['dec_mean'], dec_p95_delta=a['dec_p95'] - b['dec_p95'], power_delta=a['power'] - b['power']))

    report = [
        '# E15 15d L2 비동기 fallback 실시간 결과', '',
        '입력은 MJPG 1080p 영상 전체 4,337프레임, 실시간 30fps, worker 3, queue 4/drop_oldest, `--motion post`, `cvt=2`, `aff` off. R은 `fbk=2` 동기, L2 안은 `fbk=4;fbasync=1;fbq=16;fbthreads=1`이다. 회차 순서는 R1–async4-1–R2–async4-2–R3–async4-3–async2 참고–sync4 참고다.',
        '- E14 사전 조건: 위치 확인 새 책은 randf k=2의 5권에서 k=4의 9권으로 늘어 k=4 비교를 진행했다. 15c 오프라인 비동기 k=4는 선택·출력·전체 텍스트·첫 프레임 동일성 검사를 모두 통과했고, 306.62 req/s로 156 req/s 기준을 넘어 전용 스레드 1개를 유지했다.',
        '- 모든 회차의 단계 0과 오염 검사는 통과했다. R 회차 P95가 80ms를 넘은 경우도 오염이 없으면 유효하다는 계획서 9-4 규칙에 따라 그대로 포함했다. 전력은 기록만 했고 관문에 쓰지 않았다.', '',
        '## 회차별 결과', '',
        '| 회차 | arm | P95 ms | fps | frame drop | job_drop | dec 평균/P95 ms | 전력 W | Code128 | F1 | F2 | F3 | 위치 새 책 | fb drop | fallback 지연 P95 / 출력 지연 P95 ms | 처리량 req/s | F4 | 종합 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---|---|'
    ]
    for r in rows:
        name = r['name']
        arm = 'R' if name.startswith('e15_l2_r') else ('async k=4' if '_a4_' in name else 'async k=2 ref' if name == 'e15_l2_a2_ref' else 'sync k=4 ref')
        f4 = str(r.get('F4', '-'))
        summary_pass = str(r.get('pass_', '-'))
        fb = '-' if 'fb_drop' not in r else str(r['fb_drop'])
        lat = '-' if r.get('fb_latency_p95_ms') is None else f"{r['fb_latency_p95_ms']:.1f} / {r['accepted_latency_p95_ms']:.1f}"
        rate = '-' if r.get('service_req_s') is None else f"{r['service_req_s']:.1f}"
        loc = '-' if 'location_new' not in r else str(r['location_new'])
        report.append(f"| {name} | {arm} | {r['p95']:.2f} | {r['fps']:.2f} | {r['drop']} | {r['job_drop']} | {r['dec_mean']:.2f}/{r['dec_p95']:.2f} | {r['power']:.2f} | {r['code128']} | {r['F1']} | {r['F2']} | {r['F3']} | {loc} | {fb} | {lat} | {rate} | {f4} | {summary_pass} |")
    report += ['', '## 같은 회차 쌍 차이 (async k=4 − R)', '', '| 쌍 | P95 ms | lag 평균 ms | dec 평균 ms | dec P95 ms | 전력 W |', '|---:|---:|---:|---:|---:|---:|']
    for p in pairs:
        report.append(f"| {p['pair']} | {p['p95_delta']:+.2f} | {p['lag_mean_delta']:+.2f} | {p['dec_mean_delta']:+.2f} | {p['dec_p95_delta']:+.2f} | {p['power_delta']:+.2f} |")
    all_lat = ', '.join(f"{by[f'e15_l2_a4_{i}']['fb_latency_p95_ms']:.1f}" for i in (1, 2, 3))
    accepted_lat = ', '.join(f"{by[f'e15_l2_a4_{i}']['accepted_latency_p95_ms']:.1f}" for i in (1, 2, 3))
    exact_outputs = ', '.join(f"{by[f'e15_l2_a4_{i}']['outputs']['exact_records']}/{by[f'e15_l2_a4_{i}']['outputs']['offline_records']}" for i in (1, 2, 3))
    report += ['', '## L2 관문 판정', '']
    report += [
        f"- 기본 경로 F1: R P95 {np.mean([by[f'e15_l2_r{i}']['p95'] for i in (1,2,3)]):.2f}ms, async k=4 P95 {np.mean([by[f'e15_l2_a4_{i}']['p95'] for i in (1,2,3)]):.2f}ms. async k=4 세 회차는 모두 P95 80ms 초과, job_drop 3–7로 F1 미달이다.",
        f"- F2: 세 async k=4 회차의 순서 쌍 일치율 {100*min(by[f'e15_l2_a4_{i}']['ph']['pair'] for i in (1,2,3)):.3f}% 이상, `0372674` 포함, 라벨 12/12, 타서가 0, 대응 R과 motion.csv 동일이다.",
        '- F3: async k=4 세 회차 모두 대응 R의 정답 책을 포함했고, 누락은 0이다.',
        f"- F4 안전 출력: 회차별 위치 확인 새 책 {', '.join(str(by[f'e15_l2_a4_{i}']['location_new']) for i in (1,2,3))}; 새 목록 밖·오독·보류는 모두 0이고 2층 cap을 통과했다. 같은 세션 R 대비 새 위치 확인 책 수는 4 대 0이다.",
        f"- randf 선택은 실제 처리된 공통 프레임에서 k=4 세 회차 모두 오프라인 선택과 정확히 일치했다. 비동기 k=4 요청은 각각 {', '.join(str(by[f'e15_l2_a4_{i}']['fb_requests']) for i in (1,2,3))}건 중 {', '.join(str(by[f'e15_l2_a4_{i}']['fb_drop']) for i in (1,2,3))}건이 상한 16 큐에서 drop되어 L2의 fb_drop=0 관문을 모두 실패했다.",
        f'- 처리된 fallback 요청의 P95 지연은 {all_lat}ms(기준 ≤500ms)이며, 출력이 받아들여진 요청의 별도 P95는 {accepted_lat}ms다. 요청 처리량은 모두 156 req/s보다 높았지만, burst 때문에 큐 drop을 막지 못했다.',
        f'- 오프라인 출력 대조: async k=4의 텍스트 집합은 세 회차 모두 오프라인 k=4와 같았다. fallback 레코드는 각각 {exact_outputs}개가 정확히 일치했다. drop이 0인 async k=2 참고는 212/212 fallback 레코드, 텍스트 집합, 첫 프레임이 오프라인 k=2와 일치했다.',
        '- 판정: L2는 위치 확인 새 책을 4권 추가했지만 F1과 fb_drop 관문을 통과하지 못해 실시간 채택 기준은 미달이다.',
        '', '참고 회차: async k=2는 P95 66.54ms, 30fps, frame/job drop 0, fallback drop 0, fallback 지연 P95 83.60ms였다. sync k=4는 P95 162.40ms, job_drop 4였다.',
        '', '산출물: `fbcheck_k4_t1.md`, `default_identity.md`, 각 실행 폴더의 `summary.json`, `fb_async.jsonl`, `fb_sel.jsonl`, `fb_obs.jsonl`, `motion.csv`.'
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'live_report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    serial = []
    for r in rows:
        serial.append({k: v for k, v in r.items() if k not in ('ph', 'selection', 'outputs')} | {
            'ph': r['ph'], 'selection': r.get('selection'), 'outputs': r.get('outputs')})
    (OUT / 'live_report.json').write_text(json.dumps(dict(rows=serial, pairs=pairs), ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print('\n'.join(report), flush=True)


if __name__ == '__main__':
    main()
