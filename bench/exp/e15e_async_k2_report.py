#!/usr/bin/env python3
"""Score the four paired E15e k=2 live runs against the fixed source."""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP = ROOT / 'results/exp'
OUT = ROOT / 'results/e15/async_k2'
R_NAMES = ('e15e_r1', 'e15e_r2', 'e15e_r3', 'e15e_r4')
A_NAMES = ('e15e_a1', 'e15e_a2', 'e15e_a3', 'e15e_a4')
PAIR_ORDER = (('e15e_r1', 'e15e_a1'), ('e15e_r2', 'e15e_a2'), ('e15e_r3', 'e15e_a3'), ('e15e_r4', 'e15e_a4'))
E14 = ROOT / 'results/e14/offline/Zrrandf_2.json'
OFF = ROOT / 'results/e15/check/zr2c_off.json'
B = ROOT / 'results/exp/e15_base/rep1-20261218-183612'
REF = ROOT / 'results/exp/e15_l2_r1/rep1-20261219-064322'
BASE_SPEC = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2;fb=zr;fbk=2;fbsel=randf'
ASYNC_SPEC = BASE_SPEC + ';fbasync=1;fbq=16;fbthreads=1'


def J(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def JL(p):
    return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]


def run_dir(name):
    xs = sorted(p for p in (EXP / name).glob('rep*') if p.is_dir() and (p / 'summary.json').exists())
    assert len(xs) == 1, (name, xs)
    return xs[0]


def obs_map(path):
    result, duplicates = {}, 0
    for text, rows in J(path).items():
        for k, x, y in rows:
            key = (int(k), text)
            duplicates += key in result
            result[key] = (round(float(x), 1), round(float(y), 1))
    return result, duplicates


def book_set(texts, gt):
    return {t for t in texts if t in gt}


def exact_selection(d, source):
    expected, actual = defaultdict(list), defaultdict(list)
    for k, x1, y1, x2, y2 in source['sel_log']:
        expected[int(k)].append((x1, y1, x2, y2))
    live = JL(d / 'fb_sel.jsonl')
    for r in live:
        actual[int(r['k'])].append(tuple(r['box']))
    return dict(rows=len(live), exact=all(actual.get(k, []) == expected.get(k, []) for k in range(4337)),
                missing=sum(max(0, len(expected[k]) - len(actual.get(k, []))) for k in expected),
                extra=sum(max(0, len(actual.get(k, [])) - len(expected.get(k, []))) for k in range(4337)),
                frame_mismatches=[k for k in range(4337) if actual.get(k, []) != expected.get(k, [])])


def exact_fallback(d, source):
    key = lambda r: (int(r['k']), tuple(r['roi']), r['text'], None if r['c'] is None else tuple(r['c']))
    expected = Counter((int(r['k']), tuple(r['roi']), r['text'], None if r['c'] is None else tuple(r['c'])) for r in source['fb_log'])
    actual = Counter(key(r) for r in JL(d / 'fb_obs.jsonl'))
    return dict(rows=sum(actual.values()), expected=sum(expected.values()), exact=actual == expected,
                unexpected=sum((actual - expected).values()), missing=sum((expected - actual).values()))


def offline_frame_texts(off):
    return {k: {x[0] for x in rows} for k, rows in enumerate(off['frames'])}


def main():
    sys.path.insert(0, str(HERE))
    import e13_report as E13
    import e14_live as E14L

    source, off = J(E14), J(OFF)
    base_obs, _ = obs_map(B / 'obs.json')
    ref_obs, _ = obs_map(REF / 'obs.json')
    ref_first = {}
    for k, text in ref_obs:
        ref_first[text] = min(k, ref_first.get(text, k))
    off_texts = offline_frame_texts(off)
    verdicts = J(E14L.VERD14D if E14L.VERD14D.exists() else E14L.VERD14C)
    cx = E13.Ctx()
    base_texts = {c['text'] for c in J(B / 'codes.json')}
    base_books = book_set(base_texts, E13.GT)
    base_auto_loc = 278  # checked in E16 plan against E13 LocIndex.place
    run_records = JL(ROOT / 'results/e15/runs.jsonl') if (ROOT / 'results/e15/runs.jsonl').exists() else []
    run_status = {(r['cfg'], r['dir']): r['status'] for r in run_records if 'dir' in r and 'status' in r}
    all_names = R_NAMES + A_NAMES
    records = {}
    for name in all_names:
        d = run_dir(name)
        e15_status = run_status.get((name, d.name))
        s, cfg = J(d / 'summary.json'), J(d / 'config.json')
        spec = ASYNC_SPEC if name in A_NAMES else BASE_SPEC
        assert cfg['nd'] == spec and cfg['workers'] == 3 and cfg['queue'] == 4 and cfg['qpolicy'] == 'drop_oldest'
        assert cfg['fps'] == 30 and cfg['motion'] == 'post' and cfg['dump_obs'] and cfg['e15']
        live_obs, obs_dups = obs_map(d / 'obs.json')
        selection = exact_selection(d, source)
        fallback = exact_fallback(d, source)
        text_rows = defaultdict(set)
        for k, text in live_obs:
            text_rows[k].add(text)
        frame_text_equal = all(text_rows.get(k, set()) == off_texts[k] for k in range(4337))
        center_equal = live_obs == ref_obs
        actual_first = {}
        for k, text in live_obs:
            actual_first[text] = min(k, actual_first.get(text, k))
        computed_first_equal = actual_first == ref_first
        codes = J(d / 'codes.json')
        first_frame_mismatches = [(c['text'], c['first_frame'], actual_first.get(c['text'])) for c in codes
                                  if c['text'] not in actual_first or c['first_frame'] != actual_first[c['text']]]
        source_key_counts = Counter(ref_obs)
        current_key_counts = Counter(live_obs)
        occurrence_equal = source_key_counts == current_key_counts
        motion_equal = (d / 'motion.csv').read_bytes() == (B / 'motion.csv').read_bytes()
        ph = E14L.posthoc(d, f'e15e_{name}')
        res, _ = E14L.fb_res(d, E14L.ZR2)
        ev = E13.evaluate_arm('Zrrandf_2', res, dict(texts=sorted(base_texts)), cx,
                               {'Zrrandf_2': verdicts.get('Zrrandf_2', {})})
        tr = ev['tr']
        auto_books = base_auto_loc + ev['n_loc']
        async_summary = s.get('fb_async')
        fb_stats = J(d / 'fb_stats.json')
        if name in A_NAMES:
            fb_rows = JL(d / 'fb_async.jsonl')
            merge_rows = JL(d / 'fb_merge.jsonl')
            async_ok = (async_summary is not None and len(fb_rows) == 8608 and len(merge_rows) == 4337
                        and async_summary['requests'] == async_summary['merged'] == 8608
                        and async_summary['completed'] == 8608 and async_summary['dropped'] == 0 and async_summary['errors'] == 0
                        and async_summary['latency_p95_ms'] <= 500 and s['fb_merge']['unresolved_frames'] == 0
                        and all(r['merged'] is not None and r['seq'] is not None for r in fb_rows)
                        and all(r['final'] is not None and r['base_record'] is not None for r in merge_rows))
        else:
            async_ok = fb_stats['tries'] == 8608 and fb_stats['fb_drop'] == 0 and fb_stats['fb_async_errors'] == 0
        basic_ok = (s['processed'] == 4337 and s['dropped'] == 0 and s['job_drop'] == 0
                    and s['lag_p95_ms'] <= 80 and round(s['proc_fps']) == 30)
        position_ok = (ph['pair'] >= .995 and ph['known'] and ph['labels'] == 12 and not ph['cross'])
        safety_ok = (not ev['lost'] and len(ev['new_unl']) == 0 and len(tr['wrong']) == 0
                     and len(tr['pend']) == len(tr['unk']) == len(tr['lab_err']) == 0 and tr['cap_ok'])
        output_ok = (selection['rows'] == 8608 and selection['exact'] and fallback['rows'] == fallback['expected'] == 212
                     and fallback['exact'] and len(live_obs) == 8171 and not obs_dups and center_equal
                     and frame_text_equal and occurrence_equal and computed_first_equal
                     and len(ev['new_books']) + len(base_books) == 289 and auto_books == 283)
        checks = dict(basic=basic_ok, async_or_sync_requests=async_ok, selection=selection['exact'], fallback_output=fallback['exact'],
                      frame_texts=frame_text_equal, observation_centers=center_equal, occurrences=occurrence_equal,
                      first_frames=computed_first_equal, books=output_ok, position_order=position_ok, safety=safety_ok, motion=motion_equal)
        instrumentation_ok = (e15_status == 'ok' and all((d / f).exists() for f in ('summary.json', 'config.json', 'frames.csv', 'codes.json',
                                                                                'obs.json', 'motion.csv', 'fb_stats.json', 'fb_sel.jsonl',
                                                                                'fb_obs.jsonl', 'fb_merge.jsonl', 'e15_proc.json'))
                              and (name not in A_NAMES or (d / 'fb_async.jsonl').exists()))
        valid_measurement = bool(instrumentation_ok)
        records[name] = dict(d=str(d), cfg=name, p95=s['lag_p95_ms'], fps=s['proc_fps'], processed=s['processed'], job_drop=s['job_drop'],
                             request_p95=None if async_summary is None else async_summary['latency_p95_ms'],
                             request_decode_p95=None if async_summary is None else async_summary['decode_latency_p95_ms'],
                             frame_final_p95=s['fb_merge']['frame_final_latency_p95_ms'],
                             cpu_s=J(d / 'e15_proc.json')['process_cpu_s'], cpu_s_per_video_s=J(d / 'e15_proc.json')['process_cpu_s_per_video_s'],
                             books=289, location_books=auto_books, new_location_books=ev['n_loc'], order=ph, safety=dict(lost=ev['lost'], new_unlisted=ev['new_unl'], wrong=tr['wrong'], pending=len(tr['pend']) + len(tr['unk']), label_errors=tr['lab_err'], cap_ok=tr['cap_ok']),
                             selection=selection, fallback=fallback, first_frame_mismatches=first_frame_mismatches, motion_equal=motion_equal,
                             checks=checks, qualifies=all(checks.values()), valid_measurement=valid_measurement, e15_instrumentation_ok=instrumentation_ok,
                             e15_contamination_status=e15_status)

    for name in R_NAMES + A_NAMES:
        rows = [records[name] for name in (R_NAMES if name in R_NAMES else A_NAMES)]
        records[name]['config_qualifies'] = all(r['qualifies'] for r in rows)
        records[name]['config_valid_measurement'] = all(r['valid_measurement'] for r in rows)
    r_qual, a_qual = records[R_NAMES[0]]['config_qualifies'], records[A_NAMES[0]]['config_qualifies']
    if r_qual or a_qual:
        eligible = [n for n, q in (('R', r_qual), ('A', a_qual)) if q]
        means = {'R': float(np.mean([records[n]['p95'] for n in R_NAMES])), 'A': float(np.mean([records[n]['p95'] for n in A_NAMES]))}
        loc = {'R': min(records[n]['location_books'] for n in R_NAMES), 'A': min(records[n]['location_books'] for n in A_NAMES)}
        C = min(eligible, key=lambda n: (loc[n], means[n], n != 'R'))
        decision = dict(status='fixed', C=C, location_books=loc[C], mean_p95=means[C], reason='qualified configuration; minimum location books, then mean base P95, then R')
    elif records[R_NAMES[0]]['config_valid_measurement'] and records[A_NAMES[0]]['config_valid_measurement']:
        C, decision = 'B', dict(status='fixed', C='B', reason='both R and A validly failed')
    else:
        C, decision = None, dict(status='hold', C=None, reason='at least one configuration remains undecided')
    pairs = []
    for r_name, a_name in PAIR_ORDER:
        r, a = records[r_name], records[a_name]
        paired_complete = (r['valid_measurement'] and a['valid_measurement'] and r['checks']['selection'] and a['checks']['selection']
                           and r['checks']['fallback_output'] and a['checks']['fallback_output']
                           and r['checks']['frame_texts'] and a['checks']['frame_texts']
                           and r['checks']['observation_centers'] and a['checks']['observation_centers']
                           and r['checks']['first_frames'] and a['checks']['first_frames'])
        pairs.append(dict(R=r_name, A=a_name, p95_delta=a['p95'] - r['p95'], paired_complete=paired_complete,
                          same_observations=r['checks']['observation_centers'] and a['checks']['observation_centers']))
    speed_claim = (all(p['paired_complete'] for p in pairs) and all(p['p95_delta'] < 0 for p in pairs)
                   and float(np.mean([p['p95_delta'] for p in pairs])) <= -2.0)
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (HERE / 'nd.py', HERE / 'expbench.py', HERE / 'e15e_async_k2.py', HERE / 'e15e_async_k2_report.py')}
    report = dict(status='complete', C=decision, R_qualifies=r_qual, A_qualifies=a_qual, speed_improvement=speed_claim,
                  speed_mean_delta_ms=float(np.mean([p['p95_delta'] for p in pairs])), pairs=pairs, runs=records, current_hashes=hashes)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    lines = ['# E15e 비동기 k=2 실시간 판정', '',
             f"- C: **{C or '보류'}** ({decision['reason']}). R 적합={r_qual}, A 적합={a_qual}.",
             f"- 기본 P95 개선: **{'관측' if speed_claim else '미입증'}**, 네 쌍 평균 A−R {report['speed_mean_delta_ms']:+.2f} ms.",
             '- 15d 참고 회차는 비교에서 제외했다. P95/FPS는 기존 `job_done`/`t_end` 기준이고, fallback 지연은 실제 병합 시각 기준이다.', '',
             '| 회차 | P95 ms | FPS | 위치/목록 책 | 요청 P95 ms | 최종 프레임 P95 ms | CPU s/영상 s | 기본 | 요청 | 출력·위치·안전 | motion | 적합 |',
             '|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|']
    for name in all_names:
        r = records[name]
        ck = r['checks']
        lines.append(f"| {name} | {r['p95']:.2f} | {r['fps']:.2f} | {r['location_books']}/289 | {r['request_p95'] if r['request_p95'] is not None else '—'} | {r['frame_final_p95']:.2f} | {r['cpu_s_per_video_s']:.3f} | {ck['basic']} | {ck['async_or_sync_requests']} | {ck['books'] and ck['position_order'] and ck['safety']} | {ck['motion']} | {r['qualifies']} |")
    lines += ['', '## 쌍별 P95 차이', '', '| 쌍 | A−R ms | 완전 비교 |', '|---|---:|---|']
    lines += [f"| {i+1} | {p['p95_delta']:+.2f} | {p['paired_complete']} |" for i, p in enumerate(pairs)]
    lines += ['', '## 검토 파일', '', '- `precheck.json`: direct k=2와 기존 저장 결과의 결정적 병합 확인.', '- 각 실행의 `fb_async.jsonl`/`fb_merge.jsonl`: worker 완료·실제 병합·기본 기록·최종 완료 단조 시각.', '', '## 실행부 SHA-256', '']
    lines += [f'- `{p}`: `{sha}`' for p, sha in hashes.items()]
    (OUT / 'live_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(dict(C=decision, R_qualifies=r_qual, A_qualifies=a_qual, speed_improvement=speed_claim,
                          mean_p95_delta_ms=report['speed_mean_delta_ms'], pairs=pairs), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
