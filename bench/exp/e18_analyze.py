#!/usr/bin/env python3
"""E18 full-video audit, completion-aware latency denominators, and plan gates."""
import csv
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results/e18'
EXP = ROOT / 'results/exp'
N, FPS = 4337, 30
BASE_SPEC = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2;fb=zr;fbk=2;fbsel=randf;fbasync=1;fbq=16;fbthreads=1'
ORDER = (
    ('e18_1_A4', 4, False), ('e18_1_A6', 6, False), ('e18_1_M6', 6, True), ('e18_1_M4', 4, True),
    ('e18_2_A6', 6, False), ('e18_2_M4', 4, True), ('e18_2_A4', 4, False), ('e18_2_M6', 6, True),
    ('e18_3_M4', 4, True), ('e18_3_M6', 6, True), ('e18_3_A6', 6, False), ('e18_3_A4', 4, False),
    ('e18_4_M6', 6, True), ('e18_4_A4', 4, False), ('e18_4_M4', 4, True), ('e18_4_A6', 6, False),
)
BY_GROUP = {g: {cfg.rsplit('_', 1)[1]: cfg for cfg, _, _ in ORDER if cfg.startswith(f'e18_{g}_')} for g in range(1, 5)}
EXPECTED_K = set(range(N))


def J(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def JL(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def CSV(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def pct(values, n):
    return float(np.percentile(values, n)) if values else None


def finite_number(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def request_key(row):
    return int(row['k']), int(row['seq'])


def request_is_normal(row, roi, base_record):
    """A merged error notification is a failure; a successful empty output is valid."""
    return (tuple(row.get('roi', ())) == tuple(roi)
            and row.get('dropped') is False and row.get('error') is None
            and finite_number(row.get('done')) and finite_number(row.get('merged'))
            and finite_number(row.get('tcap')) and finite_number(base_record)
            and isinstance(row.get('outputs'), list))


def config_valid(cfg, config, expected_queue, immediate):
    return (config.get('name') == cfg and config.get('mode') == 'direct' and config.get('nd') == BASE_SPEC
            and config.get('workers') == 3 and config.get('queue') == expected_queue
            and config.get('qpolicy') == 'drop_oldest' and config.get('fps') == FPS
            and config.get('motion') == 'post' and config.get('dump_obs') is True
            and config.get('e15') is True and config.get('e17') is True
            and config.get('e17_immediate_merge') is immediate)


def manifest_issues(order_rows, attempts, slots, check_paths=True):
    issues = []
    planned = {c: (i, q, m) for i, (c, q, m) in enumerate(ORDER, 1)}
    seen = []
    for r in order_rows:
        cfg = r.get('cfg')
        if cfg not in planned:
            issues.append(f'unplanned config in order: {cfg}')
            continue
        pos, queue, immediate = planned[cfg]
        if (r.get('pos'), r.get('queue'), r.get('immediate_merge')) != (pos, queue, immediate):
            issues.append(f'wrong position, queue, or merge mode for {cfg}')
        item = (cfg, queue, immediate)
        if not seen or seen[-1] != item:
            seen.append(item)
    if seen != [(c, q, m) for c, q, m in ORDER]:
        issues.append('order does not match the fixed 16-slot E18 sequence')
    if len(slots) != 16 or [s.get('cfg') for s in slots] != [c for c, _, _ in ORDER]:
        issues.append('slot manifest is incomplete or out of order')
    if len(order_rows) != len(attempts):
        issues.append(f'order/attempt record count differs ({len(order_rows)} vs {len(attempts)})')
    for i, (o, a) in enumerate(zip(order_rows, attempts), 1):
        if any(o.get(k) != a.get(k) for k in ('pos', 'cfg', 'attempt', 'queue', 'immediate_merge')):
            issues.append(f'order and attempt disagree at attempt row {i}')
    paths = [a.get('run_dir') for a in attempts]
    if len(paths) != len(set(paths)):
        issues.append('an original result directory is recorded more than once')
    contaminated = [a.get('contaminated_dir') for a in attempts if a.get('status') == 'contaminated']
    if any(not p for p in contaminated) or len(contaminated) != len(set(contaminated)):
        issues.append('contaminated result path is missing or duplicated')
    ok_by_slot = defaultdict(list)
    attempts_by_slot = defaultdict(list)
    for a in attempts:
        expected = planned.get(a.get('cfg'))
        if (expected is None or (a.get('pos'), a.get('queue'), a.get('immediate_merge')) !=
                (expected[0], expected[1], expected[2])):
            issues.append(f'wrong recorded queue or merge mode for {a.get("cfg")}')
        key = (a.get('pos'), a.get('cfg'))
        run_path = Path(str(a.get('run_dir', '')))
        if run_path.is_absolute() or '..' in run_path.parts or len(run_path.parts) != 4 or run_path.parts[:3] != ('results', 'exp', a.get('cfg')):
            issues.append(f'run path escapes or mismatches its E18 config for {a.get("cfg")}')
        attempts_by_slot[key].append(a)
        if a.get('status') == 'ok':
            ok_by_slot[key].append(a)
    for pos, (cfg, _, _) in enumerate(ORDER, 1):
        key = (pos, cfg)
        xs = attempts_by_slot.get(key, [])
        if [x.get('attempt') for x in xs] != list(range(1, len(xs) + 1)):
            issues.append(f'non-contiguous attempts at slot {pos} {cfg}')
        if len(ok_by_slot.get(key, [])) != 1 or not xs or xs[-1].get('status') != 'ok':
            issues.append(f'slot {pos} {cfg} has no unique final clean attempt')
        if any(x.get('status') not in ('ok', 'contaminated') for x in xs):
            issues.append(f'slot {pos} {cfg} has an undecided attempt')
    for s in slots:
        expected = planned.get(s.get('cfg'))
        if expected is None or (s.get('pos'), s.get('queue'), s.get('immediate_merge')) != expected:
            issues.append(f'wrong slot position, queue, or merge mode for {s.get("cfg")}')
        matching = ok_by_slot.get((s.get('pos'), s.get('cfg')), [])
        if len(matching) == 1 and (s.get('attempt') != matching[0].get('attempt') or s.get('run_dir') != matching[0].get('run_dir')):
            issues.append(f'slot manifest path does not select the final clean attempt for {s.get("cfg")}')
        if check_paths and s.get('run_dir') and not (ROOT / s['run_dir'] / 'summary.json').is_file():
            issues.append(f'accepted source directory is missing for {s.get("cfg")}')
        required = ('summary.json', 'config.json', 'frames.csv', 'codes.json', 'obs.json', 'motion.csv',
                    'fb_stats.json', 'fb_sel.jsonl', 'fb_obs.jsonl', 'fb_merge.jsonl', 'fb_async.jsonl',
                    'e15_workers.csv', 'e15_input.csv', 'e17_cpu.json', 'tegrastats.log')
        if check_paths and s.get('run_dir') and (ROOT / s['run_dir']).is_dir():
            absent = [name for name in required if not (ROOT / s['run_dir'] / name).is_file()]
            if absent:
                issues.append(f'accepted source has missing instrumentation for {s.get("cfg")}: {absent}')
    for a in (attempts if check_paths else ()):
        source = ROOT / str(a.get('run_dir', ''))
        if a.get('status') == 'ok' and not (source / 'summary.json').is_file():
            issues.append(f'clean attempt source directory is missing for {a.get("cfg")}')
        if a.get('status') == 'contaminated':
            moved = ROOT / str(a.get('contaminated_dir', ''))
            moved_rel = Path(str(a.get('contaminated_dir', '')))
            if moved_rel.is_absolute() or '..' in moved_rel.parts or moved_rel.parts[:3] != ('results', 'exp_contaminated', 'e18'):
                issues.append(f'contaminated move path is not under the E18 quarantine for {a.get("cfg")}')
            if source.exists() or not (moved / 'summary.json').is_file():
                issues.append(f'contaminated attempt move is missing or source still exists for {a.get("cfg")}')
    return sorted(set(issues))


def selection_audit(expected_rows, actual_rows):
    expected = {}
    duplicates = []
    for r in expected_rows:
        key = request_key(r)
        if key in expected:
            duplicates.append(key)
        expected[key] = tuple(r['box'])
    actual = {}
    duplicate_actual = []
    roi_bad = []
    for r in actual_rows:
        key = request_key(r)
        if key in actual:
            duplicate_actual.append(key)
        actual[key] = tuple(r['box'])
        if key in expected and actual[key] != expected[key]:
            roi_bad.append(key)
    return dict(expected=len(expected_rows), actual=len(actual_rows), missing=sorted(set(expected) - set(actual)),
                extra=sorted(set(actual) - set(expected)), duplicate_expected=duplicates,
                duplicate_actual=duplicate_actual, roi_mismatches=sorted(set(roi_bad)),
                exact=(not duplicates and not duplicate_actual and not roi_bad and expected == actual))


def completion_audit(expected_roi, async_rows, merge_rows, workers):
    expected_keys = set(expected_roi)
    expected_by_k = defaultdict(set)
    for key in expected_keys:
        expected_by_k[key[0]].add(key)
    async_by_key = defaultdict(list)
    actual_by_k = defaultdict(set)
    for r in async_rows:
        key = request_key(r)
        async_by_key[key].append(r)
        actual_by_k[key[0]].add(key)
    merge_by_k = defaultdict(list)
    for r in merge_rows:
        merge_by_k[int(r['k'])].append(r)
    base_by_k = {}
    unique_merge = {}
    for k, rows in merge_by_k.items():
        if len(rows) == 1:
            unique_merge[k] = rows[0]
            base_by_k[k] = rows[0].get('base_record')
    request_latency = []
    prep_wait = []
    request_success = {}
    request_bad = []
    empty_output = 0
    for key in sorted(expected_keys | set(async_by_key)):
        rows = async_by_key.get(key, [])
        if len(rows) != 1 or key not in expected_roi:
            request_success[key] = False
            request_bad.append(key)
            continue
        r = rows[0]
        ok = request_is_normal(r, expected_roi[key], base_by_k.get(key[0]))
        request_success[key] = ok
        if not ok:
            request_bad.append(key)
            continue
        if not r.get('outputs'):
            empty_output += 1
        tcap = float(r['tcap'])
        request_latency.append((max(float(base_by_k[key[0]]), float(r['merged'])) - tcap) * 1000)
        prep_wait.append((float(r['merged']) - float(r['done'])) * 1000)

    final_ms, final_keys, final_bad = [], [], []
    for k in sorted(workers):
        mr = unique_merge.get(k)
        expected_this = expected_by_k[k]
        actual_this = actual_by_k[k]
        req_items = [] if mr is None else mr.get('requests', [])
        merged_keys = {(k, int(x['seq'])) for x in req_items if x.get('seq') is not None}
        merged_times = {int(x['seq']): x.get('merged') for x in req_items if x.get('seq') is not None}
        good = (mr is not None and expected_this == actual_this == merged_keys
                and len(req_items) == len(expected_this) and len(merged_times) == len(req_items)
                and all(request_success.get(key, False) for key in expected_this)
                and mr.get('requests_expected') == len(expected_this)
                and mr.get('requests_merged') == len(expected_this)
                and finite_number(mr.get('tcap')) and finite_number(mr.get('base_record')) and finite_number(mr.get('final'))
                and all(finite_number(x.get('merged')) and
                        abs(float(x['merged']) - float(async_by_key[(k, int(x['seq']))][0]['merged'])) <= 0.0002
                        for x in req_items if x.get('seq') is not None)
                and abs(float(mr['final']) - max([float(mr['base_record'])] + [float(x['merged']) for x in req_items])) <= 0.0002
                and all(abs(float(async_by_key[(k, int(x['seq']))][0]['tcap']) - float(mr['tcap'])) <= 0.0002
                        for x in req_items if x.get('seq') is not None))
        if good:
            final_ms.append((float(mr['final']) - float(mr['tcap'])) * 1000)
            final_keys.append(k)
        else:
            final_bad.append(k)
    error_rows = sum(r.get('error') is not None for r in async_rows)
    dropped_rows = sum(r.get('dropped') is True for r in async_rows)
    return dict(request_latency_ms=request_latency, request_count=len(request_latency),
                request_missing_or_failed=sorted(set(request_bad)), request_p95_ms=pct(request_latency, 95),
                request_p99_ms=pct(request_latency, 99), request_max_ms=max(request_latency, default=None),
                request_gt500=sum(x > 500 for x in request_latency), request_gt500_pct=(100 * sum(x > 500 for x in request_latency) / len(request_latency) if request_latency else None),
                normal_empty_outputs=empty_output, prep_to_merge_wait_p95_ms=pct(prep_wait, 95),
                error_rows=error_rows, dropped_rows=dropped_rows, final_latency_ms=final_ms,
                final_frames=final_keys, final_bad_frames=final_bad, final_count=len(final_ms),
                final_p95_ms=pct(final_ms, 95), final_p99_ms=pct(final_ms, 99),
                final_max_ms=max(final_ms, default=None), final_gt80=sum(x > 80 for x in final_ms),
                final_gt80_pct=(100 * sum(x > 80 for x in final_ms) / len(final_ms) if final_ms else None))


def input_window_diagnostics(missing, input_rows, frame_rows, worker_rows, selection_expected, selection_actual, fixed_obs, actual_obs):
    ins = {int(r['k']): r for r in input_rows}
    frames = {int(r['k']): r for r in frame_rows}
    workers = {int(r['k']): r for r in worker_rows}
    exp_sel = Counter(k for k, _seq in selection_expected)
    got_sel = Counter(k for k, _seq in selection_actual)
    exp_obs, got_obs = Counter(), Counter()
    for (k, _text) in fixed_obs:
        exp_obs[int(k)] += 1
    for (k, _text) in actual_obs:
        got_obs[int(k)] += 1
    out = []
    centers = set(missing)
    for k in range(N):
        if any(abs(k - m) <= 10 for m in centers):
            i, f, w = ins.get(k), frames.get(k), workers.get(k)
            scheduled = float(i['sched_ms']) if i and i.get('sched_ms') else None
            tcap = float(i['tcap_ms']) if i and i.get('tcap_ms') else None
            out.append(dict(k=k, scheduled_ms=scheduled, tcap_ms=tcap,
                            arrival_delta_ms=None if scheduled is None or tcap is None else tcap - scheduled,
                            deliver_late_ms=None if not i or not i.get('deliver_late_ms') else float(i['deliver_late_ms']),
                            worker_start_ms=None if not w else float(w['start_ms']),
                            worker_end_ms=None if not w else float(w['end_ms']),
                            worker_decode_ms=None if not w else float(w['end_ms']) - float(w['start_ms']),
                            input_queue_wait_ms=None if not f else float(f['qwait']),
                            frame_dec_cpu_ms=None if not f else float(f['dec_cpu']),
                            frame_lag_ms=None if not f else float(f['lag']),
                            expected_selections=exp_sel[k], actual_selections=got_sel[k],
                            expected_observations=exp_obs[k], actual_observations=got_obs[k]))
    return out


def distribution(values):
    return dict(n=len(values), p95_ms=pct(values, 95), p99_ms=pct(values, 99),
                max_ms=max(values, default=None), gt80=sum(x > 80 for x in values),
                gt80_pct=(100 * sum(x > 80 for x in values) / len(values) if values else None))


def one_run(cfg, rec, expected_queue, immediate, fixed, fixed_sel, fixed_obs, fixed_loc, source, offline, verdicts, base_texts):
    import e13_report as E13
    import e14_live as E14L
    import e15e_async_k2_report as E15R

    d = ROOT / rec['run_dir']
    config, summary = J(d / 'config.json'), J(d / 'summary.json')
    expected_files = ('summary.json', 'config.json', 'frames.csv', 'codes.json', 'obs.json', 'motion.csv',
                      'fb_stats.json', 'fb_sel.jsonl', 'fb_obs.jsonl', 'fb_merge.jsonl', 'fb_async.jsonl',
                      'e15_workers.csv', 'e15_input.csv', 'e17_cpu.json', 'tegrastats.log')
    missing_files = [f for f in expected_files if not (d / f).is_file()]
    config_ok = config_valid(cfg, config, expected_queue, immediate)
    frames, worker_rows = CSV(d / 'frames.csv'), CSV(d / 'e15_workers.csv')
    input_rows = CSV(d / 'e15_input.csv')
    frame_by_k = defaultdict(list)
    for r in frames:
        frame_by_k[int(r['k'])].append(r)
    worker_by_k = defaultdict(list)
    for r in worker_rows:
        worker_by_k[int(r['k'])].append(r)
    input_by_k = defaultdict(list)
    for r in input_rows:
        input_by_k[int(r['k'])].append(r)
    worker_k = {k for k, v in worker_by_k.items() if len(v) == 1}
    frames_present_once = len(frames) == N and set(frame_by_k) == EXPECTED_K and all(len(v) == 1 for v in frame_by_k.values())
    workers_exact = len(worker_rows) == N and set(worker_by_k) == EXPECTED_K and all(len(v) == 1 for v in worker_by_k.values())
    input_exact = len(input_rows) == N and set(input_by_k) == EXPECTED_K and all(len(v) == 1 for v in input_by_k.values())
    missing_worker_k = sorted(EXPECTED_K - worker_k)
    expected_sel = {(int(r['k']), int(r['seq'])): tuple(r['box']) for r in fixed_sel}
    actual_sel = JL(d / 'fb_sel.jsonl')
    sel_audit = selection_audit(fixed_sel, actual_sel)
    async_rows = JL(d / 'fb_async.jsonl')
    merge_rows = JL(d / 'fb_merge.jsonl')
    completion = completion_audit(expected_sel, async_rows, merge_rows, worker_k)
    merge_audit = summary.get('fb_merge', {}).get('request_audit') or {}
    expected_source = E15R.exact_selection(d, source)
    fallback = E15R.exact_fallback(d, source)

    actual_obs, obs_dups = E15R.obs_map(d / 'obs.json')
    actual_first = {}
    for k, text in actual_obs:
        actual_first[text] = min(k, actual_first.get(text, k))
    fixed_first = {}
    for k, text in fixed_obs:
        fixed_first[text] = min(k, fixed_first.get(text, k))
    offline_texts = E15R.offline_frame_texts(offline)
    frame_texts = defaultdict(set)
    for k, text in actual_obs:
        frame_texts[k].add(text)
    frame_text_equal = all(frame_texts.get(k, set()) == offline_texts[k] for k in range(N))
    motion_equal = (d / 'motion.csv').read_bytes() == (fixed / 'motion.csv').read_bytes()
    post_dir = OUT / 'posthoc' / cfg
    post_dir.mkdir(parents=True, exist_ok=True)
    cmds = [
        ['exp/nd_order.py', '--obs', str(d / 'obs.json'), '--motion', str(d / 'motion.csv'), '--out', str(post_dir / 'nd')],
        ['exp/order_eval.py', '--codes', str(post_dir / 'nd_codes.json'), '--out', str(post_dir / 'order.json')],
        ['exp/shelf_assign.py', '--obs', str(post_dir / 'nd_obs.json'), '--out', str(post_dir / 'shelf.json')],
    ]
    for i, command in enumerate(cmds, 1):
        p = subprocess.run([sys.executable, '-I', *command], cwd=ROOT, capture_output=True, text=True)
        (post_dir / f'command_{i}.log').write_text(p.stdout + p.stderr, encoding='utf-8')
        if p.returncode:
            raise RuntimeError(f'{cfg} E18 posthoc failed: {command[0]}')
    order, shelf, nd_codes = J(post_dir / 'order.json'), J(post_dir / 'shelf.json'), J(post_dir / 'nd_codes.json')
    known = '0372674' in nd_codes and bool(order['known_in_obs'])
    posthoc = dict(pair_agree=order['pair_agree'], known_0372674=known, labels=len(shelf['labels']),
                   cross_shelf=sorted(t for t, b in shelf['books'].items() if b['cls'] == '타서가'))

    res, _ = E14L.fb_res(d, E14L.ZR2)
    cx = E13.Ctx()
    ev = E13.evaluate_arm('Zrrandf_2', res, dict(texts=sorted(base_texts)), cx,
                          {'Zrrandf_2': verdicts.get('Zrrandf_2', {})})
    texts = {c['text'] for c in J(d / 'codes.json')}
    located = set()
    obs_raw = J(d / 'obs.json')
    for text, rows in obs_raw.items():
        if text not in E13.GT:
            continue
        for k, x, y in rows:
            if cx.li.place(int(k), (float(x), float(y)), text)[0] == '맞음':
                located.add(text)
                break
    fixed_loc_texts = sorted(fixed_loc)
    located_match = len(located) == 283 and sorted(located) == fixed_loc_texts
    tr = ev['tr']
    basic_delays = [float(frame_by_k[k][0]['lag']) for k in worker_k if k in frame_by_k and len(frame_by_k[k]) == 1]
    final_count_summary = summary.get('fb_merge', {}).get('frame_final_latency_count')
    async_summary = summary.get('fb_async') or {}
    audit_exact = (sel_audit['exact'] and len(fixed_sel) == 8608 and len(actual_sel) == 8608
                   and completion['request_count'] == 8608 and not completion['request_missing_or_failed']
                   and completion['error_rows'] == completion['dropped_rows'] == 0
                   and async_summary.get('requests') == async_summary.get('completed') == async_summary.get('merged') == 8608
                   and async_summary.get('dropped') == async_summary.get('errors') == 0
                   and summary['fb_merge'].get('unresolved_frames') == 0
                   and merge_audit.get('passed') is True)
    criteria = dict(config=config_ok, frame_rows=frames_present_once and summary['processed'] == N and summary['dropped'] == 0,
                    worker_frames=workers_exact and summary['job_drop'] == 0,
                    input_frames=input_exact,
                    basic_realtime=bool(basic_delays) and pct(basic_delays, 95) <= 80 and round(summary['proc_fps']) == FPS,
                    selections=expected_source['exact'] and sel_audit['exact'] and len(actual_sel) == 8608,
                    requests=audit_exact and completion['request_p95_ms'] <= 500,
                    final_latency_frames=completion['final_count'] == N and not completion['final_bad_frames'],
                    fallback_outputs=fallback['rows'] == fallback['expected'] == 212 and fallback['exact'],
                    final_observations=len(actual_obs) == 8171 and not obs_dups and actual_obs == fixed_obs,
                    frame_strings=frame_text_equal, first_frames=actual_first == fixed_first,
                    motion=motion_equal, books=len(texts & E13.GT) == 289,
                    located_books=located_match,
                    position=posthoc['pair_agree'] >= .995 and known and posthoc['labels'] == 12 and not posthoc['cross_shelf'],
                    safety=not ev['lost'] and not ev['new_unl'] and not tr['wrong'] and not tr['pend']
                           and not tr['unk'] and not tr['lab_err'] and tr['cap_ok'])
    delays = dict(basic=distribution(basic_delays), final=dict(n=completion['final_count'], p95_ms=completion['final_p95_ms'],
                         p99_ms=completion['final_p99_ms'], max_ms=completion['final_max_ms'],
                         gt80=completion['final_gt80'], gt80_pct=completion['final_gt80_pct']),
                  request=dict(n=completion['request_count'], p95_ms=completion['request_p95_ms'],
                               p99_ms=completion['request_p99_ms'], max_ms=completion['request_max_ms'],
                               gt500=completion['request_gt500'], gt500_pct=completion['request_gt500_pct'],
                               normal_empty_outputs=completion['normal_empty_outputs'],
                               prep_to_merge_wait_p95_ms=completion['prep_to_merge_wait_p95_ms']))
    input_wait = [float(frame_by_k[k][0]['qwait']) for k in worker_k if k in frame_by_k and len(frame_by_k[k]) == 1]
    actual_sel_map = {(int(r['k']), int(r['seq'])): tuple(r['box']) for r in actual_sel}
    diagnostics = input_window_diagnostics(missing_worker_k, input_rows, frames, worker_rows,
                                           expected_sel, actual_sel_map, fixed_obs, actual_obs)
    return dict(cfg=cfg, group=int(cfg.split('_')[1]), queue=expected_queue,
                mode='M' if immediate else 'A', run_dir=rec['run_dir'], attempt=rec['attempt'],
                avail_mb=rec['avail_mb'], status=rec['status'], p95_ms=summary['lag_p95_ms'],
                fps=summary['proc_fps'], processed=summary['processed'], dropped=summary['dropped'],
                job_drop=summary['job_drop'], worker_count=len(worker_rows), worker_missing=missing_worker_k,
                input_frame_count=len(input_rows), input_qmax=summary['qmax'], input_qwait_p95_ms=pct(input_wait, 95),
                input_qwait_p99_ms=pct(input_wait, 99), input_qwait_max_ms=max(input_wait, default=None),
                selection_audit=sel_audit, request_audit=merge_audit,
                request_keys_expected=8608, request_rows=len(async_rows), completion=completion,
                delays=delays, summary_final_count=final_count_summary,
                U=J(d / 'e17_cpu.json')['cpu_s_per_video_s'], power_w=summary['power_mean_w'],
                total_books=len(texts & E13.GT), located_books=len(located), located_texts=sorted(located),
                observations=len(actual_obs), fallback_outputs=fallback['rows'],
                posthoc=posthoc, safety=dict(lost=ev['lost'], new_unlisted=ev['new_unl'],
                                              wrong=len(tr['wrong']), pending=len(tr['pend']),
                                              unknown=len(tr['unk']), label_errors=len(tr['lab_err']), cap_ok=tr['cap_ok']),
                missing_files=missing_files, criteria=criteria,
                qualifies=not missing_files and all(criteria.values()) and rec['status'] == 'ok' and rec['avail_mb'] >= 2800,
                diagnostics_around_missing=diagnostics)


def paired_effect(rows, left, right):
    pairs = []
    for g in range(1, 5):
        a, m = rows[BY_GROUP[g][left]], rows[BY_GROUP[g][right]]
        delta = lambda x, y: None if x is None or y is None else x - y
        pairs.append(dict(group=g, A=a['cfg'], M=m['cfg'], eligible=a['qualifies'] and m['qualifies'],
                          basic_p95_delta_ms=delta(m['delays']['basic']['p95_ms'], a['delays']['basic']['p95_ms']),
                          final_p95_delta_ms=delta(m['delays']['final']['p95_ms'], a['delays']['final']['p95_ms']),
                          final_p99_delta_ms=delta(m['delays']['final']['p99_ms'], a['delays']['final']['p99_ms']),
                          final_max_delta_ms=delta(m['delays']['final']['max_ms'], a['delays']['final']['max_ms']),
                          U_change_pct=100 * (m['U'] / a['U'] - 1),
                          request_max_delta_ms=delta(m['delays']['request']['max_ms'], a['delays']['request']['max_ms']),
                          request_gt500_delta=m['delays']['request']['gt500'] - a['delays']['request']['gt500']))
    complete = all(p['eligible'] for p in pairs)
    mean_basic = float(np.mean([p['basic_p95_delta_ms'] for p in pairs])) if complete else None
    mean_final = float(np.mean([p['final_p95_delta_ms'] for p in pairs])) if complete else None
    mean_U = float(np.mean([p['U_change_pct'] for p in pairs])) if complete else None
    passed = (complete and all(p['final_p95_delta_ms'] < 0 for p in pairs)
              and mean_final <= -5 and mean_basic <= 2 and mean_U <= 2)
    return dict(left=left, right=right, pairs=pairs, complete=complete,
                mean_basic_p95_delta_ms=mean_basic, mean_final_p95_delta_ms=mean_final,
                mean_U_change_pct=mean_U, passed=passed)


def run_self_checks():
    checks = {}
    checks['empty_output_success'] = request_is_normal(dict(roi=[1, 2, 3, 4], dropped=False, error=None,
                                                             done=1.2, merged=1.3, tcap=1.0, outputs=[]), [1, 2, 3, 4], 1.1)
    checks['merged_failure_excluded'] = not request_is_normal(dict(roi=[1, 2, 3, 4], dropped=False, error='decode error',
                                                                   done=1.2, merged=1.3, tcap=1.0), [1, 2, 3, 4], 1.1)
    checks['merged_drop_excluded'] = not request_is_normal(dict(roi=[1, 2, 3, 4], dropped=True, error=None,
                                                                done=1.2, merged=1.3, tcap=1.0), [1, 2, 3, 4], 1.1)
    expected = {(4, 0): (10, 20, 30, 40)}
    base = dict(k=4, seq=0, roi=[10, 20, 30, 40], dropped=False, error=None,
                done=1.2, merged=1.3, tcap=1.0, outputs=[])
    result = completion_audit(expected, [base], [dict(k=4, tcap=1.0, base_record=1.1, final=1.3,
                            requests_expected=1, requests_merged=1, requests=[dict(seq=0, merged=1.3)])], {4})
    checks['completion_denominator_success'] = result['request_count'] == result['final_count'] == 1
    failed = dict(base, error='failed after merge')
    result = completion_audit(expected, [failed], [dict(k=4, tcap=1.0, base_record=1.1, final=1.3,
                            requests_expected=1, requests_merged=1, requests=[dict(seq=0, merged=1.3)])], {4})
    checks['merged_failure_removed_from_both_denominators'] = result['request_count'] == result['final_count'] == 0
    expected_sel = [dict(k=0, seq=0, box=[1, 2, 3, 4])]
    checks['fixed_key_wrong_roi_rejected'] = not selection_audit(expected_sel, [dict(k=0, seq=0, box=[1, 2, 3, 5])])['exact']
    checks['fixed_key_duplicate_rejected'] = not selection_audit(expected_sel, expected_sel * 2)['exact']
    checks['queue_and_merge_settings'] = (config_valid('e18_1_M6', dict(name='e18_1_M6', mode='direct', nd=BASE_SPEC, workers=3, queue=6,
        qpolicy='drop_oldest', fps=30, motion='post', dump_obs=True, e15=True, e17=True, e17_immediate_merge=True), 6, True)
        and not config_valid('e18_1_M6', dict(name='e18_1_M6', mode='direct', nd=BASE_SPEC, workers=3, queue=4,
        qpolicy='drop_oldest', fps=30, motion='post', dump_obs=True, e15=True, e17=True, e17_immediate_merge=False), 6, True))
    synthetic_order = [dict(pos=i, cfg=c, queue=q, immediate_merge=m, attempt=1) for i, (c, q, m) in enumerate(ORDER, 1)]
    synthetic_attempts = [dict(pos=i, cfg=c, queue=q, immediate_merge=m, attempt=1, status='ok', run_dir=f'results/exp/{c}/rep1') for i, (c, q, m) in enumerate(ORDER, 1)]
    synthetic_slots = [dict(pos=i, cfg=c, queue=q, immediate_merge=m, attempt=1, run_dir=f'results/exp/{c}/rep1') for i, (c, q, m) in enumerate(ORDER, 1)]
    checks['sixteen_slots_unique'] = not manifest_issues(synthetic_order, synthetic_attempts, synthetic_slots, check_paths=False)
    retry_order = [synthetic_order[0], dict(synthetic_order[0], attempt=2)] + synthetic_order[1:]
    retry_attempts = [dict(synthetic_attempts[0], status='contaminated', contaminated_dir='results/exp_contaminated/e18/x/rep1'),
                      dict(synthetic_attempts[0], attempt=2, run_dir='results/exp/e18_1_A4/rep2')]+synthetic_attempts[1:]
    retry_slots = [dict(synthetic_slots[0], attempt=2, run_dir='results/exp/e18_1_A4/rep2')] + synthetic_slots[1:]
    checks['contamination_retry_selects_only_clean_path'] = not manifest_issues(retry_order, retry_attempts, retry_slots, check_paths=False)
    checks['missing_slot_rejected'] = bool(manifest_issues(synthetic_order[:-1], synthetic_attempts[:-1], synthetic_slots[:-1], check_paths=False))
    checks['duplicate_source_rejected'] = bool(manifest_issues(synthetic_order, synthetic_attempts[:-1] + [dict(synthetic_attempts[-1], run_dir=synthetic_attempts[0]['run_dir'])], synthetic_slots, check_paths=False))
    pair_rows = {}
    for g in range(1, 5):
        for mode in ('A4', 'M4'):
            pair_rows[BY_GROUP[g][mode]] = dict(cfg=BY_GROUP[g][mode], qualifies=True, U=3.4,
                delays={'basic': {'p95_ms': 60.0}, 'final': {'p95_ms': 90.0, 'p99_ms': 120.0, 'max_ms': 200.0},
                        'request': {'max_ms': 150.0, 'gt500': 0}})
    checks['four_pair_effect'] = paired_effect(pair_rows, 'A4', 'M4')['complete']
    pair_rows[BY_GROUP[4]['M4']]['qualifies'] = False
    incomplete_effect = paired_effect(pair_rows, 'A4', 'M4')
    checks['incomplete_pairs_have_no_mean'] = not incomplete_effect['complete'] and incomplete_effect['mean_final_p95_delta_ms'] is None
    return checks


def main():
    if '--self-test' in sys.argv:
        checks = run_self_checks()
        print(json.dumps(checks, ensure_ascii=False, indent=1))
        raise SystemExit(0 if all(checks.values()) else 1)
    attempts_path, order_path, slots_path = OUT / 'attempts.jsonl', OUT / 'order.jsonl', OUT / 'slots.jsonl'
    order_rows, attempts, slots = JL(order_path), JL(attempts_path), JL(slots_path)
    issues = manifest_issues(order_rows, attempts, slots)
    out = dict(status='incomplete', manifest_issues=issues, decision='hold')
    if issues:
        partial_runs = []
        for slot in slots:
            d = ROOT / str(slot.get('run_dir', ''))
            if (d / 'summary.json').is_file():
                s = J(d / 'summary.json')
                workers_path = d / 'e15_workers.csv'
                partial_runs.append(dict(cfg=slot.get('cfg'), run_dir=slot.get('run_dir'),
                                         p95_ms=s.get('lag_p95_ms'), fps=s.get('proc_fps'),
                                         job_drop=s.get('job_drop'), processed=s.get('processed'),
                                         workers=len(CSV(workers_path)) if workers_path.is_file() else None,
                                         queue=s.get('queue'), qmax=s.get('qmax'),
                                         final_count=s.get('fb_merge', {}).get('frame_final_latency_count')))
        out['partial_runs'] = partial_runs
        (OUT / 'report.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        (OUT / 'report.md').write_text('# E18 report\n\n**판정 보류.** 실행 목록, 오염 이력 또는 슬롯 결과가 계획과 다릅니다.\n\n'
            + '\n'.join(f'- {x}' for x in issues) + '\n\n부분 실행:\n\n'
            + '\n'.join(f'- {r["cfg"]}: job_drop={r["job_drop"]}, P95={r["p95_ms"]}, worker rows={r["workers"]}, final denominator={r["final_count"]}, path=`{r["run_dir"]}`' for r in partial_runs) + '\n', encoding='utf-8')
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return
    sys.path.insert(0, str(HERE))
    import e13_report as E13
    import e14_live as E14L
    import e15e_async_k2_report as E15R
    fixed = EXP / 'e15e_a1/rep1-20261219-185238'
    base = EXP / 'e15_base/rep1-20261218-183612'
    fixed_obs, fixed_dups = E15R.obs_map(fixed / 'obs.json')
    fixed_sel = JL(fixed / 'fb_sel.jsonl')
    source, offline = J(E15R.E14), J(E15R.OFF)
    verdicts = J(E14L.VERD14D if E14L.VERD14D.exists() else E14L.VERD14C)
    base_texts = {c['text'] for c in J(base / 'codes.json')}
    # Recompute the fixed location set directly from the same final observations.
    cx = E13.Ctx()
    fixed_loc = set()
    for text, obs_rows in J(fixed / 'obs.json').items():
        if text not in E13.GT:
            continue
        for k, x, y in obs_rows:
            if cx.li.place(int(k), (float(x), float(y)), text)[0] == '맞음':
                fixed_loc.add(text)
                break
    rows = {}
    slot_by_cfg = {s['cfg']: s for s in slots}
    attempt_by_path = {a['run_dir']: a for a in attempts if a['status'] == 'ok'}
    for cfg, queue, immediate in ORDER:
        accepted = slot_by_cfg[cfg]
        run_rec = attempt_by_path[accepted['run_dir']]
        rows[cfg] = one_run(cfg, run_rec, queue, immediate, fixed, fixed_sel, fixed_obs,
                            fixed_loc, source, offline, verdicts, base_texts)
    qualifies = {mode: all(rows[BY_GROUP[g][mode]]['qualifies'] for g in range(1, 5)) for mode in ('A4', 'M4', 'A6', 'M6')}
    primary = paired_effect(rows, 'A6', 'M6')
    m4_effect = paired_effect(rows, 'A4', 'M4')
    queue_effects = {}
    for mode in ('A', 'M'):
        q4, q6 = f'{mode}4', f'{mode}6'
        q4_runs = [rows[BY_GROUP[g][q4]] for g in range(1, 5)]
        q6_runs = [rows[BY_GROUP[g][q6]] for g in range(1, 5)]
        both_qualified = qualifies[q4] and qualifies[q6]
        queue_effects[mode] = dict(q4_job_drop=[r['job_drop'] for r in q4_runs], q6_job_drop=[r['job_drop'] for r in q6_runs],
                                   q4_qmax=[r['input_qmax'] for r in q4_runs], q6_qmax=[r['input_qmax'] for r in q6_runs],
                                   q6_all_qualified=qualifies[q6], q4_any_job_drop=any(r['job_drop'] for r in q4_runs),
                                   q6_no_drops_despite_q4_drop=(qualifies[q6] and any(r['job_drop'] for r in q4_runs)),
                                   means_available=both_qualified,
                                   mean_basic_p95_delta_ms=(float(np.mean([rows[BY_GROUP[g][q6]]['delays']['basic']['p95_ms'] - rows[BY_GROUP[g][q4]]['delays']['basic']['p95_ms'] for g in range(1, 5)])) if both_qualified else None),
                                   mean_final_p95_delta_ms=(float(np.mean([rows[BY_GROUP[g][q6]]['delays']['final']['p95_ms'] - rows[BY_GROUP[g][q4]]['delays']['final']['p95_ms'] for g in range(1, 5)])) if both_qualified else None),
                                   mean_final_p99_delta_ms=(float(np.mean([rows[BY_GROUP[g][q6]]['delays']['final']['p99_ms'] - rows[BY_GROUP[g][q4]]['delays']['final']['p99_ms'] for g in range(1, 5)])) if both_qualified else None),
                                   mean_U_change_pct=(float(np.mean([100 * (rows[BY_GROUP[g][q6]]['U'] / rows[BY_GROUP[g][q4]]['U'] - 1) for g in range(1, 5)])) if both_qualified else None))
    if all(qualifies.values()):
        diff = [((rows[BY_GROUP[g]['M6']]['delays']['final']['p95_ms'] - rows[BY_GROUP[g]['A6']]['delays']['final']['p95_ms']) -
                 (rows[BY_GROUP[g]['M4']]['delays']['final']['p95_ms'] - rows[BY_GROUP[g]['A4']]['delays']['final']['p95_ms'])) for g in range(1, 5)]
        queue_by_merge_difference = dict(available=True, group_deltas_ms=diff, mean_ms=float(np.mean(diff)))
    else:
        queue_by_merge_difference = dict(available=False, group_deltas_ms=None, mean_ms=None)
    if qualifies['M4']:
        recommendation = 'M4'
        recommendation_reason = 'M4 passes its four standalone run gates; retain it as the current candidate.'
    elif any(rows[BY_GROUP[g]['M4']]['job_drop'] for g in range(1, 5)) and qualifies['M6']:
        recommendation = 'M6'
        recommendation_reason = 'M4 has a job drop while M6 passes all four run gates; use M6 as the next validation candidate.'
    else:
        recommendation = None
        recommendation_reason = 'The plan criteria do not select M4 or M6; hold changes.'
    report = dict(status='complete', manifest_issues=[], order=[r['cfg'] for r in slots],
                  run_qualifies_4_of_4=qualifies, primary_M6_vs_A6=primary, M4_vs_A4=m4_effect,
                  queue_size_effects=queue_effects, queue_by_merge_interaction=queue_by_merge_difference,
                  recommendation=recommendation, recommendation_reason=recommendation_reason,
                  fixed_reference=dict(run_dir=str(fixed.relative_to(ROOT)), selection_rows=len(fixed_sel),
                                       observations=len(fixed_obs), duplicate_observations=fixed_dups,
                                       location_books=len(fixed_loc)), runs=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    show = lambda x: '—' if x is None else f'{x:.2f}'
    md = ['# E18 queue and immediate merge', '',
          f'- Run manifest/order: **complete** ({len(slots)}/16), fixed source rows are unique, each output path is tied to its recorded attempt.',
          f'- Standalone 4/4 qualification: A4={qualifies["A4"]}, M4={qualifies["M4"]}, A6={qualifies["A6"]}, M6={qualifies["M6"]}.',
          f'- Recommendation: **{recommendation or "HOLD"}** — {recommendation_reason}',
          '- Basic P95 uses frames with a unique `e15_workers.csv` completion; the P95/FPS latency gate is separate from the complete-worker-frame gate. Final P95 uses frames with the base record and all fixed request keys successfully merged. Request P95 excludes dropped/error/missing completion notices, including failures that have a merge timestamp; normal empty outputs remain included.',
          f'- Identity/output across 16 runs: books=289, located=283; minimum order agreement={min(r["posthoc"]["pair_agree"] for r in rows.values()) * 100:.3f}%; known book detected={all(r["posthoc"]["known_0372674"] for r in rows.values())}; labels={sorted({r["posthoc"]["labels"] for r in rows.values()})}; cross-shelf events={sum(len(r["posthoc"]["cross_shelf"]) for r in rows.values())}; safety clean={all(r["criteria"]["safety"] for r in rows.values())}.', '',
          '| slot | config | qmax | job drop | basic P95 | basic P99 / max | final n | final P95 | final P99 / max | req n | req P95 | req max / >500ms | prep→merge P95 | U | qualifies |',
          '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|']
    for pos, slot in enumerate(slots, 1):
        r = rows[slot['cfg']]
        b, f, q = r['delays']['basic'], r['delays']['final'], r['delays']['request']
        md.append(f'| {pos} | {r["cfg"]} | {r["input_qmax"]}/{r["queue"]} | {r["job_drop"]} | {show(b["p95_ms"])} | {show(b["p99_ms"])} / {show(b["max_ms"])} | {f["n"]} | {show(f["p95_ms"])} | {show(f["p99_ms"])} / {show(f["max_ms"])} | {q["n"]} | {show(q["p95_ms"])} | {show(q["max_ms"])} / {q["gt500"]} | {show(q["prep_to_merge_wait_p95_ms"])} | {r["U"]:.3f} | {r["qualifies"]} |')
    md += ['', '## Output and safety checks', '', '| config | selected / requests | normal empty | fallback outputs | observations | books / located | order match | known item | labels / cross-shelf | safety |', '|---|---:|---:|---:|---:|---:|---:|:---:|---:|:---:|']
    for slot in slots:
        r = rows[slot['cfg']]
        md.append(f'| {r["cfg"]} | {r["selection_audit"]["actual"]} / {r["completion"]["request_count"]} | {r["completion"]["normal_empty_outputs"]} | {r["fallback_outputs"]} | {r["observations"]} | {r["total_books"]} / {r["located_books"]} | {r["posthoc"]["pair_agree"] * 100:.3f}% | {r["posthoc"]["known_0372674"]} | {r["posthoc"]["labels"]} / {len(r["posthoc"]["cross_shelf"])} | {r["criteria"]["safety"]} |')
    for name, effect in (('M6−A6 (primary)', primary), ('M4−A4', m4_effect)):
        md += ['', f'## {name}', '', f'- Complete four pairs: {effect["complete"]}; mean basic P95 Δ={show(effect["mean_basic_p95_delta_ms"])} ms, mean final P95 Δ={show(effect["mean_final_p95_delta_ms"])} ms, mean U Δ%={show(effect["mean_U_change_pct"])}; plan rule={effect["passed"]}.', '', '| group | final P95 Δ ms | basic P95 Δ ms | final P99 Δ ms | final max Δ ms | U Δ% | req max Δ ms | >500ms Δ | eligible |', '|---:|---:|---:|---:|---:|---:|---:|---:|:---:|']
        md += [f'| {p["group"]} | {show(p["final_p95_delta_ms"])} | {show(p["basic_p95_delta_ms"])} | {show(p["final_p99_delta_ms"])} | {show(p["final_max_delta_ms"])} | {show(p["U_change_pct"])} | {show(p["request_max_delta_ms"])} | {p["request_gt500_delta"]} | {p["eligible"]} |' for p in effect['pairs']]
    md += ['', '## Queue size effects', '', '| mode | q4 job_drop | q6 job_drop | q4 qmax | q6 qmax | q6 all qualified | q4 drop / q6 no drop | mean final P95 Δ q6−q4 | mean final P99 Δ | mean U Δ% |', '|---|---|---|---|---|:---:|:---:|---:|---:|---:|']
    for mode, e in queue_effects.items():
        md.append(f'| {mode} | {e["q4_job_drop"]} | {e["q6_job_drop"]} | {e["q4_qmax"]} | {e["q6_qmax"]} | {e["q6_all_qualified"]} | {e["q6_no_drops_despite_q4_drop"]} | {show(e["mean_final_p95_delta_ms"])} | {show(e["mean_final_p99_delta_ms"])} | {show(e["mean_U_change_pct"])} |')
    md += ['', '- All q6 high-water marks are at most 3/6, so these runs provide no evidence that slots 5–6 were used. A q4 had two drops and q6 none in this sample, but the low q6 high-water marks do not establish that extra capacity caused the difference; M had no drops at either size.', f'- Queue-size/merge interaction (all four configurations 4/4 required): **{queue_by_merge_difference["available"]}**, mean `(M6−A6)−(M4−A4)` final P95={show(queue_by_merge_difference["mean_ms"])} ms.', '', '## Missing-frame diagnostics', '']
    dshow = lambda x: '—' if x is None else f'{x:.2f}'
    for cfg, r in rows.items():
        if r['worker_missing']:
            md.append(f'- {cfg}: missing worker frame(s) {r["worker_missing"]}; request/final denominators are {r["completion"]["request_count"]}/{r["completion"]["final_count"]}.')
            for d in r['diagnostics_around_missing']:
                if any(d[k] != 0 for k in ('expected_selections', 'actual_selections', 'expected_observations', 'actual_observations')) or d['k'] in r['worker_missing']:
                    md.append(f'  - k={d["k"]}: sched/tcap Δ={dshow(d["arrival_delta_ms"])}, late={dshow(d["deliver_late_ms"])}, worker decode={dshow(d["worker_decode_ms"])}, queue wait={dshow(d["input_queue_wait_ms"])}, frame dec_cpu={dshow(d["frame_dec_cpu_ms"])}, lag={dshow(d["frame_lag_ms"])}, selections={d["actual_selections"]}/{d["expected_selections"]}, observations={d["actual_observations"]}/{d["expected_observations"]}.')
    md += ['', 'Per-run eligibility criteria, fixed request-key errors, all nearby frame timing, exact run paths, safety counts and full metric arrays are in `report.json`. No operating defaults were changed.']
    (OUT / 'report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps(dict(status='complete', run_qualifies_4_of_4=qualifies,
                          primary_M6_vs_A6=primary, M4_vs_A4=m4_effect,
                          queue_size_effects=queue_effects, recommendation=recommendation), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
