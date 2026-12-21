#!/usr/bin/env python3
"""E19 full-video audit, exact output comparison, and R/X/Y decision."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results/e19'
EXP = ROOT / 'results/exp'
N, FPS = 4337, 30
BASE_SPEC = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2;fb=zr;fbk=2;fbsel=randf;fbasync=1;fbq=16;fbthreads=1'
ORDER = tuple((f'e19_{g}_{v}', g, v) for g, seq in enumerate((('R', 'X', 'Y'), ('Y', 'X', 'R'),
                                                                ('X', 'Y', 'R'), ('R', 'Y', 'X')), 1) for v in seq)
EXPECTED_K = set(range(N))


def J(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def JL(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def CSV(path):
    import csv
    with Path(path).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def obs_map(path):
    obs, duplicates = {}, []
    for text, rows in J(path).items():
        for k, x, y in rows:
            key = (int(k), text)
            if key in obs:
                duplicates.append(key)
            obs[key] = (round(float(x), 1), round(float(y), 1))
    return obs, duplicates


def ref_output_map(rows):
    return Counter((int(r['k']), int(r['pick']), tuple(map(int, r['roi'])), r['text'],
                    None if r['c'] is None else tuple(round(float(v), 1) for v in r['c'])) for r in rows)


def actual_output_map(rows):
    return Counter((int(r['k']), int(r['seq']), tuple(map(int, r['roi'])), r['text'],
                    None if r.get('c') is None else tuple(round(float(v), 1) for v in r['c'])) for r in rows)


def run_path_ok(path, cfg):
    p = Path(str(path))
    return (not p.is_absolute() and '..' not in p.parts and len(p.parts) == 4
            and p.parts[:3] == ('results', 'exp', cfg))


def manifest_issues(order_rows, attempts, slots, check_paths=True):
    issues = []
    planned = {cfg: (i, g, v) for i, (cfg, g, v) in enumerate(ORDER, 1)}
    seq = []
    for row in order_rows:
        cfg = row.get('cfg')
        if cfg not in planned:
            issues.append(f'unplanned config in order: {cfg}')
            continue
        pos, group, variant = planned[cfg]
        extra = {'R': 0, 'X': 1, 'Y': 2}[variant]
        if (row.get('pos'), row.get('group'), row.get('extra_cap'), row.get('queue'), row.get('immediate_merge')) != (pos, group, extra, 4, True):
            issues.append(f'wrong order metadata for {cfg}')
        item = (cfg, group, variant)
        if not seq or seq[-1] != item:
            seq.append(item)
    if seq != list(ORDER):
        issues.append('order does not match R X Y / Y X R / X Y R / R Y X')
    if len(slots) != len(ORDER) or [s.get('cfg') for s in slots] != [c for c, _, _ in ORDER]:
        issues.append('slot manifest is incomplete or out of order')
    if len(order_rows) != len(attempts):
        issues.append(f'order/attempt count differs ({len(order_rows)} vs {len(attempts)})')
    for i, (o, a) in enumerate(zip(order_rows, attempts), 1):
        if any(o.get(k) != a.get(k) for k in ('pos', 'group', 'cfg', 'extra_cap', 'queue', 'immediate_merge', 'attempt')):
            issues.append(f'order and attempt disagree at attempt row {i}')
    paths = [a.get('run_dir') for a in attempts]
    if len(paths) != len(set(paths)):
        issues.append('an original result directory is recorded more than once')
    contaminated = [a.get('contaminated_dir') for a in attempts if a.get('status') == 'contaminated']
    if any(not p for p in contaminated) or len(contaminated) != len(set(contaminated)):
        issues.append('contaminated move path is missing or duplicated')
    accepted, by_slot, ok_by_slot = {}, defaultdict(list), defaultdict(list)
    for attempt in attempts:
        cfg = attempt.get('cfg')
        if cfg not in planned:
            issues.append(f'unplanned attempt config: {cfg}')
            continue
        pos, group, variant = planned[cfg]
        extra = {'R': 0, 'X': 1, 'Y': 2}[variant]
        if (attempt.get('pos'), attempt.get('group'), attempt.get('extra_cap'), attempt.get('queue'), attempt.get('immediate_merge')) != (pos, group, extra, 4, True):
            issues.append(f'wrong attempt metadata for {cfg}')
        if attempt.get('status') not in ('ok', 'contaminated'):
            issues.append(f'undecided attempt at {cfg}: {attempt.get("status")}')
        key = (pos, cfg)
        by_slot[key].append(attempt)
        if attempt.get('status') == 'ok':
            ok_by_slot[key].append(attempt)
        if not run_path_ok(attempt.get('run_dir'), cfg):
            issues.append(f'run path escapes or mismatches E19 config {cfg}')
        if attempt.get('status') == 'contaminated':
            moved = Path(str(attempt.get('contaminated_dir', '')))
            if moved.is_absolute() or '..' in moved.parts or moved.parts[:3] != ('results', 'exp_contaminated', 'e19'):
                issues.append(f'contaminated path escapes the E19 quarantine for {cfg}')
            if check_paths:
                src, dst = ROOT / str(attempt.get('run_dir', '')), ROOT / moved
                if src.exists() or not (dst / 'summary.json').is_file():
                    issues.append(f'contaminated attempt move is missing or source remains for {cfg}')
    for pos, (cfg, _, _) in enumerate(ORDER, 1):
        xs = by_slot.get((pos, cfg), [])
        if [a.get('attempt') for a in xs] != list(range(1, len(xs) + 1)) or len(xs) > 3:
            issues.append(f'non-contiguous or excessive attempts at slot {pos} {cfg}')
        if len(ok_by_slot.get((pos, cfg), [])) != 1 or not xs or xs[-1].get('status') != 'ok':
            issues.append(f'slot {pos} {cfg} has no unique final clean attempt')
        if any(a.get('status') != 'contaminated' for a in xs[:-1]):
            issues.append(f'a valid attempt was retried at slot {pos} {cfg}')
        if xs:
            accepted[(pos, cfg)] = ok_by_slot[(pos, cfg)][0]
    for slot in slots:
        cfg, pos = slot.get('cfg'), slot.get('pos')
        if cfg not in planned or (pos, cfg) not in accepted:
            issues.append(f'slot does not select a planned final attempt: {cfg}')
            continue
        attempt = accepted[(pos, cfg)]
        if any(slot.get(k) != attempt.get(k) for k in ('attempt', 'run_dir', 'extra_cap', 'queue', 'immediate_merge')):
            issues.append(f'slot path/attempt disagrees with final clean attempt for {cfg}')
        if check_paths:
            d = ROOT / str(slot.get('run_dir', ''))
            required = ('summary.json', 'config.json', 'frames.csv', 'codes.json', 'obs.json', 'motion.csv',
                        'fb_stats.json', 'fb_sel.jsonl', 'fb_obs.jsonl', 'fb_merge.jsonl', 'fb_async.jsonl',
                        'e15_workers.csv', 'e15_input.csv', 'e17_cpu.json', 'tegrastats.log')
            absent = [x for x in required if not (d / x).is_file()]
            if absent:
                issues.append(f'{cfg} lacks required instrumentation: {absent}')
    return sorted(set(issues))


def config_valid(cfg, config, extra):
    return (config.get('name') == cfg and config.get('mode') == 'direct'
            and config.get('nd') == f'{BASE_SPEC};fbextra={extra}'
            and config.get('workers') == 3 and config.get('queue') == 4
            and config.get('qpolicy') == 'drop_oldest' and config.get('fps') == FPS
            and config.get('motion') == 'post' and config.get('dump_obs') is True
            and config.get('e15') is True and config.get('e17') is True
            and config.get('e17_immediate_merge') is True and config.get('reps') == 1)


def posthoc(d, cfg):
    base = OUT / 'posthoc'
    base.mkdir(parents=True, exist_ok=True)
    final = base / cfg
    if final.exists():
        raise FileExistsError(final)
    temp = Path(tempfile.mkdtemp(prefix=f'.{cfg}.', dir=base))
    commands = [
        ['exp/nd_order.py', '--obs', str(d / 'obs.json'), '--motion', str(d / 'motion.csv'), '--out', str(temp / 'nd')],
        ['exp/order_eval.py', '--codes', str(temp / 'nd_codes.json'), '--out', str(temp / 'order.json')],
        ['exp/shelf_assign.py', '--obs', str(temp / 'nd_obs.json'), '--out', str(temp / 'shelf.json')],
    ]
    for i, cmd in enumerate(commands, 1):
        p = subprocess.run([sys.executable, '-I', *cmd], cwd=ROOT, capture_output=True, text=True)
        (temp / f'command_{i}.log').write_text(p.stdout + p.stderr, encoding='utf-8')
        if p.returncode:
            raise RuntimeError(f'{cfg} posthoc command failed: {cmd[0]}: {p.stderr[-1000:]}')
    os.rename(temp, final)
    order, shelf = J(final / 'order.json'), J(final / 'shelf.json')
    return dict(pair_agree=order['pair_agree'], known_0372674=('0372674' in J(final / 'nd_codes.json') and bool(order['known_in_obs'])),
                labels=len(shelf['labels']), cross_shelf=sorted(t for t, b in shelf['books'].items() if b['cls'] == '타서가'),
                order_file=(final / 'order.json').relative_to(ROOT).as_posix(),
                shelf_file=(final / 'shelf.json').relative_to(ROOT).as_posix())


def one_run(slot, attempt, ref, safety_file, base_texts):
    import e13_report as E13
    import e18_analyze as E18

    cfg, variant = slot['cfg'], slot['cfg'].rsplit('_', 1)[1]
    extra = {'R': 0, 'X': 1, 'Y': 2}[variant]
    d = ROOT / slot['run_dir']
    expected_files = ('summary.json', 'config.json', 'frames.csv', 'codes.json', 'obs.json', 'motion.csv',
                      'fb_stats.json', 'fb_sel.jsonl', 'fb_obs.jsonl', 'fb_merge.jsonl', 'fb_async.jsonl',
                      'e15_workers.csv', 'e15_input.csv', 'e17_cpu.json', 'tegrastats.log')
    missing = [name for name in expected_files if not (d / name).is_file()]
    config, summary = J(d / 'config.json'), J(d / 'summary.json')
    config_ok = config_valid(cfg, config, extra)
    frames, worker_rows, input_rows = CSV(d / 'frames.csv'), CSV(d / 'e15_workers.csv'), CSV(d / 'e15_input.csv')
    frame_by_k, worker_by_k, input_by_k = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in frames: frame_by_k[int(r['k'])].append(r)
    for r in worker_rows: worker_by_k[int(r['k'])].append(r)
    for r in input_rows: input_by_k[int(r['k'])].append(r)
    worker_k = {k for k, rows in worker_by_k.items() if len(rows) == 1}
    frames_exact = len(frames) == N and set(frame_by_k) == EXPECTED_K and all(len(x) == 1 for x in frame_by_k.values())
    workers_exact = len(worker_rows) == N and set(worker_by_k) == EXPECTED_K and all(len(x) == 1 for x in worker_by_k.values())
    inputs_exact = len(input_rows) == N and set(input_by_k) == EXPECTED_K and all(len(x) == 1 for x in input_by_k.values())

    expected_sel = [dict(k=int(r['k']), seq=int(r['pick']), box=list(map(int, r['box']))) for r in ref['selection']]
    actual_sel = JL(d / 'fb_sel.jsonl')
    sel_audit = E18.selection_audit(expected_sel, actual_sel)
    ordered_selection = all(int(r.get('pick', -1)) == int(r.get('seq', -2)) and int(r.get('job', -1)) == 0 for r in actual_sel)
    expected_roi = {(int(r['k']), int(r['pick'])): tuple(map(int, r['box'])) for r in ref['selection']}
    async_rows, merge_rows = JL(d / 'fb_async.jsonl'), JL(d / 'fb_merge.jsonl')
    completion = E18.completion_audit(expected_roi, async_rows, merge_rows, worker_k)
    merge_audit = summary.get('fb_merge', {}).get('request_audit') or {}
    async_summary = summary.get('fb_async') or {}
    fallback_rows = JL(d / 'fb_obs.jsonl')
    fallback_exact = actual_output_map(fallback_rows) == ref_output_map(ref['fallback'])
    fb_stats = J(d / 'fb_stats.json')
    expected_arm = f'zrrandf_2' + (f'+{extra}' if extra else '')
    fallback_arm_exact = all(r.get('arm') == expected_arm for r in fallback_rows)
    fb_stats_exact = (fb_stats.get('fb') == 'zr' and fb_stats.get('fbk') == 2
                      and fb_stats.get('fbsel') == 'randf' and fb_stats.get('tries') == ref['requests']
                      and fb_stats.get('accepted') == ref['fallback_outputs']
                      and fb_stats.get('fb_async_done') == ref['requests']
                      and fb_stats.get('fb_async_errors') == fb_stats.get('fb_drop') == 0
                      and fb_stats.get('fb_async_qmax', 99) <= 16)

    actual_obs, obs_dups = obs_map(d / 'obs.json')
    expected_obs, expected_obs_dups = obs_map(OUT / f'reference/{variant}/obs.json')
    actual_codes, expected_codes = J(d / 'codes.json'), J(OUT / f'reference/{variant}/codes.json')
    code_texts = {c['text'] for c in actual_codes}
    first_frame = {c['text']: int(c['first_frame']) for c in actual_codes}
    expected_first = {c['text']: int(c['first_frame']) for c in expected_codes}
    motion_equal = (d / 'motion.csv').read_bytes() == (OUT / f'reference/{variant}/motion.csv').read_bytes()

    post = posthoc(d, cfg)
    order_data, shelf_data = J(ROOT / post['order_file']), J(ROOT / post['shelf_file'])
    actual_position = dict(pair_agree=order_data['pair_agree'],
                           known_0372674=('0372674' in J((ROOT / post['order_file']).with_name('nd_codes.json')) and bool(order_data['known_in_obs'])),
                           labels=len(shelf_data['labels']), cross_shelf=post['cross_shelf'])

    cx = E13.Ctx()
    fb_out = [dict(k=int(r['k']), text=r['text'], c=r.get('c'), roi=r['roi']) for r in fallback_rows]
    res = dict(fb_log=fb_out, texts=sorted(code_texts))
    verdict_sheet = {safety_file['arm']: safety_file['verdicts']}
    safety_eval = E13.evaluate_arm(safety_file['arm'], res, dict(texts=sorted(base_texts)), cx, verdict_sheet)
    tr = safety_eval['tr']
    safety_actual = dict(lost=safety_eval['lost'], new_unlisted=safety_eval['new_unl'], new_books=safety_eval['new_books'],
                         new_location_books=safety_eval['n_loc'], wrong=[u['key'] for u in tr['wrong']],
                         pending=[u['key'] for u in tr['pend']], unknown=[u['key'] for u in tr['unk']],
                         label_errors=[u['key'] for u in tr['lab_err']], tier2=len(tr['t2']),
                         tier3_sample=len(tr['s3']), cap_ok=tr['cap_ok'])
    safety_hashes = dict(code_set=hashlib.sha256('\n'.join(ref['code_texts']).encode()).hexdigest(),
                         fallback=hashlib.sha256(json.dumps(ref['fallback'], sort_keys=True, separators=(',', ':')).encode()).hexdigest())
    safety_bound = (safety_file['code_set_sha256'] == safety_hashes['code_set']
                    and safety_file['fallback_output_sha256'] == safety_hashes['fallback']
                    and safety_file['verdicts'] == ref['eye_verdicts']
                    and set(u['key'] for u in tr['t2'] + tr['s3']) == set(safety_file['verdicts']))

    located = set()
    for (k, text), center in actual_obs.items():
        if text in E13.GT and cx.li.place(k, center, text)[0] == '맞음':
            located.add(text)
    expected_located = set(ref['location_books'])
    position_match = actual_position == ref['position']
    book_set_match = sorted(code_texts & E13.GT) == ref['books']
    basic_delays = [float(frame_by_k[k][0]['lag']) for k in worker_k if k in frame_by_k and len(frame_by_k[k]) == 1]
    input_wait = [float(frame_by_k[k][0]['qwait']) for k in worker_k if k in frame_by_k and len(frame_by_k[k]) == 1]
    request_expected = ref['requests']
    final_count_summary = summary.get('fb_merge', {}).get('frame_final_latency_count')
    exact_requests = (sel_audit['exact'] and ordered_selection and len(actual_sel) == request_expected
                      and completion['request_count'] == request_expected
                      and not completion['request_missing_or_failed']
                      and completion['error_rows'] == completion['dropped_rows'] == 0
                      and len(async_rows) == request_expected
                      and async_summary.get('requests') == async_summary.get('completed') == async_summary.get('merged') == request_expected
                      and async_summary.get('dropped') == async_summary.get('errors') == 0
                      and summary['fb_merge'].get('unresolved_frames') == 0 and merge_audit.get('passed') is True)
    criteria = dict(config=config_ok,
                    input_frames=inputs_exact,
                    frame_rows=frames_exact and summary['processed'] == N and summary['dropped'] == 0,
                    worker_frames=workers_exact and summary['job_drop'] == 0,
                    basic_realtime=bool(basic_delays) and E18.pct(basic_delays, 95) <= 80 and round(summary['proc_fps']) == FPS,
                    selections=sel_audit['exact'] and ordered_selection and len(actual_sel) == request_expected,
                    requests=exact_requests and completion['request_p95_ms'] <= 500,
                    final_latency_frames=completion['final_count'] == N and not completion['final_bad_frames'],
                    fallback_outputs=fallback_exact and fallback_arm_exact and fb_stats_exact
                    and len(fallback_rows) == ref['fallback_outputs'],
                    final_observations=not obs_dups and not expected_obs_dups and actual_obs == expected_obs,
                    code_set=sorted(code_texts) == ref['code_texts'], first_frames=first_frame == ref['first_frame'],
                    motion=motion_equal, books=book_set_match and len(code_texts & E13.GT) == len(ref['books']),
                    located_books=sorted(located) == sorted(expected_located),
                    position=position_match and post['pair_agree'] >= .995 and post['known_0372674']
                    and post['labels'] == 12 and not post['cross_shelf'],
                    safety=safety_bound and safety_actual == ref['safety'] and not safety_eval['lost']
                    and not safety_eval['new_unl'] and not tr['wrong'] and not tr['pend']
                    and not tr['unk'] and not tr['lab_err'] and tr['cap_ok'])
    delays = dict(basic=dict(n=len(basic_delays), p95_ms=E18.pct(basic_delays, 95), p99_ms=E18.pct(basic_delays, 99),
                             max_ms=max(basic_delays, default=None), gt80=sum(x > 80 for x in basic_delays),
                             gt80_pct=100 * sum(x > 80 for x in basic_delays) / len(basic_delays) if basic_delays else None),
                  final=dict(n=completion['final_count'], p95_ms=completion['final_p95_ms'], p99_ms=completion['final_p99_ms'],
                             max_ms=completion['final_max_ms'], gt80=completion['final_gt80'], gt80_pct=completion['final_gt80_pct']),
                  request=dict(n=completion['request_count'], p95_ms=completion['request_p95_ms'],
                               p99_ms=completion['request_p99_ms'], max_ms=completion['request_max_ms'],
                               gt500=completion['request_gt500'], gt500_pct=completion['request_gt500_pct'],
                               normal_empty_outputs=completion['normal_empty_outputs'],
                               prep_to_merge_wait_p95_ms=completion['prep_to_merge_wait_p95_ms']))
    U = J(d / 'e17_cpu.json')['cpu_s_per_video_s']
    result = dict(cfg=cfg, group=int(slot['group']), variant=variant, extra_cap=extra,
                  run_dir=slot['run_dir'], attempt=slot['attempt'], avail_mb=slot['avail_mb'], status=attempt['status'],
                  queue=4, immediate_merge=True, p95_ms=summary['lag_p95_ms'], fps=summary['proc_fps'],
                  processed=summary['processed'], dropped=summary['dropped'], job_drop=summary['job_drop'],
                  worker_count=len(worker_rows), worker_missing=sorted(EXPECTED_K - worker_k), input_frame_count=len(input_rows),
                  input_qmax=summary.get('qmax'), input_qwait_p95_ms=E18.pct(input_wait, 95),
                  input_qwait_p99_ms=E18.pct(input_wait, 99), input_qwait_max_ms=max(input_wait, default=None),
                  selection_audit=sel_audit, request_audit=merge_audit,
                  request_keys_expected=request_expected, request_rows=len(async_rows), completion=completion,
                  fallback_arm=expected_arm, fallback_arm_exact=fallback_arm_exact, fb_stats=fb_stats,
                  delays=delays, summary_final_count=final_count_summary, U=U,
                  total_books=len(code_texts & E13.GT), located_books=len(located), located_texts=sorted(located),
                  observations=len(actual_obs), fallback_outputs=len(fallback_rows),
                  first_frame_differences=sorted(k for k in set(first_frame) | set(ref['first_frame']) if first_frame.get(k) != ref['first_frame'].get(k)),
                  position=post, safety=safety_actual, safety_bound=safety_bound, safety_hashes=safety_hashes,
                  missing_files=missing, criteria=criteria, qualifies=(not missing and all(criteria.values())
                  and attempt['status'] == 'ok' and slot['avail_mb'] >= 2800), posthoc_files={k: post[k] for k in ('order_file', 'shelf_file')})
    return result


def pair_effect(rows, variant):
    pairs = []
    for group in range(1, 5):
        candidate, base = rows[f'e19_{group}_{variant}'], rows[f'e19_{group}_R']
        delta = lambda x, y: None if x is None or y is None else x - y
        U_pct = None if not base['U'] else 100 * (candidate['U'] / base['U'] - 1)
        pairs.append(dict(group=group, candidate=candidate['cfg'], R=base['cfg'],
                          eligible=candidate['qualifies'] and base['qualifies'],
                          basic_p95_delta_ms=delta(candidate['delays']['basic']['p95_ms'], base['delays']['basic']['p95_ms']),
                          final_p95_delta_ms=delta(candidate['delays']['final']['p95_ms'], base['delays']['final']['p95_ms']),
                          final_p99_delta_ms=delta(candidate['delays']['final']['p99_ms'], base['delays']['final']['p99_ms']),
                          U_change_pct=U_pct,
                          request_max_delta_ms=delta(candidate['delays']['request']['max_ms'], base['delays']['request']['max_ms']),
                          request_gt500_delta=candidate['delays']['request']['gt500'] - base['delays']['request']['gt500']))
    complete = all(x['eligible'] for x in pairs)
    means = {key: (sum(p[key] for p in pairs) / len(pairs) if complete else None)
             for key in ('basic_p95_delta_ms', 'final_p95_delta_ms', 'final_p99_delta_ms', 'U_change_pct')}
    return dict(candidate=variant, pairs=pairs, complete=complete, means=means)


def run_self_checks():
    import e18_analyze as E18
    c = {}
    c['three_expected_request_denominators'] = [8608, 10462, 10859] == [
        J(OUT / f'reference/reference_{v}.json')['requests'] for v in 'RXY']
    expected = {(8, 0): (10, 20, 30, 40)}
    good = dict(k=8, seq=0, roi=[10, 20, 30, 40], tcap=1.0, done=1.2, merged=1.3,
                dropped=False, error=None, outputs=[])
    merge = [dict(k=8, tcap=1.0, base_record=1.1, final=1.3, requests_expected=1,
                  requests_merged=1, requests=[dict(seq=0, merged=1.3)])]
    ok = E18.completion_audit(expected, [good], merge, {8})
    bad = E18.completion_audit(expected, [dict(good, error='failure')], merge, {8})
    c['normal_empty_and_merged_failure'] = ok['request_count'] == ok['final_count'] == 1 and bad['request_count'] == bad['final_count'] == 0
    c['selection_roi_and_duplicate_rejected'] = (
        E18.selection_audit([dict(k=1, seq=0, box=[1, 2, 3, 4])], [dict(k=1, seq=0, box=[1, 2, 3, 5])])['exact'] is False
        and E18.selection_audit([dict(k=1, seq=0, box=[1, 2, 3, 4])], [dict(k=1, seq=0, box=[1, 2, 3, 4])] * 2)['exact'] is False)
    c['official_order_has_twelve_unique_slots'] = len(ORDER) == len({x[0] for x in ORDER}) == 12
    return c


def write_report(report, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    show = lambda x: '—' if x is None else f'{x:.2f}'
    md = ['# E19 선택적 대체 해독', '',
          f'- 실행 목록: {report["status"]} ({len(rows)}/12 clean slots); 판정: **{report["decision"]}**.',
          '- 기본 P95는 완료한 워커 프레임을, 최종 P95는 기본 기록과 그 프레임의 전체 대체 요청이 성공적으로 병합된 프레임을 사용합니다. 요청 P95는 정상 완료만 포함하며 정상 빈 출력은 포함합니다.',
          '- 절대 통과 기준: 반올림 FPS 30, 기본 P95 ≤80 ms, 대체 요청 P95 ≤500 ms; 입력·워커·대체 요청·최종 병합 각각 4,337/기대 분모 완전성; 선택·출력·관측·위치·안전 기준 전체 일치.', '',
          '| slot | cfg | 추가 | qmax/4 | job drop | 기본 P95 | 기본 P99/max | 요청 n | 요청 P95/max (>500) | 최종 n | 최종 P95 | 최종 P99/max | U | 위치 | 적합 |',
          '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|']
    order = report.get('order', [])
    for pos, cfg in enumerate(order, 1):
        if cfg not in rows:
            continue
        r = rows[cfg]; b, f, q = r['delays']['basic'], r['delays']['final'], r['delays']['request']
        md.append(f'| {pos} | {cfg} | {r["extra_cap"]} | {r["input_qmax"]}/4 | {r["job_drop"]} | {show(b["p95_ms"])} | {show(b["p99_ms"])} / {show(b["max_ms"])} | {q["n"]} | {show(q["p95_ms"])} / {show(q["max_ms"])} ({q["gt500"]}) | {f["n"]} | {show(f["p95_ms"])} | {show(f["p99_ms"])} / {show(f["max_ms"])} | {r["U"]:.3f} | {r["located_books"]} | {r["qualifies"]} |')
    md += ['', '## 출력·안전 검사', '', '| cfg | 요청 | 대체 출력 | 최종 관측 | 책/위치 | 순서 일치 | 0372674 | 라벨 | 타서가 | 안전 |', '|---|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|']
    for cfg in order:
        if cfg not in rows: continue
        r=rows[cfg]
        md.append(f'| {cfg} | {r["selection_audit"]["actual"]} / {r["completion"]["request_count"]} | {r["fallback_outputs"]} | {r["observations"]} | {r["total_books"]}/{r["located_books"]} | {r["position"]["pair_agree"]*100:.3f}% | {r["position"]["known_0372674"]} | {r["position"]["labels"]} | {len(r["position"]["cross_shelf"])} | {r["criteria"]["safety"]} |')
    md += ['', '## 구성 간 차이', '', '| 후보 | 그룹 | 기본 P95 Δ ms | 최종 P95 Δ ms | 최종 P99 Δ ms | U Δ% | 두 회차 적합 |', '|---|---:|---:|---:|---:|---:|:---:|']
    for variant, effect in report.get('paired_effects', {}).items():
        for p in effect['pairs']:
            md.append(f'| {variant}−R | {p["group"]} | {show(p["basic_p95_delta_ms"])} | {show(p["final_p95_delta_ms"])} | {show(p["final_p99_delta_ms"])} | {show(p["U_change_pct"])} | {p["eligible"]} |')
        m=effect['means']
        md.append(f'| {variant}−R 평균 | — | {show(m["basic_p95_delta_ms"])} | {show(m["final_p95_delta_ms"])} | {show(m["final_p99_delta_ms"])} | {show(m["U_change_pct"])} | {effect["complete"]} |')
    md += ['', '## 사후 분석 파일', '']
    for cfg in order:
        if cfg in rows:
            md.append(f'- {cfg}: `[{rows[cfg]["posthoc_files"]["shelf_file"]}]`, `[{rows[cfg]["posthoc_files"]["order_file"]}]`.')
    md += ['', '## 판정 근거', '', report.get('decision_reason', ''), '',
           '- 운영 기본값은 변경하지 않았습니다. E16 실패와 E17c/d 보류 상태는 유지했습니다.',
           '- 이번 자료는 지정 영상 한 편에서의 측정입니다. 다른 영상에 대한 일반화나 미측정 경로의 오독률은 포함하지 않습니다.']
    (OUT / 'report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')


def main():
    if '--self-check' in sys.argv:
        sys.path.insert(0, str(HERE))
        checks = run_self_checks()
        print(json.dumps(checks, ensure_ascii=False, indent=1))
        raise SystemExit(0 if all(checks.values()) else 1)
    sys.path.insert(0, str(HERE))
    import e13_report as E13
    order_rows, attempts, slots = JL(OUT / 'order.jsonl'), JL(OUT / 'attempts.jsonl'), JL(OUT / 'slots.jsonl')
    issues = manifest_issues(order_rows, attempts, slots)
    rows = {}
    if not issues:
        base = EXP / 'e15_base/rep1-20261218-183612'
        base_texts = {c['text'] for c in J(base / 'codes.json')}
        for slot in slots:
            variant = slot['cfg'].rsplit('_', 1)[1]
            ref = J(OUT / f'reference/reference_{variant}.json')
            safety_file = J(OUT / f'safety_verdicts_{variant}.json')
            attempt = next(a for a in attempts if a['run_dir'] == slot['run_dir'] and a['status'] == 'ok')
            rows[slot['cfg']] = one_run(slot, attempt, ref, safety_file, base_texts)
        for variant in ('X', 'Y'):
            for group in range(1, 5):
                row = rows[f'e19_{group}_{variant}']
                R = rows[f'e19_{group}_R']
                row['criteria']['location_superset_and_gain'] = (
                    set(R['located_texts']) <= set(row['located_texts'])
                    and row['located_books'] >= R['located_books'] + 1)
                row['qualifies'] = all(row['criteria'].values()) and row['status'] == 'ok' and row['avail_mb'] >= 2800
        qualifies = {v: all(rows[f'e19_{g}_{v}']['qualifies'] for g in range(1, 5)) for v in 'RXY'}
        paired = {v: pair_effect(rows, v) for v in ('X', 'Y')}
        if not qualifies['R']:
            decision, reason = 'HOLD', 'R is not 4/4 qualified; retain existing operating behavior and do not select a replacement.'
        else:
            candidates = [v for v in ('X', 'Y') if qualifies[v]]
            decision = max(candidates, key=lambda v: (min(rows[f'e19_{g}_{v}']['located_books'] for g in range(1, 5)),
                                                       min(rows[f'e19_{g}_{v}']['total_books'] for g in range(1, 5)),
                                                       -sum(rows[f'e19_{g}_{v}']['request_keys_expected'] for g in range(1, 5)))) if candidates else 'R'
            reason = (f'{decision} is the qualified candidate with the most automatic locations, then books, then fewer requests.'
                      if decision != 'R' else 'Neither X nor Y is 4/4 qualified; retain the qualified R setting.')
        report = dict(status='complete', manifest_issues=[], order=[s['cfg'] for s in slots],
                      run_qualifies_4_of_4=qualifies, paired_effects=paired, decision=decision,
                      decision_reason=reason, runs=rows,
                      reference=dict(status=J(OUT / 'reference_gate.json')['status'],
                                     requests={v: J(OUT / f'reference/reference_{v}.json')['requests'] for v in 'RXY'}))
    else:
        report = dict(status='incomplete', manifest_issues=issues, order=[r.get('cfg') for r in order_rows],
                      decision='HOLD', decision_reason='Execution manifest is incomplete or inconsistent; no candidate selected.',
                      partial_runs=[dict(cfg=s.get('cfg'), run_dir=s.get('run_dir'), exists=(ROOT / str(s.get('run_dir', '')) / 'summary.json').is_file()) for s in slots])
    write_report(report, rows)
    print(json.dumps(dict(status=report['status'], manifest_issues=report.get('manifest_issues'),
                          decision=report['decision'], run_qualifies_4_of_4=report.get('run_qualifies_4_of_4'),
                          posthoc_paths={k:r.get('posthoc_files') for k,r in rows.items()}), ensure_ascii=False, indent=1))
    if report['status'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
