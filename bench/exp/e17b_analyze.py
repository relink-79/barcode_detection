#!/usr/bin/env python3
"""Audit E17b full-video runs against fixed E15e data and apply the plan gates."""
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results/e17'
N = 4337
BASE_SPEC = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2;fb=zr;fbk=2;fbsel=randf;fbasync=1;fbq=16;fbthreads=1'
GROUPS = {
    1: ('A', 'G', 'M', 'C'),
    2: ('G', 'C', 'A', 'M'),
    3: ('C', 'M', 'G', 'A'),
    4: ('M', 'A', 'C', 'G'),
}
EXPECTED_ORDER = [f'e17b_{g}_{c}' for g, items in GROUPS.items() for c in items]


def J(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def JL(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def norm_sel(path):
    return [(int(r['k']), int(r['seq']), tuple(r['box'])) for r in JL(path)]


def norm_req(path):
    out = []
    for r in JL(path):
        outs = sorted((int(o['k']), int(o['seq']), tuple(o['roi']), o['fmt'], o['text'],
                       None if o.get('c') is None else tuple(o['c'])) for o in r['outputs'])
        out.append((int(r['k']), int(r['seq']), tuple(r['roi']), bool(r['dropped']), r['error'], outs))
    return out


def frame_texts(obs):
    out = defaultdict(set)
    for (k, text), _center in obs.items():
        out[k].add(text)
    return out


def first_frames(obs):
    result = {}
    for k, text in obs:
        result[text] = min(k, result.get(text, k))
    return result


def frame_queue_diagnostics(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        frames = list(csv.DictReader(f))
    return ([int(r['k']) for r in frames if int(r['jobs']) and float(r['dec_cpu']) == 0],
            max((float(r['qwait']) for r in frames), default=0.0))


def posthoc(d, cfg):
    out = OUT / 'posthoc' / cfg
    out.mkdir(parents=True, exist_ok=True)
    commands = [
        ['exp/nd_order.py', '--obs', str(d / 'obs.json'), '--motion', str(d / 'motion.csv'), '--out', str(out / 'nd')],
        ['exp/order_eval.py', '--codes', str(out / 'nd_codes.json'), '--out', str(out / 'order.json')],
        ['exp/shelf_assign.py', '--obs', str(out / 'nd_obs.json'), '--out', str(out / 'shelf.json')],
    ]
    for i, cmd in enumerate(commands):
        p = subprocess.run([sys.executable, '-I', *cmd], cwd=ROOT, capture_output=True, text=True)
        (out / f'command_{i+1}.log').write_text(p.stdout + p.stderr, encoding='utf-8')
        if p.returncode:
            raise RuntimeError(f'{cfg} posthoc command failed: {cmd[0]}')
    order, shelf = J(out / 'order.json'), J(out / 'shelf.json')
    return dict(pair=order['pair_agree'], known=bool(order['known_in_obs']), labels=len(shelf['labels']),
                cross=sorted(t for t, b in shelf['books'].items() if b['cls'] == '타서가'))


def direct_location_books(obs, cx, gt):
    located = set()
    for text, rows in obs.items():
        if text not in gt:
            continue
        for k, x, y in rows:
            if cx.li.place(int(k), (float(x), float(y)), text)[0] == '맞음':
                located.add(text)
                break
    return located


def main():
    sys.path.insert(0, str(HERE))
    import e13_report as E13
    import e14_live as E14L
    import e15e_async_k2_report as E15R

    live = JL(OUT / 'live_runs.jsonl')
    records = [r for r in live if str(r['cfg']).startswith('e17b_')]
    by_cfg = {}
    for cfg in EXPECTED_ORDER:
        valid = [r for r in records if r['cfg'] == cfg and r['status'] == 'ok']
        assert valid, f'missing valid run {cfg}'
        by_cfg[cfg] = valid[-1]
    order_rows = JL(OUT / '17b_order.jsonl')
    measured_order = list(dict.fromkeys(r['cfg'] for r in order_rows))
    order_ok = measured_order == EXPECTED_ORDER

    fixed = ROOT / 'results/exp/e15e_a1/rep1-20261219-185238'
    base = ROOT / 'results/exp/e15_base/rep1-20261218-183612'
    fixed_obs, fixed_dups = E15R.obs_map(fixed / 'obs.json')
    fixed_first = first_frames(fixed_obs)
    base_texts = {c['text'] for c in J(base / 'codes.json')}
    source, offline = J(E15R.E14), J(E15R.OFF)
    offline_texts = E15R.offline_frame_texts(offline)
    verdict_path = E14L.VERD14D if E14L.VERD14D.exists() else E14L.VERD14C
    verdicts = J(verdict_path)
    cx = E13.Ctx()
    fixed_raw_obs = J(fixed / 'obs.json')
    fixed_loc = direct_location_books(fixed_raw_obs, cx, E13.GT)
    rows = {}
    for cfg in EXPECTED_ORDER:
        rec = by_cfg[cfg]
        d = ROOT / 'results/exp' / cfg / rec['dir']
        summary, config = J(d / 'summary.json'), J(d / 'config.json')
        backend = cfg[-1]
        expected_spec = BASE_SPEC + (f';e17={backend}' if backend in ('G', 'C') else '')
        config_ok = (config['nd'] == expected_spec and config['workers'] == 3 and config['queue'] == 4
                     and config['qpolicy'] == 'drop_oldest' and config['fps'] == 30 and config['motion'] == 'post'
                     and config['dump_obs'] and config['e15'] and config['e17']
                     and bool(config.get('e17_immediate_merge')) == (backend == 'M'))
        s = summary['fb_async']
        merge = summary['fb_merge']
        selection = E15R.exact_selection(d, source)
        fallback = E15R.exact_fallback(d, source)
        actual_sel = norm_sel(d / 'fb_sel.jsonl')
        fixed_sel = norm_sel(fixed / 'fb_sel.jsonl')
        missing_selections = sorted(set(fixed_sel) - set(actual_sel))
        undecoded_frames, input_qwait_max_ms = frame_queue_diagnostics(d / 'frames.csv')
        requests_equal = norm_req(d / 'fb_async.jsonl') == norm_req(fixed / 'fb_async.jsonl')
        request_rows = JL(d / 'fb_async.jsonl')
        request_audit = merge.get('request_audit') or {}
        request_ok = (s['requests'] == s['completed'] == s['merged'] == len(request_rows) == 8608
                      and s['dropped'] == s['errors'] == 0 and s['latency_p95_ms'] <= 500
                      and merge['unresolved_frames'] == 0 and len(JL(d / 'fb_merge.jsonl')) == N
                      and request_audit.get('passed') is True)
        actual_obs, obs_dups = E15R.obs_map(d / 'obs.json')
        actual_first = first_frames(actual_obs)
        saved_codes = {c['text']: int(c['first_frame']) for c in J(d / 'codes.json') if '128' in c['format']}
        saved_first_mismatches = [(t, saved_codes.get(t), actual_first.get(t)) for t in sorted(set(saved_codes) | set(actual_first))
                                  if saved_codes.get(t) != actual_first.get(t)]
        actual_texts = frame_texts(actual_obs)
        frame_text_equal = all(actual_texts.get(k, set()) == offline_texts[k] for k in range(N))
        motion_equal = (d / 'motion.csv').read_bytes() == (fixed / 'motion.csv').read_bytes()
        post = posthoc(d, cfg)
        res, _ = E14L.fb_res(d, E14L.ZR2)
        ev = E13.evaluate_arm('Zrrandf_2', res, dict(texts=sorted(base_texts)), cx,
                               {'Zrrandf_2': verdicts.get('Zrrandf_2', {})})
        texts = {c['text'] for c in J(d / 'codes.json')}
        located = direct_location_books(J(d / 'obs.json'), cx, E13.GT)
        tr = ev['tr']
        criteria = dict(config=config_ok, full_frames=summary['processed'] == N,
                         no_drops=summary['dropped'] == summary['job_drop'] == 0,
                         real_time=summary['lag_p95_ms'] <= 80 and round(summary['proc_fps']) == 30,
                         requests=request_ok, selection=len(actual_sel) == 8608 and actual_sel == fixed_sel and selection['exact'],
                         fallback_outputs=fallback['rows'] == fallback['expected'] == 212 and fallback['exact'],
                         final_observations=len(actual_obs) == 8171 and not obs_dups and actual_obs == fixed_obs and not fixed_dups,
                         frame_texts=frame_text_equal, first_frames=actual_first == fixed_first,
                         motion=motion_equal, books=len(texts & E13.GT) == 289,
                         located_books=len(located) == 283 and located == fixed_loc,
                         position=post['pair'] >= .995 and post['known'] and post['labels'] == 12 and not post['cross'],
                         safety=not ev['lost'] and not ev['new_unl'] and not tr['wrong'] and not tr['pend']
                                and not tr['unk'] and not tr['lab_err'] and tr['cap_ok'])
        expected_files = ('summary.json', 'config.json', 'frames.csv', 'codes.json', 'obs.json', 'motion.csv',
                          'fb_stats.json', 'fb_sel.jsonl', 'fb_obs.jsonl', 'fb_merge.jsonl', 'fb_async.jsonl',
                          'e15_proc.json', 'e17_cpu.json')
        instrumentation = all((d / f).exists() for f in expected_files) and rec['avail_mb'] >= 2800
        rows[cfg] = dict(cfg=cfg, group=int(cfg.split('_')[1]), backend=backend, dir=d.name, path=str(d),
                         pos=rec['pos'], avail_mb=rec['avail_mb'], status=rec['status'],
                         p95=summary['lag_p95_ms'], p99=summary['lag_p99_ms'], fps=summary['proc_fps'],
                         processed=summary['processed'], dropped=summary['dropped'], job_drop=summary['job_drop'],
                         request_p95=s['latency_p95_ms'], final_p95=merge['frame_final_latency_p95_ms'],
                         U=J(d / 'e17_cpu.json')['cpu_s_per_video_s'], power_w=summary['power_mean_w'],
                         total_books=len(texts & E13.GT), located_books=len(located), located_texts=sorted(located),
                         selections=len(actual_sel), fallback_outputs=fallback['rows'], observations=len(actual_obs),
                         unresolved=merge['unresolved_frames'], request_audit=request_audit,
                         queue_wait_p95_ms=float(__import__('numpy').percentile([r['queue_wait_ms'] for r in request_rows], 95)),
                         merge_p95_ms=float(__import__('numpy').percentile([r['merge_ms'] for r in request_rows], 95)),
                         first_frame_mismatches=saved_first_mismatches[:30], posthoc=post,
                         missing_selections=missing_selections, undecoded_frames=undecoded_frames,
                         input_qmax=summary['qmax'], input_queue_limit=config['queue'],
                         input_qwait_max_ms=input_qwait_max_ms,
                         safety=dict(lost=ev['lost'], new_unlisted=ev['new_unl'], wrong=len(tr['wrong']), pending=len(tr['pend']),
                                     unknown=len(tr['unk']), label_errors=len(tr['lab_err']), cap_ok=tr['cap_ok']),
                         instrumentation=instrumentation, criteria=criteria, qualifies=all(criteria.values()) and instrumentation,
                         comparison_complete=instrumentation and criteria['requests'] and criteria['selection']
                                             and criteria['fallback_outputs'] and criteria['final_observations']
                                             and criteria['frame_texts'] and criteria['first_frames']
                                             and criteria['motion'] and criteria['no_drops'])

    pairs = []
    for g in range(1, 5):
        a = rows[f'e17b_{g}_A']
        for backend in ('G', 'M', 'C'):
            b = rows[f'e17b_{g}_{backend}']
            complete = a['comparison_complete'] and b['comparison_complete']
            pairs.append(dict(group=g, candidate=backend, A=a['cfg'], X=b['cfg'], complete=complete,
                              p95_delta=b['p95'] - a['p95'], final_delta=b['final_p95'] - a['final_p95'],
                              U_delta=b['U'] - a['U'], U_reduction_pct=(a['U'] - b['U']) / a['U'] * 100,
                              request_delta=b['request_p95'] - a['request_p95']))
    def effect(backend):
        ps = [p for p in pairs if p['candidate'] == backend]
        complete = len(ps) == 4 and all(p['complete'] for p in ps)
        mean_p95 = sum(p['p95_delta'] for p in ps) / 4 if complete else None
        mean_final = sum(p['final_delta'] for p in ps) / 4 if complete else None
        mean_u_reduction = sum(p['U_reduction_pct'] for p in ps) / 4 if complete else None
        mean_u_change_pct = sum((p['U_delta'] / rows[p['A']]['U'] * 100) for p in ps) / 4 if complete else None
        if backend in ('G', 'C'):
            passed = complete and all(p['U_delta'] < 0 for p in ps) and mean_u_reduction >= 5 and mean_p95 <= 2 and mean_final <= 2
        else:
            passed = complete and all(p['final_delta'] < 0 for p in ps) and mean_final <= -5 and mean_p95 <= 2 and mean_u_change_pct <= 2
        return dict(candidate=backend, complete_pairs=sum(p['complete'] for p in ps), mean_p95_delta=mean_p95,
                    mean_final_delta=mean_final, mean_U_reduction_pct=mean_u_reduction,
                    mean_U_change_pct=mean_u_change_pct, passed=passed)
    effects = {c: effect(c) for c in ('G', 'C', 'M')}
    baseline_comparison_ready = all(rows[f'e17b_{g}_A']['comparison_complete'] for g in range(1, 5))
    if not order_ok or not baseline_comparison_ready:
        cpu_pick, P, decision = None, None, 'hold'
    elif effects['G']['passed'] and effects['C']['passed']:
        # G/C direct comparisons are between matching group runs, independent of A pairing.
        gc = []
        for g in range(1, 5):
            gr, cr = rows[f'e17b_{g}_G'], rows[f'e17b_{g}_C']
            gc.append(dict(complete=gr['comparison_complete'] and cr['comparison_complete'],
                           U_delta=gr['U'] - cr['U'], p95_delta=gr['p95'] - cr['p95'], final_delta=gr['final_p95'] - cr['final_p95'],
                           U_reduction_pct=(cr['U'] - gr['U']) / cr['U'] * 100))
        gc_mean_u = sum(x['U_reduction_pct'] for x in gc) / 4
        gc_mean_p95 = sum(x['p95_delta'] for x in gc) / 4
        gc_mean_final = sum(x['final_delta'] for x in gc) / 4
        choose_g = all(x['complete'] for x in gc) and all(x['U_delta'] < 0 for x in gc) and gc_mean_u >= 5 and gc_mean_p95 <= 2 and gc_mean_final <= 2
        cpu_pick = 'G' if choose_g else 'C'
    elif effects['G']['passed']:
        cpu_pick = 'G'
    elif effects['C']['passed']:
        cpu_pick = 'C'
    else:
        cpu_pick = 'A'
    if baseline_comparison_ready and order_ok:
        P = cpu_pick + ('+M' if effects['M']['passed'] else '')
        decision = 'selected'
    report = dict(status='analysis_complete', decision=decision,
                  hold_reason=('A comparison is incomplete in at least one group; 17c/17d selection is held.'
                               if decision == 'hold' else None),
                  order=measured_order, order_ok=order_ok, baseline_comparison_ready=baseline_comparison_ready, runs=rows, pairs=pairs,
                  effects=effects, cpu_pick=cpu_pick, P=P,
                  fixed_reference=dict(path=str(fixed), observations=len(fixed_obs), first_frames=len(fixed_first),
                                       duplicate_obs=fixed_dups, located_books=len(fixed_loc)),
                  full_output_identity=J(OUT / 'identity/full/full_output_identity.json'),
                  readiness=J(OUT / 'm_smoke_check.json'))
    (OUT / '17b_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')

    lines = ['# E17b full-video comparison', '',
             '- Fixed E15e A comparison covers selected ROIs, completed fallback requests and outputs, per-frame strings, final centers, computed first frames, and motion. Final located-book count is recalculated directly from every final observation with `LocIndex.place`.',
             f'- Execution order matches plan: **{order_ok}**; four runs per configuration. Each valid run passed the step0 contamination gate.', '',
             '| group | config | basic P95 | P99 | FPS | U CPU/video s | final P95 | request P95 | books | located | job drop | audit | qualifies |',
             '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|']
    for g in range(1, 5):
        for backend in GROUPS[g]:
            r = rows[f'e17b_{g}_{backend}']
            lines.append(f'| {g} | {backend} | {r["p95"]:.2f} | {r["p99"]:.2f} | {r["fps"]:.2f} | {r["U"]:.3f} | {r["final_p95"]:.2f} | {r["request_p95"]:.2f} | {r["total_books"]} | {r["located_books"]} | {r["job_drop"]} | {r["request_audit"].get("passed", False)} | {r["qualifies"]} |')
    lines += ['', '## Paired effects', '', '| X vs A | complete pairs | mean basic P95 Δ | mean final P95 Δ | mean U reduction | 17b rule |', '|---|---:|---:|---:|---:|:---:|']
    for backend, e in effects.items():
        show = lambda value, suffix: '—' if value is None else f'{value:+.2f}{suffix}'
        lines.append(f'| {backend} | {e["complete_pairs"]}/4 | {show(e["mean_p95_delta"], " ms")} | {show(e["mean_final_delta"], " ms")} | {show(e["mean_U_reduction_pct"], "%")} | {e["passed"]} |')
    if decision == 'hold':
        a2 = rows['e17b_2_A']
        lines += [
            '**17c/17d decision: HOLD.** A group 2 has a recorded job drop, so the required four-pair relative-effect decision and configuration selection are unavailable. No fallback `P=A` is assigned.', '',
            f'- 2_A: job_drop={a2["job_drop"]}, decoded frames={4337 - len(a2["undecoded_frames"])}/4337, input queue high-water={a2["input_qmax"]}/{a2["input_queue_limit"]}, maximum input queue wait={a2["input_qwait_max_ms"]:.2f} ms.',
            f'- Undecoded frame indices: {a2["undecoded_frames"]}; missing fixed selections: {a2["missing_selections"]}.',
            f'- M passes its four standalone run gates: {all(rows[f"e17b_{g}_M"]["qualifies"] for g in range(1, 5))}. Its A-relative improvement remains unproven because group 2 is not a valid pair.', '',
            'No 17c/17d run is started. Existing data is retained; no remeasurement is made.', '',
            'Detailed per-run checks, output mismatches, safety counts, queue timing, and pair deltas are in `17b_report.json`.'
        ]
    else:
        lines += ['', f'**17c starting configuration from 17b rule: {P}.**', '',
                  'If any paired group is incomplete, its relative effect is not established. A valid run that failed a limit remains in the report and is not retried.', '',
                  'Detailed per-run checks, output mismatches, safety counts, queue timing, and pair deltas are in `17b_report.json`.']
    (OUT / '17b_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(dict(order_ok=order_ok, baseline_comparison_ready=baseline_comparison_ready,
                          qualifies={c: all(rows[f'e17b_{g}_{c}']['qualifies'] for g in range(1, 5)) for c in ('A', 'G', 'M', 'C')},
                          effects=effects, decision=decision, cpu_pick=cpu_pick, P=P), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
