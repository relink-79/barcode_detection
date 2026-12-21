#!/usr/bin/env python3
"""E20 per-run, per-shelf, and optional paired-cost analysis."""
import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results/e20'
BASE = ROOT / 'results/exp/e15_base/rep1-20261218-183612'
E16 = ROOT / 'results/e16/16a/offset_0'
E19 = ROOT / 'results/e19/reference'
N = 4337
FPS = 30
sys.path.insert(0, str(HERE))


def J(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def JL(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s]


def CSV(path):
    import csv
    with Path(path).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def pct(values, q):
    import numpy as np
    return float(np.percentile(values, q)) if values else None


def fmt(value, digits=2):
    return '—' if value is None else f'{value:.{digits}f}' if isinstance(value, float) else str(value)


def map_obs(path):
    out, duplicates = {}, 0
    for text, rows in J(path).items():
        for k, x, y in rows:
            key = (int(k), str(text))
            duplicates += key in out
            out[key] = (round(float(x), 1), round(float(y), 1))
    return out, duplicates


def first_by_obs(obs):
    first = {}
    for k, text in obs:
        first[text] = min(first.get(text, k), k)
    return first


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    bb = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / (aa+bb-inter) if aa+bb > inter else 0.0


def compare_boxes(actual, cached, min_iou=0.5):
    used, pairs = set(), []
    for i, a in enumerate(actual):
        choices = [(box_iou(a, b), j) for j, b in enumerate(cached) if j not in used]
        if choices:
            overlap, j = max(choices)
            if overlap < min_iou:
                continue
            used.add(j)
            pairs.append(dict(actual=i, cached=j, iou=overlap))
    return pairs


def posthoc(cfg, run_dir, obs_path):
    post = OUT / 'posthoc' / cfg
    post.mkdir(parents=True, exist_ok=True)
    files = dict(nd=post/'nd_obs.json', order=post/'order.json', shelf=post/'shelf.json')
    if all(p.exists() for p in (files['order'], files['shelf'])):
        return {k: v.relative_to(ROOT).as_posix() for k,v in files.items()}
    commands = [
        [sys.executable, '-I', str(HERE/'nd_order.py'), '--obs', str(obs_path), '--motion', str(run_dir/'motion.csv'), '--out', str(post/'nd')],
        [sys.executable, '-I', str(HERE/'order_eval.py'), '--codes', str(post/'nd_codes.json'), '--out', str(post/'order.json')],
        [sys.executable, '-I', str(HERE/'shelf_assign.py'), '--obs', str(post/'nd_obs.json'), '--out', str(post/'shelf.json')],
    ]
    for i, cmd in enumerate(commands, 1):
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        (post/f'command_{i}.log').write_text(p.stdout+p.stderr, encoding='utf-8')
        if p.returncode:
            raise RuntimeError(f'{cfg}: posthoc command {i} failed: {p.stderr[-1000:]}')
    return {k: v.relative_to(ROOT).as_posix() for k,v in files.items()}


def inventory_metrics_for(rows):
    results = {}
    for cfg, row in rows.items():
        shelf_path = ROOT/row['posthoc']['shelf']
        p = subprocess.run([sys.executable, '-I', str(HERE/'inventory_metrics.py'), str(shelf_path)],
                           cwd=ROOT, capture_output=True, text=True)
        if p.returncode:
            results[cfg] = dict(status='not_scored', reason=(p.stderr or p.stdout).strip()[-1000:])
        else:
            output = json.loads(p.stdout)
            results[cfg] = next(iter(output['runs'].values()))
    return results


def safety_eval(run_dir, final_obs_path, candidate_rows):
    import e13_report as E13
    import e19_reference as E19
    cx = E13.Ctx()
    base_codes = J(BASE/'codes.json')
    base_texts = {c['text'] for c in base_codes}
    outs = [dict(k=int(c['k']), text=c['text'], c=c.get('c'), roi=c.get('roi', c.get('box'))) for c in candidate_rows]
    E13.classify(outs, cx)
    current_units = E13.make_units(outs, cx)
    source_units = {}
    for n in (1, 2, 4):
        src = J(ROOT/f'results/e14/offline/Zrrandf_{n}.json')
        src_outs = [dict(k=int(o['k']), text=o['text'], c=o.get('c'), roi=o['roi']) for o in src['fb_log']]
        E13.classify(src_outs, cx)
        source_units[f'Zrrandf_{n}'] = E13.make_units(src_outs, cx)
    evidence = J(ROOT/'results/e14/eye_evidence.json')
    verdicts = J(ROOT/'results/e14/eye_verdicts.json')
    reused, unresolved = E19.unit_reuse(current_units, source_units, evidence, verdicts, cx)
    final_obs, dup = map_obs(final_obs_path)
    texts = sorted({text for _, text in final_obs})
    arm = 'E20_'+run_dir.parent.name
    ev = E13.evaluate_arm(arm, dict(fb_log=outs, texts=texts), dict(texts=sorted(base_texts)), cx,
                          {arm: {k: dict(v=v['v'], note=v['note']) for k,v in reused.items()}})
    tr = ev['tr']
    return dict(candidate_outputs=len(outs), candidate_units=len(current_units), reused_verdicts=len(reused),
                unresolved_units=len(unresolved), unresolved=[u['key'] for u in unresolved],
                wrong=[u['key'] for u in tr['wrong']], pending=[u['key'] for u in tr['pend']],
                unknown=[u['key'] for u in tr['unk']], label_errors=[u['key'] for u in tr['lab_err']],
                tier2=len(tr['t2']), tier3_sample=len(tr['s3']), cap_ok=tr['cap_ok'],
                lost=ev['lost'], new_unlisted=ev['new_unl'], observation_duplicates=dup)


def analyze_slot(slot, attempt, stage):
    d = ROOT / slot['run_dir']
    summary = J(d/'summary.json')
    cfg, mode, offset = slot['cfg'], slot['mode'], int(slot.get('offset', 0))
    if mode == 'C':
        import e18_analyze as E18
        import e19_analyze as E19A
        base_obs_path = d/'obs.json'
        final_obs_path = d/'obs.json'
        base_obs, final_obs = map_obs(base_obs_path)[0], map_obs(final_obs_path)[0]
        e20_summary = None
        aux = []
        expected = 8608
        selected = JL(d/'fb_sel.jsonl')
        async_rows, merge_rows = JL(d/'fb_async.jsonl'), JL(d/'fb_merge.jsonl')
        workers = {int(r['k']) for r in CSV(d/'e15_workers.csv')}
        reference = J(E19/'reference_R.json')
        expected_sel = reference['selection']
        expected_sel = [dict(k=int(r['k']), seq=int(r['pick']), box=list(map(int, r['box']))) for r in expected_sel]
        selection = E18.selection_audit(expected_sel, selected)
        ordered_selection = all(int(r.get('pick', -1)) == int(r.get('seq', -2)) and int(r.get('job', -1)) == 0 for r in selected)
        expected_roi = {(int(r['k']), int(r['pick'])): tuple(map(int, r['box'])) for r in reference['selection']}
        completion = E18.completion_audit(expected_roi, async_rows, merge_rows, workers)
        async_summary, merge_summary = summary.get('fb_async') or {}, summary.get('fb_merge') or {}
        fallback_rows = JL(d/'fb_obs.jsonl')
        fallback_exact = (E19A.actual_output_map(fallback_rows) == E19A.ref_output_map(reference['fallback'])
                          and len(fallback_rows) == reference['fallback_outputs'])
        fallback_arm_exact = all(r.get('arm') == 'zrrandf_2' for r in fallback_rows)
        fb_stats = J(d/'fb_stats.json')
        fb_stats_exact = (fb_stats.get('fb') == 'zr' and fb_stats.get('fbk') == 2
                          and fb_stats.get('fbsel') == 'randf' and fb_stats.get('tries') == expected
                          and fb_stats.get('accepted') == reference['fallback_outputs']
                          and fb_stats.get('fb_async_done') == expected
                          and fb_stats.get('fb_async_errors') == fb_stats.get('fb_drop') == 0
                          and fb_stats.get('fb_async_qmax', 99) <= 16)
        request_exact = (selection['exact'] and ordered_selection and len(selected) == expected
                         and completion['request_count'] == expected and not completion['request_missing_or_failed']
                         and completion['error_rows'] == completion['dropped_rows'] == 0
                         and len(async_rows) == expected
                         and async_summary.get('requests') == async_summary.get('completed') == async_summary.get('merged') == expected
                         and async_summary.get('dropped') == async_summary.get('errors') == 0
                         and merge_summary.get('unresolved_frames') == 0
                         and (merge_summary.get('request_audit') or {}).get('passed') is True
                         and summary.get('e20', {}).get('error_count') == 0)
        completed_lat = [(r['merged']-r['tcap'])*1000 for r in async_rows if r.get('merged') is not None and not r.get('dropped') and r.get('error') is None]
        final_lat = [(r['final']-r['tcap'])*1000 for r in merge_rows if r.get('final') is not None]
        aux_audit = dict(expected=expected, selected=len(selected), selected_exact=selection['exact'] and ordered_selection,
                         requests_completed=len(completed_lat), requests_exact=request_exact,
                         fallback_outputs=len(fallback_rows), fallback_exact=fallback_exact and fallback_arm_exact,
                         fallback_stats_exact=fb_stats_exact,
                         request_p95_ms=completion['request_p95_ms'], request_max_ms=completion['request_max_ms'],
                         final_frames=len(final_lat), final_p95_ms=pct(final_lat,95), final_max_ms=max(final_lat,default=None),
                         unresolved=merge_summary.get('unresolved_frames'),
                         request_missing_or_failed=completion['request_missing_or_failed'])
        output_errors = [] if request_exact and fallback_exact and fallback_arm_exact and fb_stats_exact else ['E19 R fallback selection/completion mismatch']
        process_cpu = J(d/'e20_cpu.json')['cpu_s_per_video_s']
        realtime = (summary['processed']==N and summary['dropped']==0 and summary['job_drop']==0
                    and round(summary['proc_fps'])==FPS and summary['lag_p95_ms']<=80
                    and request_exact and len(final_lat)==N
                    and aux_audit['request_p95_ms'] is not None and aux_audit['request_p95_ms']<=500)
    else:
        base_obs_path, final_obs_path = d/'base_obs.json', d/'e20_final_obs.json'
        base_obs, _ = map_obs(base_obs_path)
        final_obs, final_dup = map_obs(final_obs_path)
        aux_rows = JL(d/'e20_aux.jsonl')
        e20_summary = J(d/'e20_aux_summary.json')
        aux = aux_rows
        expected = 0 if mode == 'base' else len(range(offset, N, 5))
        actual_keys = [int(r['k']) for r in aux_rows]
        completed = [r for r in aux_rows if r.get('completed') is True]
        latency_key = 'det_latency_ms' if mode == 'det' else 'latency_ms'
        latencies = [float(r[latency_key]) for r in completed if r.get(latency_key) is not None]
        aux_audit = dict(expected=expected, rows=len(aux_rows), unique_keys=len(set(actual_keys)),
                         exact_keys=(mode == 'base' or set(actual_keys)==set(range(offset,N,5))),
                         completed=len(completed), failed=len(aux_rows)-len(completed),
                         statuses=dict(Counter(r['status'] for r in aux_rows)),
                         p95_ms=pct(latencies,95), p99_ms=pct(latencies,99), max_ms=max(latencies,default=None),
                         queue_max=[e20_summary.get('detector_queue_max',0),e20_summary.get('decoder_queue_max',0)])
        output_errors = [] if (mode=='base' or (aux_audit['rows']==expected and aux_audit['exact_keys'] and aux_audit['unique_keys']==expected
                          and aux_audit['completed']==expected and aux_audit['failed']==0
                          and e20_summary.get('error_count')==0
                          and all(r['status']=='completed' for r in aux_rows))) else ['E20 sidecar keys/completion incomplete']
        process_cpu = J(d/'e20_cpu.json')['cpu_s_per_video_s']
        realtime = (summary['processed']==N and summary['dropped']==0 and summary['job_drop']==0
                    and round(summary['proc_fps'])==FPS and summary['lag_p95_ms']<=80
                    and not output_errors and (mode=='base' or (aux_audit['p95_ms'] is not None and aux_audit['p95_ms']<=500)))
        aux = aux_rows

    fixed_obs_path = E19/'R/obs.json' if mode == 'C' else BASE/'obs.json'
    fixed_motion_path = E19/'R/motion.csv' if mode == 'C' else BASE/'motion.csv'
    fixed_obs, fixed_dups = map_obs(fixed_obs_path)
    fixed_motion = (d/'motion.csv').read_bytes() == fixed_motion_path.read_bytes()
    base_obs_exact = base_obs == fixed_obs and not fixed_dups
    obs_duplicates = map_obs(final_obs_path)[1]
    frame_rows = CSV(d/'frames.csv')
    frame_keys = [int(r['k']) for r in frame_rows]
    frames_exact = len(frame_rows) == N and set(frame_keys) == set(range(N))
    frames = JL(d/'e20_base.jsonl')
    base_rows_exact = (len(frames)==N and {int(r['k']) for r in frames}==set(range(N))
                       and all(r.get('base_record') is not None for r in frames))
    post_files = posthoc(cfg,d,final_obs_path)
    order_data, shelf = J(ROOT/post_files['order']), J(ROOT/post_files['shelf'])
    import e13_report as E13
    cx = E13.Ctx()
    located = {text for (k, text), center in final_obs.items()
               if text in E13.GT and cx.li.place(k, center, text)[0] == '맞음'}
    books = dict(total=len({text for _, text in final_obs} & E13.GT), labels=len(shelf['labels']),
                 located=len(located),
                 other_shelf=sum(1 for v in shelf['books'].values() if v['cls']=='타서가'),
                 unlisted=sum(1 for v in shelf['books'].values() if v['cls']=='미등록'),
                 pair_agree=order_data['pair_agree'], known_0372674=bool(order_data['known_in_obs']))
    safety = None
    if mode in ('assist','C'):
        candidate_rows = []
        if mode == 'assist':
            for r in JL(d/'e20_merge.jsonl'):
                for c in r['candidates']:
                    candidate_rows.append(dict(k=r['k'],text=c['text'],c=c['c'],box=c['box'],roi=c.get('roi',c['box'])))
        else:
            candidate_rows = [dict(k=int(r['k']),text=r['text'],c=r.get('c'),roi=r['roi']) for r in JL(d/'fb_obs.jsonl')]
        safety = safety_eval(d,final_obs_path,candidate_rows)
    wall_cpu = process_cpu
    return dict(cfg=cfg,mode=mode,offset=offset,run_dir=slot['run_dir'],attempt=slot['attempt'],status=attempt['status'],
                avail_mb=slot['avail_mb'],basic=dict(p95_ms=summary['lag_p95_ms'],p99_ms=summary['lag_p99_ms'],
                    max_ms=max((float(r['lag']) for r in CSV(d/'frames.csv')),default=None),
                    fps=summary['proc_fps'],processed=summary['processed'],dropped=summary['dropped'],job_drop=summary['job_drop']),
                basic_obs_exact=base_obs_exact,motion_exact=fixed_motion,base_rows_exact=base_rows_exact,
                final_obs_count=sum(len(v) for v in J(final_obs_path).values()),final_obs_duplicates=obs_duplicates,
                frame_rows_exact=frames_exact,
                realtime=(realtime and frames_exact and base_obs_exact and fixed_motion and base_rows_exact),output_errors=output_errors,aux=aux_audit, U=wall_cpu,
                power_mean_w=summary['power_mean_w'],power_max_w=summary['power_max_w'],ram_peak_mb=summary['ram_peak_mb'],
                tj_max=summary['tj_max'],oc_events=summary['oc_events'],books=books,safety=safety,posthoc=post_files)


def analyze(stage):
    slots, attempts = JL(OUT/'slots.jsonl'), JL(OUT/'attempts.jsonl')
    by_dir = {a['run_dir']:a for a in attempts}
    assert len(slots) == (3 if stage=='20a' else 13)
    rows = {}
    for s in slots:
        assert s['run_dir'] not in rows
        rows[s['cfg']] = analyze_slot(s,by_dir[s['run_dir']],stage)
    inventory = inventory_metrics_for(rows)
    (OUT/'inventory_metrics.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    if stage=='20a':
        B,D,G=(rows[k] for k in ('e20_20a_B','e20_20a_D0','e20_20a_G0'))
        b_ok = B['realtime'] and B['basic_obs_exact'] and B['motion_exact'] and B['base_rows_exact']
        d_ok = D['realtime'] and D['basic_obs_exact'] and D['motion_exact'] and D['base_rows_exact']
        g_ok = G['realtime'] and G['basic_obs_exact'] and G['motion_exact'] and G['base_rows_exact']
        g0_e16 = compare_g0(G['run_dir'])
        report = dict(stage='20a', status='complete', order=[s['cfg'] for s in slots], rows=rows,
                      baseline_B_qualified=b_ok, D0_realtime=d_ok, G0_realtime=g_ok,
                      proceed_20b=bool(b_ok and g_ok), stop_reason=None if b_ok and g_ok else ('B 부적합' if not b_ok else 'G0 실시간 관문 실패'),
                      G0_vs_E16_offset0=g0_e16, inventory_metrics=inventory)
    else:
        report = analyze_pairs(slots,rows,inventory)
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    write_md(report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('rows','inventory_metrics','G0_vs_E16_offset0')},ensure_ascii=False,indent=1))
    return report


def analyze_baseline():
    slots, attempts = JL(OUT/'slots.jsonl'), JL(OUT/'attempts.jsonl')
    assert len(slots) == 1 and slots[0]['cfg'] == 'e20_20a_B'
    attempt = next(a for a in attempts if a['run_dir'] == slots[0]['run_dir'])
    row = analyze_slot(slots[0], attempt, '20a')
    inventory = inventory_metrics_for({'e20_20a_B': row})
    report = dict(status='complete', baseline_B_qualified=row['realtime'], row=row, inventory_metrics=inventory)
    (OUT/'baseline_gate.json').write_text(json.dumps(report, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
    print(json.dumps(dict(status=report['status'], baseline_B_qualified=report['baseline_B_qualified']), ensure_ascii=False))
    return report


def compare_g0(run_dir):
    d=ROOT/run_dir
    actual_aux=JL(d/'e20_aux.jsonl')
    cached={}
    with (ROOT/'results/slot_cache/camera-20261126-204150-617198/frames.jsonl').open(encoding='utf-8') as f:
        for k,line in enumerate(f):
            if k%5==0:
                row=json.loads(line); cached[k]=[list(map(float,b['b'])) for b in row['boxes']]
    box_count=box_matched=0; ious=[]
    for row in actual_aux:
        boxes=row.get('detection_boxes',[]); pairs=compare_boxes(boxes,cached.get(int(row['k']),[]))
        box_count+=len(boxes); box_matched+=len(pairs); ious.extend(x['iou'] for x in pairs)
    e16_aux=J(E16/'aux_merged.json')
    actual_merge=JL(d/'e20_merge.jsonl')
    actual_by={}
    for r in actual_merge:
        actual_by[int(r['k'])]=sorted((x['text'],round(x['c'][0],1),round(x['c'][1],1)) for x in r['accepted'])
    expected_by={}
    for x in e16_aux:
        expected_by.setdefault(int(x['k']),[]).append((x['text'],round(x['c'][0],1),round(x['c'][1],1)))
    final_obs,_=map_obs(d/'e20_final_obs.json'); expected_obs,_=map_obs(E16/'obs.json')
    differences=sorted(set(final_obs.items()) ^ set(expected_obs.items()))
    return dict(expected_scheduled=868,actual_scheduled=len(actual_aux),box_match_iou_min=0.5,detection_boxes=box_count,
                cache_boxes=sum(len(v) for v in cached.values()),box_matches=box_matched,
                box_iou_p50=pct(ious,50),box_iou_p95=pct(ious,95),
                merged_frames=len(actual_by),decoded_output_frames=sum(bool(v) for v in actual_by.values()),
                exact_accepted_frame_signatures=sum(actual_by.get(k,[])==sorted(v) for k,v in expected_by.items()),
                differing_accepted_frames=sorted(k for k in set(actual_by)|set(expected_by) if actual_by.get(k,[])!=sorted(expected_by.get(k,[]))),
                final_observation_differences_vs_E16=len(differences),final_difference_examples=[(k,t) for (k,t),_ in differences[:30]])


def analyze_pairs(slots,rows,inventory):
    pairs=[('e20_20b_1_C','e20_20b_1_G0'),('e20_20b_2_C','e20_20b_2_G1'),
           ('e20_20b_3_C','e20_20b_3_G2'),('e20_20b_4_C','e20_20b_4_G3'),('e20_20b_5_C','e20_20b_5_G4')]
    pair_rows=[]
    def delta(a,b): return None if a is None or b is None else b-a
    for c,g in pairs:
        cr,gr=rows[c],rows[g]
        c_completion=cr['aux'].get('request_p95_ms')
        g_completion=gr['aux'].get('p95_ms')
        pair_rows.append(dict(C=c,G=g,eligible=cr['realtime'] and gr['realtime'],
            basic_p95_delta_ms=delta(cr['basic']['p95_ms'],gr['basic']['p95_ms']),
            completion_p95_delta_ms=delta(c_completion,g_completion),
            U_delta=delta(cr['U'],gr['U']),U_change_pct=100*(gr['U']/cr['U']-1) if cr['U'] else None,
            power_delta_w=delta(cr['power_mean_w'],gr['power_mean_w']),
            ram_delta_mb=delta(cr['ram_peak_mb'],gr['ram_peak_mb'])))
    valid=all(x['eligible'] for x in pair_rows)
    means={k:(sum(x[k] for x in pair_rows)/5 if valid and all(x[k] is not None for x in pair_rows) else None) for k in ('basic_p95_delta_ms','completion_p95_delta_ms','U_delta','U_change_pct','power_delta_w','ram_delta_mb')}
    return dict(stage='20b',status='complete',order=[s['cfg'] for s in slots],rows=rows,pairs=pair_rows,
                both_5_of_5_realtime=valid,paired_means=means,relative_performance_reported=valid,
                decision='diagnostic_only',inventory_metrics=inventory)


def write_md(report):
    lines=[f'# E20 {report["stage"]} 진단','',
           f'- 실행 순서: {len(report["order"])}/{len(report["order"])} 회; 판정: {report.get("stop_reason",report.get("decision","diagnostic"))}.',
           '- 한 지정 영상의 진단입니다. E16 실패와 E17c/d 보류는 유지하며 운영 설정은 바꾸지 않습니다.','',
           '| 구성 | 처리/입력 | 기본 P95 ms | 기본 FPS | 보조 완료/예정 | 보조 P95 ms | U CPU초/영상초 | W | RAM MiB | 실시간 | 책/위치 | 순서 | 타서가 | 안전 미결 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|']
    for cfg in report['order']:
        r=report['rows'][cfg]
        aux=f"{r['aux'].get('completed',r['aux'].get('requests_completed',0))}/{r['aux'].get('expected',0)}"
        p95=r['aux'].get('p95_ms',r['aux'].get('request_p95_ms'))
        safety=r.get('safety')
        pend='—' if safety is None else len(safety['pending'])+len(safety['unresolved'])
        lines.append(f"| {cfg} | {r['basic']['processed']}/{N} | {fmt(r['basic']['p95_ms'])} | {fmt(r['basic']['fps'])} | {aux} | {fmt(p95)} | {fmt(r['U'],3)} | {fmt(r['power_mean_w'])} | {fmt(r['ram_peak_mb'],0)} | {r['realtime']} | {r['books']['total']}/{r['books']['located']} | {fmt(r['books']['pair_agree']*100,3)}% | {r['books']['other_shelf']} | {pend} |")
    if report['stage']=='20a':
        lines += ['', '## 20a 관문','',f"- B 적합: {report['baseline_B_qualified']}; D0 실시간: {report['D0_realtime']}; G0 실시간: {report['G0_realtime']}; 20b 진행: {report['proceed_20b']}.",
                  '- G0 대 E16 offset 0의 박스·해독·병합·최종 관측 차이는 `report.json`의 `G0_vs_E16_offset0`에 있습니다.',
                  '- 인식 안전 결과는 별도 진단이며, 미결이 남으면 비용 진단만 결론 냅니다.']
    else:
        lines += ['', '## 쌍별 비용 차이','',f"- 다섯 쌍 모두 양쪽 실시간 기준 통과: {report['both_5_of_5_realtime']}.",
                  '- 상대 평균은 양쪽 모두 5/5일 때만 집계합니다.', '', '| 쌍 | 기본 P95 Δ ms | 완료 P95 Δ ms | U Δ% | 평균 전력 Δ W | RAM Δ MiB | 적합 |', '|---|---:|---:|---:|---:|---:|:---:|']
        for p in report['pairs']:
            lines.append(f"| {p['C']} / {p['G']} | {fmt(p['basic_p95_delta_ms'])} | {fmt(p['completion_p95_delta_ms'])} | {fmt(p['U_change_pct'])} | {fmt(p['power_delta_w'])} | {fmt(p['ram_delta_mb'],0)} | {p['eligible']} |")
        means=report['paired_means']
        lines.append(f"| 평균 | {fmt(means['basic_p95_delta_ms'])} | {fmt(means['completion_p95_delta_ms'])} | {fmt(means['U_change_pct'])} | {fmt(means['power_delta_w'])} | {fmt(means['ram_delta_mb'],0)} | {report['relative_performance_reported']} |")
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def self_check():
    assert [len(range(o,N,5)) for o in range(5)] == [868,868,867,867,867]
    assert len([('e20_20b_1_C','e20_20b_1_G0'),('e20_20b_2_C','e20_20b_2_G1'),
                ('e20_20b_3_C','e20_20b_3_G2'),('e20_20b_4_C','e20_20b_4_G3'),('e20_20b_5_C','e20_20b_5_G4')]) == 5
    assert len(compare_boxes([[0,0,10,10]], [[0,0,10,10]])) == 1
    assert compare_boxes([[0,0,10,10]], [[20,20,30,30]]) == []


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=('B','20a','20b'),default='20a')
    ap.add_argument('--self-check',action='store_true')
    a=ap.parse_args()
    if a.self_check:
        self_check(); print('E20 analysis self-checks passed'); return
    analyze_baseline() if a.stage == 'B' else analyze(a.stage)


if __name__=='__main__':
    main()
