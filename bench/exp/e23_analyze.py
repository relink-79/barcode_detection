#!/usr/bin/env python3
"""Post-run E23 pixel, decoder, merge, and separate safety-set audit."""
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results/e23'
sys.path.insert(0, str(ROOT/'exp'))
sys.path.insert(0, str(OUT))
import cv2
import numpy as np
import numpy as np
import e13_report as E13
import e20_aux as E20
import storage_audit_recheck as RECHECK
import e22_analyze as E22A
from e22_audit import N, expected_keys, completion_audit, final_latencies
from e16a_cache import merge_frame
from nd import NDPipeline

VIDEO = ROOT.parent/'barcode-reader/video/camera-20261126-204150-617198.avi'
EXPECTED_ORDER = [2,4,0,3,1]


def j(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def jl(path): return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
def sig(rows): return Counter((str(x['text']), tuple(float(v) for v in x['c'])) for x in rows)
def digest_frame(frame): return hashlib.sha256(frame.tobytes(order='C')).hexdigest()


def decode_audit(frame, boxes, ndp):
    candidates, details = E20.decode_boxes(frame, boxes, ndp)
    return candidates, details


def analyze_run(slot, expected_books, ctx, e14_evidence, e14_verdicts, video):
    cfg, offset = slot['cfg'], int(slot['offset'])
    run = ROOT/slot['run_dir']
    aux_rows = jl(run/'e21_aux.jsonl')
    merge_rows = jl(run/'e21_merge.jsonl')
    box_rows = jl(run/'e23_boxes.jsonl')
    skip_rows = jl(run/'e23_skips.jsonl')
    sample_rows = jl(run/'e23_decode_samples.jsonl')
    pixel_rows = jl(run/'e23_pixels.jsonl')
    snapshots = jl(run/'e23_snapshots.jsonl')
    aux = {int(x['k']):x for x in aux_rows}
    merges = {int(x['k']):x for x in merge_rows}
    snapshot_by = {int(x['k']):x for x in snapshots}
    pixels = {int(x['k']):x for x in pixel_rows}
    skips_by = defaultdict(list)
    samples_by = defaultdict(list)
    for x in skip_rows: skips_by[int(x['k'])].append(x)
    for x in sample_rows: samples_by[int(x['k'])].append(x)
    needed = sorted(set(pixels) | set(skips_by) | set(samples_by))
    detections = {k:aux[k].get('detection_boxes') or [] for k in aux}
    if any(k not in aux or k not in pixels for k in set(skips_by)|set(samples_by)):
        raise ValueError(f'{cfg}: skip/sample key lacks aux or full-frame hash')
    if len(needed) != len(set(needed)):
        raise ValueError(f'{cfg}: duplicate pixel frame keys')

    replay_decoded = {}
    hash_mismatches = []
    sample_mismatches = []
    video.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if int(video.get(cv2.CAP_PROP_POS_FRAMES)) != 0:
        raise RuntimeError('cannot rewind source video')
    next_needed = set(needed)
    ndp = NDPipeline(E13.SPEC, 1920, 1080)
    frames_seen = 0
    for k in range(4337):
        ok, frame = video.read()
        if not ok or frame is None or frame.shape != (1080,1920,3):
            raise RuntimeError(f'{cfg}: source frame {k} missing or invalid')
        frames_seen += 1
        if k not in next_needed:
            continue
        px = pixels.get(k)
        if px is None:
            hash_mismatches.append(dict(k=k,reason='required_frame_hash_missing'))
        else:
            observed = dict(shape=list(frame.shape),dtype=str(frame.dtype),strides=list(frame.strides),
                            byte_order='BGR row-major C',bytes=int(frame.nbytes),sha256=digest_frame(frame))
            if any(observed.get(key)!=px.get(key) for key in observed):
                hash_mismatches.append(dict(k=k,expected={key:px.get(key) for key in observed},observed=observed))
        req_indices = sorted({int(x['box_index']) for x in skips_by[k]+samples_by[k]})
        boxes = detections[k]
        if any(i < 0 or i >= len(boxes) for i in req_indices):
            raise ValueError(f'{cfg}: audit box index outside saved detector output at {k}')
        actual_boxes = [boxes[i] for i in req_indices]
        candidates, details = decode_audit(frame, actual_boxes, ndp)
        replay_decoded[k] = {bi:detail for bi,detail in zip(req_indices,details)}
        local_candidate_indices = [i for i,d in enumerate(details) if d.get('status')=='candidate']
        cand_by_orig = {}
        for ci, local_i in enumerate(local_candidate_indices):
            original_bi = req_indices[local_i]
            c = dict(candidates[ci]); c.update(k=k,box_index=original_bi)
            cand_by_orig[original_bi] = c
        for saved in samples_by[k]:
            bi = int(saved['box_index']); got = replay_decoded[k][bi]
            want = next((x for x in box_rows if int(x['k'])==k and int(x['box_index'])==bi), None)
            if want is None:
                sample_mismatches.append(dict(k=k,box_index=bi,reason='sample_box_record_missing'))
                continue
            actual_detail = aux[k]['decode_detail'][bi]
            fields = ('source','status','reason','clahe_outputs','zr_outputs','outside_outputs','selected_outputs')
            if any(got.get(f)!=actual_detail.get(f) for f in fields) or any(saved.get(f)!=actual_detail.get(f) for f in fields):
                sample_mismatches.append(dict(k=k,box_index=bi,expected={f:actual_detail.get(f) for f in fields},
                                              observed={f:got.get(f) for f in fields},sample_file={f:saved.get(f) for f in fields}))
            saved_candidates = [{a:b for a,b in c.items() if a!='output_index'} for c in saved.get('candidates',[])]
            observed_candidates = [] if bi not in cand_by_orig else [
                {**cand_by_orig[bi], 'box_index':bi}
            ]
            if len(saved_candidates)!=len(observed_candidates) or any(
                (a.get('text'),a.get('c'),a.get('box'),a.get('source')) !=
                (b.get('text'),b.get('c'),b.get('box'),b.get('source'))
                for a,b in zip(saved_candidates,observed_candidates)):
                sample_mismatches.append(dict(k=k,box_index=bi,reason='sample_candidate_mismatch'))
        for saved in skips_by[k]:
            bi = int(saved['box_index']); got = replay_decoded[k][bi]
            c = cand_by_orig.get(bi)
            if c is not None:
                replay_decoded[k][bi]['restored_candidate'] = c
        next_needed.remove(k)
    if frames_seen != 4337 or next_needed:
        raise RuntimeError(f'{cfg}: video sweep incomplete (frames={frames_seen},pending={sorted(next_needed)[:4]})')

    actual_candidates = []
    for rec in box_rows:
        if rec.get('status')=='candidate':
            actual_candidates.extend(rec.get('candidates') or [])
    actual_candidates = [dict(k=int(c['k']),text=c['text'],c=c['c'],box=c['box'],roi=c.get('roi',c['box']))
                         for c in actual_candidates]
    restored_candidates = list(actual_candidates)
    restored_by_key = defaultdict(list)
    for sk in skip_rows:
        k, bi = int(sk['k']), int(sk['box_index'])
        c = replay_decoded.get(k,{}).get(bi,{}).get('restored_candidate')
        if c is not None:
            restored_by_key[k].append(c)
            restored_candidates.append(dict(k=k,text=c['text'],c=c['c'],box=c['box'],roi=c.get('roi',c['box'])))

    merge_diffs=[]; actual_repro_errors=[]; stats_deltas=[]; total_compared=0
    actual_by_key=defaultdict(list)
    for c in actual_candidates:
        actual_by_key[int(c['k'])].append(c)
    snapshots_base = {k:[(p['text'],p['center']) for p in row['points']] for k,row in snapshot_by.items()}
    for k, merge in sorted(merges.items()):
        if k not in snapshots_base:
            actual_repro_errors.append(dict(k=k,reason='basic_snapshot_missing'))
            continue
        base_points = snapshots_base[k]
        actual = [dict(k=int(c['k']),text=c['text'],c=c['c'],box=c['box'],roi=c.get('roi',c['box']))
                  for c in merge.get('candidates',[])]
        if sig(actual) != sig(actual_by_key.get(k,[])):
            actual_repro_errors.append(dict(k=k,reason='box_records_and_merge_candidates_disagree'))
        actual_calc, actual_stats = merge_frame(base_points, actual)
        if sig(actual_calc) != sig(merge.get('accepted',[])):
            actual_repro_errors.append(dict(k=k,reason='saved_actual_merge_not_reproduced'))
        if actual_stats != merge.get('stats'):
            stats_deltas.append(dict(k=k,kind='actual_reproduction',saved=merge.get('stats'),replayed=actual_stats))
        restored = actual + restored_by_key.get(k,[])
        restored_calc, restored_stats = merge_frame(base_points, restored)
        total_compared += 1
        if sig(restored_calc) != sig(merge.get('accepted',[])):
            merge_diffs.append(dict(k=k,actual=sorted(map(str,sig(merge.get('accepted',[])).items())),
                                    restored=sorted(map(str,sig(restored_calc).items()))))
        if restored_stats != merge.get('stats'):
            stats_deltas.append(dict(k=k,kind='restored_comparison',saved=merge.get('stats'),replayed=restored_stats))

    location = RECHECK.exact_location_audit(cfg, run, expected_books, ctx)
    actual_safety = RECHECK.candidate_safety(cfg, run, ctx, e14_evidence, e14_verdicts, actual_candidates)
    restored_safety = RECHECK.candidate_safety(cfg, run, ctx, e14_evidence, e14_verdicts, restored_candidates)
    safety_path = OUT/'posthoc'/cfg
    safety_path.mkdir(parents=True,exist_ok=True)
    (safety_path/'safety_candidates.json').write_text(json.dumps(dict(actual=actual_safety,restored=restored_safety),
        ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    boxes_counts = Counter(x['status'] for x in box_rows)
    summary = j(run/'summary.json')
    side = j(run/'e21_aux_summary.json')
    inputs = j(run/'e21_input_timing.json')
    base_rows = jl(run/'e21_base.jsonl')
    keys = expected_keys(offset)
    completion = completion_audit(aux_rows, offset)
    final_values, final_missing = final_latencies(inputs, aux_rows, offset)
    merged_latencies = [(x['merge_done']-x['tcap'])*1000 for x in aux_rows
                        if x.get('completed') is True and x.get('merge_done') is not None and x.get('tcap') is not None]
    base_exact = E22A.obs_multiset(run/'base_obs.json') == E22A.obs_multiset(ROOT/'results/exp/e15_base/rep1-20261218-183612/obs.json')
    motion_exact = (run/'motion.csv').read_bytes() == (ROOT/'results/exp/e15_base/rep1-20261218-183612/motion.csv').read_bytes()
    base_counts = Counter(int(x['k']) for x in base_rows)
    base_missing = sorted(set(range(N))-set(base_counts))
    decoded_in_box_order = sorted((int(x['k']),int(x['box_index']),int(x['decoded_ordinal']))
                                  for x in box_rows if x.get('decoded_ordinal') is not None)
    decoded_ordinals = [x[2] for x in decoded_in_box_order]
    if decoded_ordinals != list(range(len(decoded_ordinals))):
        actual_repro_errors.append(dict(reason='decoded_box_ordinals_not_contiguous'))
    realtime = (round(summary.get('proc_fps') or 0)==30 and summary.get('frames_total')==N
        and summary.get('processed')==N and summary.get('lag_p95_ms') is not None
        and summary['lag_p95_ms']<=80 and summary.get('dropped')==0 and summary.get('job_drop')==0
        and len(inputs)==N and len(base_rows)==N and not base_missing and all(n==1 for n in base_counts.values())
        and len(aux_rows)==len(keys) and completion['submitted']['exact']
        and all(completion['stages'][x]['exact'] for x in ('detection','decode','merge'))
        and sorted(merges)==sorted(keys)
        and len(merged_latencies)==len(keys) and bool(merged_latencies)
        and float(np.percentile(merged_latencies,95))<=500
        and len(final_values)==N and not final_missing and base_exact and motion_exact
        and side.get('gc_enabled_before') is True and side.get('gc_enabled_after') is True
        and side.get('decode_queue_limit')==4 and side.get('decode_queue_high_water',5)<=4
        and not side.get('errors') and not boxes_counts.get('failure',0) and len(skip_rows)>0)
    run_gate=dict(pass_=realtime,base_p95_ms=summary.get('lag_p95_ms'),base_fps=summary.get('proc_fps'),
        sidecar_merge_p95_ms=float(np.percentile(merged_latencies,95)) if merged_latencies else None,
        sidecar_merge_count=len(merged_latencies),sidecar_expected=len(keys),whole_video_final_count=len(final_values),
        whole_video_final_missing=final_missing,base_observations_exact=base_exact,motion_exact=motion_exact,
        completion=completion,base_missing=base_missing,box_status_counts=dict(boxes_counts),
        gc_enabled_before=side.get('gc_enabled_before'),gc_enabled_after=side.get('gc_enabled_after'),
        queue_high_water=side.get('decode_queue_high_water'),queue_limit=side.get('decode_queue_limit'),
        auto_located_count=location['computed_count'],auto_location_target_296=location['computed_count']>=296,
        cpu_s_per_video_s=side.get('cpu_s_per_video_s'),errors=side.get('errors'))
    report = dict(cfg=cfg,offset=offset,attempt=slot['attempt'],run_dir=slot['run_dir'],
        frames_with_hash=len(pixels),full_frame_hash_mismatches=hash_mismatches,
        skips=len(skip_rows),skipped_boxes_redecoded=sum(len(x) for x in skips_by.values()),
        decode_sample_count=len(sample_rows),decode_sample_mismatches=sample_mismatches,
        box_status_counts=dict(boxes_counts),actual_candidate_outputs=len(actual_candidates),
        restored_candidate_outputs=len(restored_candidates),successful_merge_keys=len(merges),
        compared_merge_keys=total_compared,actual_merge_reproduction_errors=actual_repro_errors,
        restored_accepted_multiset_changes=merge_diffs,merge_stat_deltas=stats_deltas,
        location_audit=location,
        run_gate=run_gate,
        safety=dict(actual={k:v for k,v in actual_safety.items() if k!='pending_targets'},
                    restored={k:v for k,v in restored_safety.items() if k!='pending_targets'},
                    detailed_file=(safety_path/'safety_candidates.json').relative_to(ROOT).as_posix()))
    return report


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    slots=jl(OUT/'slots.jsonl')
    if len(slots)!=5 or [int(x['offset']) for x in sorted(slots,key=lambda x:int(x['pos']))]!=EXPECTED_ORDER:
        raise RuntimeError('E23 slots do not contain the approved five-offset order')
    video=cv2.VideoCapture(str(VIDEO))
    if not video.isOpened() or int(video.get(cv2.CAP_PROP_FRAME_COUNT))!=4337:
        raise RuntimeError('E23 source video is unavailable or has wrong frame count')
    ok,first=video.read()
    if not ok or first.shape!=(1080,1920,3): raise RuntimeError('E23 source video frame geometry changed')
    video.release()
    e22=j(ROOT/'results/e22/analysis.json')
    ctx=E13.Ctx()
    e14_evidence=j(ROOT/'results/e14/eye_evidence.json')
    e14_verdicts=j(ROOT/'results/e14/eye_verdicts.json')
    video=cv2.VideoCapture(str(VIDEO))
    analyses=[]
    errors=[]
    for slot in sorted(slots,key=lambda x:int(x['pos'])):
        try:
            prior=f'e22_s{slot["offset"]}'
            expected=e22['rows'][prior]['books']['auto_located_books']
            analyses.append(analyze_run(slot,expected,ctx,e14_evidence,e14_verdicts,video))
        except Exception as exc:
            errors.append(dict(cfg=slot.get('cfg'),error=f'{type(exc).__name__}: {exc}'))
    video.release()
    data_checks=all(x['run_gate']['pass_'] and not x['full_frame_hash_mismatches'] and not x['decode_sample_mismatches']
                    and not x['actual_merge_reproduction_errors'] and not x['restored_accepted_multiset_changes']
                    and x['compared_merge_keys']==x['successful_merge_keys']
                    and x['location_audit']['match'] for x in analyses)
    result=dict(status='passed' if data_checks and not errors else 'failed',plan_sha256=hashlib.sha256(
        (ROOT/'plans/E23_yolo_covered_boxes_20261220.md').read_bytes()).hexdigest(),
        order=EXPECTED_ORDER,run_count=len(analyses),errors=errors,checks=dict(all_frame_hashes_match=all(
        not x['full_frame_hash_mismatches'] for x in analyses),all_decode_samples_match=all(
        not x['decode_sample_mismatches'] for x in analyses),all_actual_merges_reproduced=all(
        not x['actual_merge_reproduction_errors'] for x in analyses),all_restored_accepted_multisets_match=all(
        not x['restored_accepted_multiset_changes'] for x in analyses),all_merge_keys_compared=all(
        x['compared_merge_keys']==x['successful_merge_keys'] for x in analyses),
        all_final_auto_locations_match=all(x['location_audit']['match'] for x in analyses),
        all_E22_realtime_gates_pass=all(x['run_gate']['pass_'] for x in analyses)),runs=analyses)
    (OUT/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# E23 post-run audit','',f"- Status: `{result['status']}`",f'- Run count: `{len(analyses)}/5`',
           f"- Full-frame hash, sample output, actual merge, restored accepted outputs, and location checks: `{result['checks']}`",'']
    for r in analyses:
        lines += [f"## {r['cfg']}",'',
          f"- Skipped/redecoded: {r['skips']}/{r['skipped_boxes_redecoded']}; actual/restored candidate outputs: {r['actual_candidate_outputs']}/{r['restored_candidate_outputs']}.",
          f"- Merged keys: {r['successful_merge_keys']}; accepted multiset changes: {len(r['restored_accepted_multiset_changes'])}; actual reproduction errors: {len(r['actual_merge_reproduction_errors'])}.",
          f"- Full-frame hash mismatches: {len(r['full_frame_hash_mismatches'])}; decode sample mismatches: {len(r['decode_sample_mismatches'])}; auto-location set match: {r['location_audit']['match']}.",
          f"- E22 real-time gate: {r['run_gate']['pass_']}; base P95/FPS {r['run_gate']['base_p95_ms']}/{r['run_gate']['base_fps']}; sidecar P95 {r['run_gate']['sidecar_merge_p95_ms']} ms.",
          f"- Actual/restored E13 pending units: {len(r['safety']['actual']['pending'])}/{len(r['safety']['restored']['pending'])}; details: `{r['safety']['detailed_file']}`.",'']
    if errors: lines += ['## Errors','']+[f"- {x['cfg']}: {x['error']}" for x in errors]
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],runs=len(analyses),errors=errors,
                          checks=result['checks']),ensure_ascii=False,indent=2))
    raise SystemExit(0 if result['status']=='passed' else 9)


if __name__=='__main__': main()
