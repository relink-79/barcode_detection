#!/usr/bin/env python3
"""E22 per-offset timing, shelf, safety-candidate and failure-cause report."""
import csv,json,math,subprocess,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; OUT=ROOT/'results/e22'; BASE=ROOT/'results/exp/e15_base/rep1-20261218-183612'
GT=json.loads((ROOT/'exp/gt_books.json').read_text())['gt']
sys.path.insert(0,str(ROOT/'exp'))
from e22_audit import N,ORDER,expected_keys,key_audit,completion_audit,final_latencies

def J(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def JL(p): return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def CSV(p):
    with Path(p).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def dist(v): return {'n':len(v),'p95_ms':float(np.percentile(v,95)) if v else None,'p99_ms':float(np.percentile(v,99)) if v else None,'max_ms':float(max(v)) if v else None}
def obs_multiset(p):
    out=defaultdict(list)
    for text,rows in J(p).items():
        for k,x,y in rows: out[(int(k),str(text))].append((round(float(x),1),round(float(y),1)))
    return {k:tuple(sorted(v)) for k,v in out.items()}
def box_has(center,box,pad=5): return center[0]>=box[0]-pad and center[0]<=box[2]+pad and center[1]>=box[1]-pad and center[1]<=box[3]+pad

def denominator_summary(inputs,aux,offset):
    vals,missing=final_latencies(inputs,aux,offset)
    return dict(base_expected=N,sidecar_expected=len(expected_keys(offset)),final_expected=N,
                final_completed=len(vals),final_missing_keys=missing,final_latency=dist([v for _,v in vals]))

def candidate_rows(aux,merge_by):
    out=[]
    for r in aux:
        for bi,d in enumerate(r.get('decode_detail') or []):
            for oi,o in enumerate(d.get('selected_outputs') or []):
                fmt=str(o.get('format','')).strip().lower().replace(' ','')
                if fmt!='code128' or not o.get('text') or not o.get('c'): continue
                m=merge_by.get(int(r['k']))
                accepted=[] if not m else m.get('accepted',[])
                match=any(x.get('text')==o['text'] and [round(float(v),1) for v in x.get('c',[])]==[round(float(v),1) for v in o['c']] for x in accepted)
                out.append(dict(k=int(r['k']),box_index=bi,output_index=oi,text=str(o['text']),format=fmt,
                    c=o['c'],box=d.get('box'),roi=d.get('box'),source=d.get('source'),decode_status=d.get('status'),
                    decode_reason=d.get('reason'),merge_status='accepted' if match else ('not_merged' if m is None else 'not_accepted'),
                    sidecar_status=r.get('status')))
    return out

def causes_for_books(d,offset,final_obs,located,ctx):
    base_obs=J(d/'base_obs.json'); point_by=defaultdict(list)
    for text,vs in base_obs.items():
        for k,x,y in vs: point_by[int(k)].append((str(text),[float(x),float(y)]))
    aux={int(r['k']):r for r in JL(d/'e21_aux.jsonl')}; merges={int(r['k']):r for r in JL(d/'e21_merge.jsonl')}; scheduled=expected_keys(offset)
    located_set=set(located); rec=[]
    for text in sorted(GT):
        if text in located_set: continue
        ev=[]
        for k in scheduled:
            centers=[c for t,c in point_by.get(k,[]) if t==text]
            if not centers: continue
            r=aux.get(k)
            if r is None or r.get('tcap') is None: cause='scheduled_input_missing'; basis='scheduled original key has no submitted sidecar timestamp'
            elif r.get('status')=='dropped_detection_queue': cause='detection_queue_rejection'; basis='logged detection queue rejection'
            elif r.get('status')=='error_detection': cause='detection_error'; basis=r.get('error')
            elif r.get('det_done') is None: cause='detection_incomplete'; basis=f"sidecar status={r.get('status')}"
            else:
                boxes=r.get('detection_boxes') or []
                matches=[i for i,b in enumerate(boxes) if any(box_has(c,b) for c in centers)]
                if not matches: cause='detection_miss'; basis='saved base observation center is outside every successfully completed detector box'
                elif r.get('status')=='dropped_decode_queue': cause='decode_queue_rejection'; basis='logged decode queue rejection after detection'
                elif r.get('decode_status')=='error': cause='decode_error'; basis=r.get('error')
                elif r.get('decode_status')!='completed': cause='decode_incomplete'; basis=f"decode_status={r.get('decode_status')}"
                else:
                    details=r.get('decode_detail') or []; ds=[details[i] for i in matches if i<len(details)]
                    outs=[o for x in ds for o in (x.get('selected_outputs') or [])]
                    text_out=[o for o in outs if str(o.get('text'))==text and str(o.get('format','')).lower().replace(' ','')=='code128']
                    if len(outs)>1 and not text_out: cause='multiple_or_conflicting_decode_outputs'; basis=f'{len(outs)} selected decoder outputs; none equals the observed book text'
                    elif not text_out: cause='decode_failure_or_misread'; basis='matched detector box has no selected Code128 output matching the saved base text'
                    elif r.get('merge_done') is None: cause='merge_incomplete'; basis=f"sidecar status={r.get('status')}"
                    else:
                        m=merges.get(k)
                        accepted=[] if not m else m.get('accepted',[])
                        if any(x.get('text')==text for x in accepted): cause='merged_but_not_auto_located'; basis='matching output was accepted; final placement evidence did not establish location'
                        else: cause='merge_held_or_rejected'; basis='matching decoder candidate was not accepted by merge'
            ev.append(dict(k=k,cause=cause,basis=basis,confirmed_centers=centers))
        if not ev:
            all_keys=[k for k,rows in point_by.items() if any(t==text for t,_ in rows)]
            off=[k for k in all_keys if k not in set(scheduled)]
            cause='sampling_time' if off else 'barcode_location_unconfirmed'
            ev=[dict(k=k,cause=cause,basis='base observation exists only outside scheduled keys' if off else 'no saved base observation confirms this barcode center in the source video',confirmed_centers=[]) for k in (off or [None])]
        rec.append(dict(text=text,causes=ev,counts=dict(Counter(x['cause'] for x in ev))))
    return rec

def run(slot):
    d=ROOT/slot['run_dir']; offset=int(slot['offset']); s=J(d/'summary.json'); e=J(d/'e21_aux_summary.json')
    inputs=J(d/'e21_input_timing.json'); input_by={int(r['k']):r for r in inputs}
    base=JL(d/'e21_base.jsonl'); aux=JL(d/'e21_aux.jsonl'); merges=JL(d/'e21_merge.jsonl'); gc=J(d/'e21_gc.json')
    base_by=Counter(int(r['k']) for r in base); base_map={int(r['k']):r for r in base}
    aux_by={int(r['k']):r for r in aux}; merge_by={int(r['k']):r for r in merges}; keys=expected_keys(offset)
    comp=completion_audit(aux,offset)
    base_lat=[(r['base_record']-r['tcap'])*1000 for r in base if r.get('base_record') is not None and r.get('tcap') is not None]
    aux_complete=[r for r in aux if r.get('completed') is True and r.get('merge_done') is not None and r.get('tcap') is not None]
    side_lat=[(r['merge_done']-r['tcap'])*1000 for r in aux_complete]
    planned=[(r['merge_done']-input_by[r['k']]['scheduled_t'])*1000 for r in aux_complete if r['k'] in input_by]
    final_vals,final_missing=final_latencies(inputs,aux,offset)
    det_lat=[(r['det_done']-r['tcap'])*1000 for r in aux if r.get('det_done') is not None and r.get('tcap') is not None]
    det_work=[r['det_ms'] for r in aux if r.get('det_ms') is not None]
    dec=[r['decode_ms'] for r in aux if r.get('decode_status')=='completed' and r.get('decode_ms') is not None]
    merge_ms=[r['merge_ms'] for r in aux if r.get('merge_ms') is not None]
    scheduled_gaps=[(input_by[b]['tcap']-input_by[a]['tcap'])*1000 for a,b in zip(keys,keys[1:]) if input_by[a].get('tcap') is not None and input_by[b].get('tcap') is not None]
    detection_start={int(r['k']):r['det_started'] for r in aux if r.get('det_started') is not None}
    detect_gaps=[(detection_start[b]-detection_start[a])*1000 for a,b in zip(keys,keys[1:]) if a in detection_start and b in detection_start]
    in_gaps=[(input_by[k]['tcap']-input_by[k-1]['tcap'])*1000 for k in range(1,N) if input_by[k].get('tcap') is not None and input_by[k-1].get('tcap') is not None]
    over100=[dict(k=k,gap_ms=(input_by[k]['tcap']-input_by[k-1]['tcap'])*1000) for k in range(1,N) if input_by[k].get('tcap') is not None and input_by[k-1].get('tcap') is not None and (input_by[k]['tcap']-input_by[k-1]['tcap'])*1000>100]
    finalpath=d/'e21_final_obs.json'; final_obs=J(finalpath)
    by_key=Counter((str(text),int(x[0])) for text,rows in final_obs.items() for x in rows)
    dup_groups=[dict(text=t,k=k,count=n) for (t,k),n in sorted(by_key.items()) if n>1]
    post=OUT/'posthoc'/slot['cfg']; post.mkdir(parents=True,exist_ok=True)
    commands=[([sys.executable,'-I',str(ROOT/'exp/nd_order.py'),'--obs',str(finalpath),'--motion',str(d/'motion.csv'),'--out',str(post/'nd')],'nd.log'),
              ([sys.executable,'-I',str(ROOT/'exp/order_eval.py'),'--codes',str(post/'nd_codes.json'),'--out',str(post/'order.json')],'order.log')]
    for cmd,name in commands:
        p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True); (post/name).write_text(p.stdout+p.stderr,encoding='utf-8')
        if p.returncode: raise RuntimeError(f'{slot["cfg"]} {name}: {p.stderr[-1200:]}')
    p=subprocess.run([sys.executable,'-I',str(ROOT/'exp/shelf_assign.py'),'--obs',str(post/'nd_obs.json'),'--out',str(post/'shelf.json')],cwd=ROOT,capture_output=True,text=True)
    (post/'shelf.log').write_text(p.stdout+p.stderr,encoding='utf-8')
    if p.returncode: raise RuntimeError(f'{slot["cfg"]} shelf: {p.stderr[-1200:]}')
    p=subprocess.run([sys.executable,'-I',str(ROOT/'exp/inventory_metrics.py'),str(post/'shelf.json')],cwd=ROOT,capture_output=True,text=True)
    if p.returncode: raise RuntimeError(f'{slot["cfg"]} inventory: {p.stderr[-1200:]}')
    inventory=next(iter(json.loads(p.stdout)['runs'].values()))
    candidates=candidate_rows(aux,merge_by)
    (post/'aux_candidates.json').write_text(json.dumps(candidates,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    import e20_analyze as E20
    safety=E20.safety_eval(d,finalpath,candidates)
    import e13_report as E13
    ctx=E13.Ctx(); located={text for text,vs in final_obs.items() if text in GT and any(ctx.li.place(int(k),[x,y],text)[0]=='맞음' for k,x,y in vs)}
    book_causes=causes_for_books(d,offset,final_obs,located,ctx)
    (post/'book_causes.json').write_text(json.dumps(book_causes,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    base_sig=obs_multiset(d/'base_obs.json'); fixed_sig=obs_multiset(BASE/'obs.json')
    base_exact=base_sig==fixed_sig; motion_exact=(d/'motion.csv').read_bytes()==(BASE/'motion.csv').read_bytes()
    ex500=[dict(k=r['k'],latency_ms=r.get('latency_ms')) for r in aux_complete if r.get('latency_ms',0)>500]
    missing_base=sorted(set(range(N))-set(base_by))
    completeness=dict(input_rows=len(inputs),input_read_complete=sum(r.get('read_end') is not None for r in inputs),
       base_expected=N,base_completed=len(base),base_missing_keys=missing_base,base_duplicate_keys=sorted(k for k,n in base_by.items() if n>1),
       scheduled_expected=len(keys),scheduled_last=keys[-1],sidecar_rows=len(aux),sidecar_submitted=sum(r.get('tcap') is not None for r in aux),
       scheduled_key_audit=comp['submitted'],detection_key_audit=comp['stages']['detection'],decode_key_audit=comp['stages']['decode'],merge_key_audit=comp['stages']['merge'],
       detection_completed=sum(r.get('det_done') is not None for r in aux),decode_completed=sum(r.get('decode_status')=='completed' for r in aux),merge_completed=len(aux_complete),
       sidecar_status_counts=dict(Counter(r.get('status') for r in aux)),missing_scheduled_keys=comp['submitted']['missing'],
       dropped_decode_queue_keys=[r['k'] for r in aux if r.get('status')=='dropped_decode_queue'],
       dropped_detection_queue_keys=[r['k'] for r in aux if r.get('status')=='dropped_detection_queue'],
       error_keys={stage:[r['k'] for r in aux if r.get('status')==f'error_{stage}'] for stage in ('detection','decode','merge')},
       incomplete_keys=[r['k'] for r in aux if r.get('status')=='incomplete'],duplicate_requests=len(aux)-len({r['k'] for r in aux}),
       queue_limit=e['decode_queue_limit'],decode_queue_high_water=e['decode_queue_high_water'],detector_queue_high_water=e['detector_queue_max'],
       total_detection_boxes=sum(r.get('boxes',0) for r in aux),total_decoded_candidates=sum(r.get('decoded_candidates',0) for r in aux),
       total_aux_decode_detail_candidates=len(candidates),total_merged_outputs=sum(r.get('accepted',0) for r in aux if r.get('completed')),
       error_count=e['error_count'],decode_queue_drop_keys=[r['k'] for r in aux if r.get('status')=='dropped_decode_queue'])
    timing=dict(input_read_ms=dist([(r['read_end']-r['read_start'])*1000 for r in inputs if r.get('read_end') is not None and r.get('read_start') is not None]),
       read_end_to_tcap_ms=dist([(r['tcap']-r['read_end'])*1000 for r in inputs if r.get('tcap') is not None and r.get('read_end') is not None]),
       tcap_to_slot_handoff_ms=dist([(r['slot_handoff']-r['tcap'])*1000 for r in inputs if r.get('slot_handoff') is not None and r.get('tcap') is not None]),
       base_tcap_to_complete_ms=dist(base_lat),summary_base_lag_ms=dict(n=s.get('decode_calls'),p95_ms=s.get('lag_p95_ms'),p99_ms=s.get('lag_p99_ms'),max_ms=max((float(x['lag']) for x in CSV(d/'frames.csv')),default=None)),
       scheduled_t_to_merge_ms=dist(planned),final_tcap_to_merge_ms=dist(side_lat),final_overall_tcap_to_complete_ms=dist([v for _,v in final_vals]),
       final_overall_expected=N,final_overall_missing_keys=final_missing,tcap_to_detection_complete_ms=dist(det_lat),detection_work_ms=dist(det_work),decode_cpu_ms=dist(dec),merge_ms=dist(merge_ms),
       scheduled_key_arrival_intervals_ms=dist(scheduled_gaps),scheduled_key_detection_start_intervals_ms=dist(detect_gaps),input_arrival_interval_ms=dist(in_gaps),arrival_interval_over_100ms=over100,
       aux_over_500ms_count=len(ex500),aux_over_500ms_keys=ex500)
    gc_runs=[]; opens=defaultdict(list)
    for r in gc.get('rows',[]):
        if r.get('phase')=='start': opens[r.get('generation')].append(r['t'])
        elif opens[r.get('generation')]:
            st=opens[r['generation']].pop(); gc_runs.append(dict(generation=r.get('generation'),start=st,end=r['t'],duration_ms=(r['t']-st)*1000))
    shelf=J(post/'shelf.json')
    book_quality=dict(auto_location_296=len(located)>=296,base_observations_preserved=base_exact,
       no_new_unlisted_strings=not safety['new_unlisted'],no_misread=not safety['wrong'],no_held_or_pending=not safety['pending'],
       no_unresolved=not safety['unresolved'],no_label_error=not safety['label_errors'],order_99_5=inventory['pair_agreement']['rate']>=0.995,
       known_0372674=bool(inventory['known_move_detected']),labels_12_of_12=len(shelf.get('labels',[]))==12,other_shelf_zero=len(inventory['other_shelf'])==0,
       video_absence_3_of_3=inventory['video_absence_recall']['count']==3 and inventory['video_absence_recall']['total']==3,
       misplacement_proxy_13_of_13=inventory['misplacement_recall_proxy']['count']==13 and inventory['misplacement_recall_proxy']['total']==13,
       safety_cap_ok=safety['cap_ok'],lost_none=not safety['lost'])
    book_quality['pass']=all(book_quality.values())
    books=dict(listed_read=inventory['listed_read'],recognized_books=sorted(set(final_obs)&set(GT)),auto_located_books=sorted(located),auto_located=len(located),auto_located_target=296,
       pair_agreement=inventory['pair_agreement'],misplacement_recall_proxy=inventory['misplacement_recall_proxy'],known_move_detected=inventory['known_move_detected'],
       video_absence_recall=inventory['video_absence_recall'],false_alert_rate=inventory['false_alert_rate'],false_share_of_alerts=inventory['false_share_of_alerts'],
       other_shelf=inventory['other_shelf'],other_shelf_count=len(inventory['other_shelf']),unlisted=inventory['unlisted'],label_count=len(shelf.get('labels',[])),book_quality=book_quality,safety=safety,aux_candidate_records=len(candidates),
       observation_rows=sum(by_key.values()),unique_text_frame_pairs=len(by_key),multi_center_groups=dup_groups,
       books_not_auto_located=[x['text'] for x in book_causes],book_causes='posthoc/'+slot['cfg']+'/book_causes.json')
    realtime=(round(s.get('proc_fps',0))==30 and s.get('lag_p95_ms') is not None and s['lag_p95_ms']<=80 and s.get('job_drop')==0 and s.get('dropped')==0
      and len(inputs)==N and len(base)==N and not missing_base and completeness['base_duplicate_keys']==[] and len(aux)==len(keys)
      and all(completeness[k]['exact'] for k in ('scheduled_key_audit','detection_key_audit','decode_key_audit','merge_key_audit'))
      and timing['final_tcap_to_merge_ms']['n']==len(keys) and timing['final_tcap_to_merge_ms']['p95_ms'] is not None and timing['final_tcap_to_merge_ms']['p95_ms']<=500
      and timing['final_overall_tcap_to_complete_ms']['n']==N and not final_missing and base_exact and motion_exact
      and gc.get('enabled_before') is True and gc.get('enabled_after') is True)
    return dict(cfg=slot['cfg'],offset=offset,queue_limit=e['decode_queue_limit'],run_dir=slot['run_dir'],attempt=slot.get('attempt'),status=slot['status'],
       realtime=realtime,completeness=completeness,timing=timing,input_diagnostics=dict(gc_intervals=gc_runs,gc_collection_count=sum(x['phase']=='start' for x in gc.get('rows',[])),
       gc_enabled_before=gc.get('enabled_before'),gc_enabled_after=gc.get('enabled_after'),gc_threshold_before=gc.get('threshold_before'),gc_threshold_after=gc.get('threshold_after'),manual_gc=gc.get('manual')),
       books=books,base_observation_exact=base_exact,motion_exact=motion_exact,
       system=dict(proc_fps=s['proc_fps'],base_p95_ms=s['lag_p95_ms'],base_p99_ms=s['lag_p99_ms'],job_drop=s['job_drop'],drops=s['dropped'],tj_max_c=s['tj_max'],oc_events=s['oc_events'],
       cpu_s_per_video_s=e['cpu_s_per_video_s'],mean_power_w=s['power_mean_w'],peak_memory_mib=s['ram_peak_mb']))

def main():
    slots=[json.loads(x) for x in (OUT/'slots.jsonl').read_text().splitlines() if x.strip()]
    order=[int(s['offset']) for s in slots]
    if order!=list(ORDER): raise SystemExit(f'wrong E22 offset order {order}, expected {list(ORDER)}')
    rows={s['cfg']:run(s) for s in slots}
    realtime={cfg:r['realtime'] for cfg,r in rows.items()}
    books_all=[r['books']['auto_located_books'] for r in rows.values()]
    all_texts=sorted(set().union(*(set(GT) for _ in rows)))
    book_variation=[]
    for text in all_texts:
        recognized=[text in set(r['books']['recognized_books']) for r in rows.values()]
        located=[text in set(r['books']['auto_located_books']) for r in rows.values()]
        if len(set(recognized))>1 or len(set(located))>1 or not all(located):
            book_variation.append(dict(text=text,recognized_by_offset={str(r['offset']):text in set(r['books']['recognized_books']) for r in rows.values()},
              auto_located_by_offset={str(r['offset']):text in set(r['books']['auto_located_books']) for r in rows.values()},
              pattern='varies' if len(set(recognized))>1 or len(set(located))>1 else 'failed_every_offset'))
    five_pass=all(realtime.values())
    result=dict(status='complete',plan_sha256='a612b419db5377340a0273ba68f728fe8f0d4903d26643765a7a3bed54b6c56b',order=order,
      expected_scheduled_counts={str(s):len(expected_keys(s)) for s in range(5)},rows=rows,realtime=realtime,
      all_five_realtime_pass=five_pass,operational_adoption=False,E20b_remains_stopped=True,
      book_variation=book_variation,decision='five-offset realtime pass; shelf/safety reviewed separately' if five_pass else 'no five-offset realtime pass',
      note='One full-video observation per start offset; differences describe this recording and are not independent-video inference. Base completions (4337) and sidecar merges (867/868) use separate denominators.')
    (OUT/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# E22 YOLO start-offset measurements','','- Plan: `E22_yolo_offsets_20261220.md`; order: `2 → 4 → 0 → 3 → 1`.','- Each row is one full replay of the same 4,337-frame video. The 4,337 base completions and 867/868 auxiliary requests have separate denominators. These are observed differences across sampling offsets in this recording.','','| Offset | Scheduled | Base P95 ms | Sidecar merge P95/max ms | >500 ms | Base complete | Detect/decode/merge | Queue high water | Final overall complete | Realtime | Auto located / 296 | Safety unresolved |','|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|']
    for s in slots:
        r=rows[s['cfg']]; c,t,b=r['completeness'],r['timing'],r['books']; n=c['scheduled_expected']
        lines.append(f"| {r['offset']} | {n} | {r['system']['base_p95_ms']:.2f} | {t['final_tcap_to_merge_ms']['p95_ms'] if t['final_tcap_to_merge_ms']['p95_ms'] is not None else float('nan'):.2f}/{t['final_tcap_to_merge_ms']['max_ms'] if t['final_tcap_to_merge_ms']['max_ms'] is not None else float('nan'):.2f} | {t['aux_over_500ms_count']} | {c['base_completed']}/4337 | {c['detection_completed']}/{c['decode_completed']}/{c['merge_completed']} of {n} | {c['decode_queue_high_water']}/4 | {t['final_overall_tcap_to_complete_ms']['n']}/4337 | {r['realtime']} | {b['auto_located']}/296 | {b['safety']['unresolved_units']} |")
    lines+=['','## Offset-specific detail','']
    for s in slots:
        r=rows[s['cfg']]; c,t,b=r['completeness'],r['timing'],r['books']
        lines.append(f"- **s={r['offset']}**: scheduled keys `{c['scheduled_key_audit']['exact']}` ({c['scheduled_expected']}, last {c['scheduled_last']}); base missing {c['base_missing_keys'][:30]}; decode queue drops {c['dropped_decode_queue_keys']}; detector queue drops {c['dropped_detection_queue_keys']}; errors {c['error_keys']}. Base P95/P99/max {r['system']['base_p95_ms']:.2f}/{r['system']['base_p99_ms']:.2f}/{t['summary_base_lag_ms']['max_ms']:.2f} ms. Sidecar P95/P99/max {t['final_tcap_to_merge_ms']['p95_ms']}/{t['final_tcap_to_merge_ms']['p99_ms']}/{t['final_tcap_to_merge_ms']['max_ms']} ms; >500 ms at {t['aux_over_500ms_keys'][:30]}.")
        lines.append(f"  Whole-video final completion: {t['final_overall_tcap_to_complete_ms']['n']}/4337; missing {t['final_overall_missing_keys'][:30]}. Input gap P95/P99/max {t['input_arrival_interval_ms']['p95_ms']}/{t['input_arrival_interval_ms']['p99_ms']}/{t['input_arrival_interval_ms']['max_ms']} ms; >100 ms {len(t['arrival_interval_over_100ms'])}. CPU {r['system']['cpu_s_per_video_s']:.3f} s/video-s; mean power {r['system']['mean_power_w']} W; peak memory {r['system']['peak_memory_mib']} MiB; max temperature {r['system']['tj_max_c']} °C; OC events {r['system']['oc_events']}.")
        rate=b['pair_agreement']['rate']; order_pct='—' if rate is None else f'{100*rate:.3f}%'
        lines.append(f"  Shelf: {b['listed_read']} books read; auto-located {b['auto_located']}/296; order {b['pair_agreement']['count']}/{b['pair_agreement']['total']} ({order_pct}); misplacement proxy {b['misplacement_recall_proxy']['count']}/{b['misplacement_recall_proxy']['total']}; video absence {b['video_absence_recall']['count']}/{b['video_absence_recall']['total']}; false alerts {b['false_alert_rate']['count']}/{b['false_alert_rate']['total']}; other shelf {b['other_shelf_count']}; unlisted {b['unlisted']}; labels {b['label_count']}/12; 0372674 detected {b['known_move_detected']}; auxiliary candidates {b['aux_candidate_records']}; safety unresolved {b['safety']['unresolved_units']}; shelf/safety gate {b['book_quality']['pass']}.")
        lines.append(f"  Failed book causes are in `posthoc/{s['cfg']}/book_causes.json`; full candidate evidence and accepted/held status are in `posthoc/{s['cfg']}/aux_candidates.json`.")
    lines+=['','## Book variation across offsets','']
    for x in book_variation: lines.append(f"- `{x['text']}` ({x['pattern']}): recognized {x['recognized_by_offset']}; auto-located {x['auto_located_by_offset']}.")
    lines+=['','E20b remains stopped. No operating default was changed. Detailed counts, stage audits, latency distributions, candidate records, and per-book cause reconciliation are in `analysis.json` and the linked per-offset artifacts.','']
    (OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(dict(status='complete',order=order,all_five_realtime_pass=five_pass,realtime=realtime,book_variation=len(book_variation)),ensure_ascii=False,indent=2))

if __name__=='__main__': main()
