#!/usr/bin/env python3
"""Saved-data E21 latency, queue, workload and shelf analysis."""
import csv,json,math,subprocess,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; OUT=ROOT/'results/e21'; EXP=ROOT/'results/exp'
BASE=ROOT/'results/exp/e15_base/rep1-20261218-183612'; GT=json.loads((ROOT/'exp/gt_books.json').read_text())['gt']
sys.path.insert(0,str(ROOT/'exp'))

def J(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def JL(p): return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def CSV(p):
    with Path(p).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def dist(v):
    return {'n':len(v),'p95_ms':float(np.percentile(v,95)),'p99_ms':float(np.percentile(v,99)),'max_ms':float(max(v))} if v else {'n':0,'p95_ms':None,'p99_ms':None,'max_ms':None}
def obs_multiset(p):
    out=defaultdict(list)
    for text,rows in J(p).items():
        for k,x,y in rows: out[(int(k),str(text))].append((round(float(x),1),round(float(y),1)))
    return {k:tuple(sorted(v)) for k,v in out.items()}
def sig_boxes(row): return json.dumps(row.get('detection_boxes'),sort_keys=True,separators=(',',':'))
def sig_decode(row):
    d=row.get('decode_detail')
    if d is None:return None
    return json.dumps([(x.get('box'),x.get('source'),x.get('status'),x.get('reason'),len(x.get('clahe_outputs',[])),len(x.get('zr_outputs',[])),[(y.get('text'),y.get('format'),y.get('c')) for y in x.get('selected_outputs',[])]) for x in d],separators=(',',':'))
def gc_intervals(gc):
    opens=defaultdict(list); out=[]
    for r in gc.get('rows',[]):
        g=r.get('generation')
        if r['phase']=='start': opens[g].append(r['t'])
        elif opens[g]:
            start=opens[g].pop(); out.append(dict(generation=g,start=start,end=r['t'],duration_ms=(r['t']-start)*1000))
    return out

def run(slot):
    d=ROOT/slot['run_dir']; s=J(d/'summary.json'); e=J(d/'e21_aux_summary.json'); inputs=J(d/'e21_input_timing.json'); rows={r['k']:r for r in inputs}
    base=JL(d/'e21_base.jsonl'); aux=JL(d/'e21_aux.jsonl'); merges=JL(d/'e21_merge.jsonl'); gc=J(d/'e21_gc.json')
    base_by={r['k']:r for r in base}; base_lat=[(r['base_record']-r['tcap'])*1000 for r in base if r.get('base_record') is not None]
    complete=[r for r in aux if r.get('completed') is True and r.get('merge_done') is not None]
    final_lat=[(r['merge_done']-r['tcap'])*1000 for r in complete]
    planned_final=[(r['merge_done']-rows[r['k']]['scheduled_t'])*1000 for r in complete if r['k'] in rows]
    detection=[(r['det_done']-r['tcap'])*1000 for r in aux if r.get('det_done') is not None]
    det_work=[r['det_ms'] for r in aux if r.get('det_ms') is not None]
    decode=[r['decode_ms'] for r in aux if r.get('decode_status')=='completed']
    merge_ms=[r['merge_ms'] for r in aux if r.get('merge_ms') is not None]
    det_wait=[r['det_queue_wait_ms'] for r in aux if r.get('det_queue_wait_ms') is not None]
    dec_wait=[r['decode_queue_wait_ms'] for r in aux if r.get('decode_queue_wait_ms') is not None]
    transfer=[r.get('det_timing',{}).get('transfer_ms') for r in aux if r.get('det_timing')]
    in_gaps=[(rows[k]['tcap']-rows[k-1]['tcap'])*1000 for k in range(1,4337) if rows.get(k,{}).get('tcap') is not None and rows.get(k-1,{}).get('tcap') is not None]
    late=[rows[k]['lateness_ms'] for k in rows if rows[k].get('lateness_ms') is not None]
    read=[(r['read_end']-r['read_start'])*1000 for r in inputs if r.get('read_end') is not None and r.get('read_start') is not None]
    read_wait=[(r['tcap']-r['read_end'])*1000 for r in inputs if r.get('tcap') is not None and r.get('read_end') is not None]
    slot_delay=[(r['slot_handoff']-r['tcap'])*1000 for r in inputs if r.get('slot_handoff') is not None and r.get('tcap') is not None]
    since_slot=[(rows[k]['read_start']-rows[k-1]['slot_handoff'])*1000 for k in range(1,4337) if rows.get(k,{}).get('read_start') is not None and rows.get(k-1,{}).get('slot_handoff') is not None]
    scheduled_keys=list(range(0,4337,5)); scheduled_gaps=[(rows[b]['tcap']-rows[a]['tcap'])*1000 for a,b in zip(scheduled_keys,scheduled_keys[1:]) if rows.get(a,{}).get('tcap') is not None and rows.get(b,{}).get('tcap') is not None]
    detected={r['k']:r['det_started'] for r in aux if r.get('det_started') is not None}; det_gaps=[(detected[b]-detected[a])*1000 for a,b in zip(scheduled_keys,scheduled_keys[1:]) if a in detected and b in detected]
    missing_base=sorted(set(range(4337))-set(base_by)); missing_aux=sorted(set(scheduled_keys)-{r['k'] for r in aux if r.get('tcap') is not None})
    over100=[{'k':k,'gap_ms':(rows[k]['tcap']-rows[k-1]['tcap'])*1000} for k in range(1,4337) if rows.get(k,{}).get('tcap') is not None and rows.get(k-1,{}).get('tcap') is not None and (rows[k]['tcap']-rows[k-1]['tcap'])*1000>100]
    aux_status=Counter(r['status'] for r in aux)
    gc_runs=gc_intervals(gc); read_overlap=[]; late_overlap=[]; aux_overlap=[]
    for z in gc_runs:
        for k,r in rows.items():
            if r.get('read_start') is not None and z['start']<=r['read_end'] and r['read_start']<=z['end']: read_overlap.append(k)
            if r.get('lateness_ms',0)>100 and z['start']<=r.get('slot_handoff',r.get('tcap')) and r.get('read_start',math.inf)<=z['end']:late_overlap.append(k)
        for x in aux:
            if x.get('det_started') is not None and z['start']<=x.get('merge_done',x.get('det_done',z['end'])) and x['tcap']<=z['end']:aux_overlap.append(x['k'])
    finalpath=d/'e21_final_obs.json'; final_obs=J(finalpath)
    by_key=Counter((text,int(x[0])) for text,vals in final_obs.items() for x in vals)
    dup_groups=[dict(text=t,k=k,count=n) for (t,k),n in sorted(by_key.items()) if n>1]
    obs_count=sum(by_key.values()); unique_count=len(by_key)
    # Existing metrics consume all frame/center rows; no center is overwritten here.
    post=OUT/'posthoc'/slot['cfg']; post.mkdir(parents=True,exist_ok=True)
    cmds=[([sys.executable,'-I',str(ROOT/'exp/nd_order.py'),'--obs',str(finalpath),'--motion',str(d/'motion.csv'),'--out',str(post/'nd')],'nd.log'),
          ([sys.executable,'-I',str(ROOT/'exp/order_eval.py'),'--codes',str(post/'nd_codes.json'),'--out',str(post/'order.json')],'order.log')]
    for cmd,name in cmds:
        p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
        (post/name).write_text(p.stdout+p.stderr,encoding='utf-8')
        if p.returncode: raise RuntimeError(f'{slot["cfg"]} {name}: {p.stderr[-1200:]}')
    p=subprocess.run([sys.executable,'-I',str(ROOT/'exp/shelf_assign.py'),'--obs',str(post/'nd_obs.json'),'--out',str(post/'shelf.json')],cwd=ROOT,capture_output=True,text=True)
    (post/'shelf.log').write_text(p.stdout+p.stderr,encoding='utf-8')
    if p.returncode: raise RuntimeError(f'{slot["cfg"]} shelf: {p.stderr[-1200:]}')
    p=subprocess.run([sys.executable,'-I',str(ROOT/'exp/inventory_metrics.py'),str(post/'shelf.json')],cwd=ROOT,capture_output=True,text=True)
    if p.returncode: raise RuntimeError(f'{slot["cfg"]} inventory: {p.stderr[-1200:]}')
    inventory=next(iter(json.loads(p.stdout)['runs'].values()))
    import e20_analyze as E20
    candidates=[]
    for r in merges:
        for c in r['candidates']:candidates.append(dict(k=r['k'],text=c['text'],c=c['c'],box=c['box'],roi=c.get('roi',c['box'])))
    safety=E20.safety_eval(d,finalpath,candidates)
    import e13_report as E13
    ctx=E13.Ctx(); located={text for text,vs in final_obs.items() if text in GT and any(ctx.li.place(int(k),[x,y],text)[0]=='맞음' for k,x,y in vs)}
    # Compare baseline CPU observations as a multiset, preserving every center.
    base_sig=obs_multiset(d/'base_obs.json'); fixed_sig=obs_multiset(BASE/'obs.json')
    base_exact=base_sig==fixed_sig
    motion_exact=(d/'motion.csv').read_bytes()==(BASE/'motion.csv').read_bytes()
    return dict(cfg=slot['cfg'],queue_limit=slot['queue'],run_dir=slot['run_dir'],status=slot['status'],
      timing={'input_read_ms':dist(read),'read_end_to_tcap_ms':dist(read_wait),'tcap_to_slot_handoff_ms':dist(slot_delay),
              'since_previous_slot_to_read_ms':dist(since_slot),'input_arrival_interval_ms':dist(in_gaps),'scheduled_lateness_ms':dist(late),
              'base_tcap_to_complete_ms':dist(base_lat),'summary_base_lag_ms':{'n':s.get('decode_calls'), 'p95_ms':s.get('lag_p95_ms'),'p99_ms':s.get('lag_p99_ms'),'max_ms':max((float(x['lag']) for x in CSV(d/'frames.csv')),default=None)},
              'scheduled_t_to_merge_ms':dist(planned_final),'tcap_to_detection_complete_ms':dist(detection),'detection_work_ms':dist(det_work),
              'detection_queue_wait_ms':dist(det_wait),'transfer_ms':dist(transfer),'decode_cpu_ms':dist(decode),'decode_queue_wait_ms':dist(dec_wait),'merge_ms':dist(merge_ms),
              'final_tcap_to_merge_ms':dist(final_lat),'scheduled_key_arrival_intervals_ms':dist(scheduled_gaps),'scheduled_key_detection_start_intervals_ms':dist(det_gaps),
              'arrival_interval_over_100ms':over100,'scheduled_missing_tcap_pairs':sum(rows.get(a,{}).get('tcap') is None or rows.get(b,{}).get('tcap') is None for a,b in zip(scheduled_keys,scheduled_keys[1:])),
              'detection_start_missing_pairs':sum(a not in detected or b not in detected for a,b in zip(scheduled_keys,scheduled_keys[1:]))},
      completeness={'input_rows':len(inputs),'input_read_complete':sum(r.get('read_end') is not None for r in inputs),'base_expected':4337,'base_completed':len(base),'base_missing_keys':missing_base,
         'base_duplicate_keys':e.get('base_duplicate_keys',[]),'scheduled_expected':868,'sidecar_rows':len(aux),'sidecar_submitted':sum(r.get('tcap') is not None for r in aux),
         'detection_completed':sum(r.get('det_done') is not None for r in aux),'decode_completed':sum(r.get('decode_status')=='completed' for r in aux),
         'merge_completed':len(complete),'sidecar_status_counts':dict(aux_status),'missing_scheduled_keys':missing_aux,
         'dropped_decode_queue_keys':[r['k'] for r in aux if r['status']=='dropped_decode_queue'],
         'dropped_detection_queue_keys':[r['k'] for r in aux if r['status']=='dropped_detection_queue'],
         'error_keys':{stage:[r['k'] for r in aux if r.get('status')==f'error_{stage}'] for stage in ('detection','decode','merge')},
         'incomplete_keys':[r['k'] for r in aux if r['status']=='incomplete'],'duplicate_requests':len(aux)-len({r['k'] for r in aux}),
         'queue_limit':e['decode_queue_limit'],'decode_queue_high_water':e['decode_queue_high_water'],'detector_queue_high_water':e['detector_queue_max'],
         'total_detection_boxes':sum(r.get('boxes',0) for r in aux),'total_decoded_candidates':sum(r.get('decoded_candidates',0) for r in aux),
         'total_merged_outputs':sum(r.get('accepted',0) for r in aux if r.get('completed')),'error_count':e['error_count']},
      input_diagnostics={'over_100ms_arrival_keys':[r['k'] for r in over100],'gc_intervals':gc_runs,'gc_collection_count':sum(x['phase']=='start' for x in gc.get('rows',[])),
         'gc_overlapping_read_keys':sorted(set(read_overlap)),'gc_overlapping_late_keys':sorted(set(late_overlap)),'gc_overlapping_sidecar_keys':sorted(set(aux_overlap)),
         'gc_enabled_before':gc.get('enabled_before'),'gc_enabled_after':gc.get('enabled_after'),'gc_threshold_before':gc.get('threshold_before'),'gc_threshold_after':gc.get('threshold_after'),
         'manual_gc':gc.get('manual')},
      books={'listed_read':inventory['listed_read'],'auto_located':len(located),'auto_located_target':296,
         'pair_agreement':inventory['pair_agreement'],'misplacement_recall_proxy':inventory['misplacement_recall_proxy'],'known_move_detected':inventory['known_move_detected'],
         'video_absence_recall':inventory['video_absence_recall'],'false_alert_rate':inventory['false_alert_rate'],'false_share_of_alerts':inventory['false_share_of_alerts'],
         'other_shelf':inventory['other_shelf'],'unlisted':inventory['unlisted'],'safety':safety,
         'observation_rows':obs_count,'unique_text_frame_pairs':unique_count,'multi_center_groups':dup_groups},
      base_observation_exact=base_exact,motion_exact=motion_exact,
      system={'proc_fps':s['proc_fps'],'base_p95_ms':s['lag_p95_ms'],'base_p99_ms':s['lag_p99_ms'],'job_drop':s['job_drop'],
              'drops':s['dropped'],'tj_max_c':s['tj_max'],'oc_events':s['oc_events'],'cpu_s_per_video_s':e['cpu_s_per_video_s'],
              'mean_power_w':s['power_mean_w'],'peak_memory_mib':s['ram_peak_mb']})

def pair(a,b,label=None):
    aa=JL(ROOT/a['run_dir']/'e21_aux.jsonl')
    bb=JL(ROOT/b['run_dir']/'e21_aux.jsonl'); da={r['k']:r for r in aa}; db={r['k']:r for r in bb}
    keys=sorted(set(da)&set(db)); same=True; mismatches=[]
    for k in keys:
        x,y=da[k],db[k]
        ok=(sig_boxes(x)==sig_boxes(y) and sig_decode(x)==sig_decode(y) and x.get('status')==y.get('status')=='completed')
        if not ok:mismatches.append(k)
    if len(keys)!=868 or mismatches:return dict(pair=label or [a['cfg'],b['cfg']],comparable=False,shared_keys=len(keys),mismatch_keys=mismatches[:50],mismatch_count=len(mismatches),B_minus_A_ms=None)
    la={r['k']:(r['merge_done']-r['tcap'])*1000 for r in bb}; lb={r['k']:(r['merge_done']-r['tcap'])*1000 for r in aa}
    diff=[la[k]-lb[k] for k in keys]
    return dict(pair=label or [a['cfg'],b['cfg']],comparable=True,shared_keys=len(keys),B_minus_A_ms=dist(diff),median_B_minus_A_ms=float(np.median(diff)))

def main():
    slots=[json.loads(x) for x in (OUT/'slots.jsonl').read_text().splitlines() if x.strip()]
    order=[x['cfg'] for x in slots]
    if order!=['e21_A1','e21_B1','e21_B2','e21_A2']: raise SystemExit(f'wrong E21 run order: {order}')
    rows={s['cfg']:run(s) for s in slots}
    by={s['cfg']:s for s in slots}; pairs=[pair(by['e21_A1'],by['e21_B1']),pair(by['e21_A2'],by['e21_B2'],['e21_B2','e21_A2'])]
    realtime={}
    for cfg,r in rows.items():
        c=r['completeness'];t=r['timing']; realtime[cfg]=(round(r['system']['proc_fps'])==30 and r['system']['base_p95_ms']<=80 and r['system']['job_drop']==0 and r['system']['drops']==0
          and c['base_completed']==4337 and not c['base_missing_keys'] and c['sidecar_submitted']==868 and c['detection_completed']==c['decode_completed']==c['merge_completed']==868
          and not any(c['sidecar_status_counts'].get(x,0) for x in ('dropped_detection_queue','dropped_decode_queue','incomplete','input_missing','error_detection','error_decode','error_merge'))
          and t['final_tcap_to_merge_ms']['p95_ms'] is not None and t['final_tcap_to_merge_ms']['p95_ms']<=500
          and r['base_observation_exact'] and r['motion_exact'] and r['input_diagnostics']['gc_enabled_before'] is True and r['input_diagnostics']['gc_enabled_after'] is True)
    sets={arm:[realtime[f'e21_{arm}{i}'] for i in (1,2)] for arm in ('A','B')}
    result=dict(status='complete',order=order,rows=rows,pairs=pairs,realtime=realtime,sets={k:dict(pass_2_of_2=all(v),runs=v) for k,v in sets.items()},
       decision='A' if all(sets['A']) and all(sets['B']) else 'B' if all(sets['B']) and not all(sets['A']) else 'A' if all(sets['A']) and not all(sets['B']) else 'no realtime-qualified queue',
       note='Workload-mismatched pairs are not compared; 100 ms is diagnostic, P95 limits govern; no causal claim from GC overlap.')
    (OUT/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    lines=['# E21 YOLO decode queue — saved-run analysis','',f"- Status: `{result['status']}`; run order: {' → '.join(order)}.",f"- Realtime-qualified queue: **{result['decision']}**. E20b remains stopped; E21 is separate diagnostics.",'',
      '| Run | Queue | Base P95/P99 ms | Final P95/P99 ms | 500 ms exceed | Base complete | Decode/merge | Queue max | Realtime | Auto located / 296 | Safety unresolved |','|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|']
    for cfg,r in rows.items():
        c,t=r['completeness'],r['timing']; ex=sum(1 for x in JL(ROOT/r['run_dir']/'e21_aux.jsonl') if x.get('completed') and x.get('latency_ms',0)>500)
        safety=r['books']['safety']
        lines.append(f"| {cfg} | {r['queue_limit']} | {r['system']['base_p95_ms']:.2f}/{r['system']['base_p99_ms']:.2f} | {t['final_tcap_to_merge_ms']['p95_ms'] or float('nan'):.2f}/{t['final_tcap_to_merge_ms']['p99_ms'] or float('nan'):.2f} | {ex} | {c['base_completed']}/4337 | {c['decode_completed']}/{c['merge_completed']} | {c['decode_queue_high_water']}/{r['queue_limit']} | {realtime[cfg]} | {r['books']['auto_located']}/296 | {safety['unresolved_units']} |")
    lines+=['','## Input and queue diagnosis','']
    for cfg,r in rows.items():
        td=r['timing']; c=r['completeness']; inp=r['input_diagnostics']
        lines.append(f"- **{cfg}**: input tcap interval P95/P99/max {td['input_arrival_interval_ms']['p95_ms']:.2f}/{td['input_arrival_interval_ms']['p99_ms']:.2f}/{td['input_arrival_interval_ms']['max_ms']:.2f} ms; {len(td['arrival_interval_over_100ms'])} gaps >100ms. Scheduled-arrival intervals P95/P99/max {td['scheduled_key_arrival_intervals_ms']['p95_ms']:.2f}/{td['scheduled_key_arrival_intervals_ms']['p99_ms']:.2f}/{td['scheduled_key_arrival_intervals_ms']['max_ms']:.2f} ms; detector-start intervals {td['scheduled_key_detection_start_intervals_ms']['p95_ms'] if td['scheduled_key_detection_start_intervals_ms']['p95_ms'] is not None else 'n/a'} ms. Base missing {c['base_missing_keys'][:20]}; queue drops decode {c['dropped_decode_queue_keys']}, detection {c['dropped_detection_queue_keys']}; incomplete {c['incomplete_keys'][:20]}.")
        lines.append(f"  Stage P95/P99/max ms: read {td['input_read_ms']['p95_ms']:.2f}/{td['input_read_ms']['p99_ms']:.2f}/{td['input_read_ms']['max_ms']:.2f}; det {td['detection_work_ms']['p95_ms']:.2f}/{td['detection_work_ms']['p99_ms']:.2f}/{td['detection_work_ms']['max_ms']:.2f}; transfer {td['transfer_ms']['p95_ms']:.2f}/{td['transfer_ms']['p99_ms']:.2f}/{td['transfer_ms']['max_ms']:.2f}; decode {td['decode_cpu_ms']['p95_ms']:.2f}/{td['decode_cpu_ms']['p99_ms']:.2f}/{td['decode_cpu_ms']['max_ms']:.2f}; decode queue wait {td['decode_queue_wait_ms']['p95_ms']:.2f}/{td['decode_queue_wait_ms']['p99_ms']:.2f}/{td['decode_queue_wait_ms']['max_ms']:.2f}; merge {td['merge_ms']['p95_ms']:.2f}/{td['merge_ms']['p99_ms']:.2f}/{td['merge_ms']['max_ms']:.2f}.")
        lines.append(f"  GC overlaps: input read keys {inp['gc_overlapping_read_keys'][:20]}, >100ms-late keys {inp['gc_overlapping_late_keys'][:20]}; overlap is temporal only, not causal.")
    lines+=['','## Paired queue comparison','']
    for p in pairs:lines.append(f"- {p['pair']}: comparable={p['comparable']}; shared keys={p['shared_keys']}; mismatches={p.get('mismatch_count',0)}; B−A={p.get('B_minus_A_ms')}.")
    lines+=['','## Shelf and safety','']
    for cfg,r in rows.items():
        b=r['books'];lines.append(f"- **{cfg}**: listed {b['listed_read']}, auto-located {b['auto_located']}/296, order {b['pair_agreement']['count']}/{b['pair_agreement']['total']} ({100*b['pair_agreement']['rate']:.3f}%), misplacement proxy {b['misplacement_recall_proxy']['count']}/{b['misplacement_recall_proxy']['total']}, video absence {b['video_absence_recall']['count']}/{b['video_absence_recall']['total']}, false alerts {b['false_alert_rate']['count']}/{b['false_alert_rate']['total']}, unresolved safety units {b['safety']['unresolved_units']}; center-preserving observations {b['observation_rows']} rows / {b['unique_text_frame_pairs']} text-frame pairs ({len(b['multi_center_groups'])} multi-center groups).")
    lines+=['','Output rows and full denominators are in `analysis.json`; per-run raw timestamps, stage records and shelf artifacts are kept in each `results/exp/e21_*/` directory.','']
    (OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'status':result['status'],'decision':result['decision'],'realtime':realtime,'pairs':pairs},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
