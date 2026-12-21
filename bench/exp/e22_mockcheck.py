#!/usr/bin/env python3
"""Full-length synthetic E22 records through the live audit and report denominators."""
import csv,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; OUT=ROOT/'results/e22/precheck/mock_runs'; EXP=ROOT/'results/exp'
sys.path.insert(0,str(ROOT/'exp'))
from e22_audit import N,expected_keys
from e22_live import validate
from e22_analyze import denominator_summary

def j(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False)+'\n',encoding='utf-8')
def writejl(p,rows): Path(p).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')

def make_run(offset):
    cfg=f'e22_mock_s{offset}'; d=EXP/cfg/'rep1-mock'
    if d.exists(): raise RuntimeError(f'mock run path already exists: {d}')
    d.mkdir(parents=True)
    keys=expected_keys(offset); inputs=[]; base=[]; aux=[]; events=[]; frames=[]
    for k in range(N):
        t=1000.0+k/30
        inputs.append(dict(k=k,read_start=t-.004,read_end=t-.001,tcap=t,scheduled_t=t,lateness_ms=0,
           scheduled_aux=(k%5==offset),slot_handoff=t+.002,base_record=t+.060,base_complete=True))
        base.append(dict(k=k,tcap=t,base_record=t+.060,points=[])); events.append(dict(k=k,stage='base',status='completed',ended=t+.060)); frames.append(dict(k=k,lag=60))
    for k in keys:
        t=inputs[k]['tcap']; r=dict(k=k,tcap=t,status='completed',det_done=t+.070,det_started=t+.010,det_ms=60,
           decode_status='completed',decode_done=t+.100,decode_started=t+.080,decode_ms=20,decoded_candidates=0,decode_empty=True,
           merge_done=t+.200,completed=True,completed_at=t+.200,latency_ms=200,merge_ms=1,accepted=0,boxes=0,detection_boxes=[],decode_detail=[])
        aux.append(r)
        for stage,start,end in [('detection',t+.010,t+.070),('decode',t+.080,t+.100),('merge',t+.199,t+.200)]:
            events.append(dict(k=k,stage=stage,status='completed',started=start,ended=end,output_count=0))
    writej(d/'summary.json',dict(name=cfg,frames_total=N,processed=N,dropped=0,job_drop=0,proc_fps=30.0,lag_p95_ms=60.0,lag_p99_ms=70.0,tj_max=50,oc_events=0))
    writej(d/'e21_aux_summary.json',dict(mode='assist',offset=offset,decode_queue_limit=4,base_expected=N,base_missing_keys=[],input_rows=N,detector_queue_max=1,decode_queue_high_water=1,cpu_s_per_video_s=.1,error_count=0))
    writej(d/'e21_input_timing.json',inputs); writejl(d/'e21_base.jsonl',base); writejl(d/'e21_aux.jsonl',aux); writejl(d/'e21_stage_events.jsonl',events)
    writej(d/'e21_gc.json',dict(enabled_before=True,enabled_after=True,rows=[]))
    with (d/'frames.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['k','lag']);w.writeheader();w.writerows(frames)
    return cfg,d,inputs,base,aux,events,frames

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    results=[]
    for offset,want,last in ((1,868,4336),(2,867,4332)):
        cfg,d,inputs,base,aux,events,frames=make_run(offset)
        audit=validate(d,cfg,offset,mock=True)
        report=denominator_summary(inputs,aux,offset)
        assert audit['expected']==want and len(expected_keys(offset))==want and expected_keys(offset)[-1]==last
        assert report['final_expected']==N and report['final_completed']==N and not report['final_missing_keys']
        assert report['sidecar_expected']==want and report['final_latency']['n']==N
        # Empty decode remains a successful request through the same validator.
        assert validate(d,cfg,offset,mock=True)['completion']['stages']['decode']['exact']
        # Missing required timestamps are a measurement error, distinct from a recorded queue failure.
        p=d/'e21_input_timing.json'; old=p.read_text(); bad=json.loads(old); bad[0]['tcap']=None; writej(p,bad)
        try:
            try: validate(d,cfg,offset,mock=True); raise AssertionError('missing timestamp passed')
            except ValueError: pass
        finally: p.write_text(old)
        # A recorded decode queue rejection is a valid performance failure with complete audit fields.
        first=aux[0]; first.update(status='dropped_decode_queue',completed=False,decode_status=None,merge_done=None,completed_at=None,latency_ms=None)
        writejl(d/'e21_aux.jsonl',aux)
        events=[r for r in events if not (r['k']==first['k'] and r['stage'] in ('decode','merge'))]
        writejl(d/'e21_stage_events.jsonl',events)
        drop=validate(d,cfg,offset,mock=True)
        assert drop['completion']['status_counts']['dropped_decode_queue']==1
        # Missing k=1230 is separately recorded by the complete base ledger; it does not become an instrumentation error.
        bbase=[r for r in base if r['k']!=1230]; inputs[1230]['base_record']=None; inputs[1230]['base_complete']=False
        writejl(d/'e21_base.jsonl',bbase); writej(d/'e21_input_timing.json',inputs)
        e=j(d/'e21_aux_summary.json'); e['base_missing_keys']=[1230]; writej(d/'e21_aux_summary.json',e)
        frames=[r for r in frames if r['k']!=1230]
        with (d/'frames.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['k','lag']);w.writeheader();w.writerows(frames)
        s=j(d/'summary.json');s.update(processed=N-1,dropped=1);writej(d/'summary.json',s)
        missing=validate(d,cfg,offset,mock=True)
        assert missing['base_missing']==[1230]
        dest=OUT/cfg
        if dest.exists(): raise RuntimeError(f'mock archive already exists: {dest}')
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(d),str(dest))
        results.append(dict(offset=offset,expected_sidecar=want,last_scheduled_key=last,full_final_expected=N,
           full_final_completed=report['final_completed'],empty_decode_success=True,missing_timestamp_rejected=True,
           queue_drop_logged_as_valid_failure=True,missing_base_1230_logged_separately=True,archive=dest.relative_to(ROOT).as_posix()))
    rec=dict(status='passed',runs=results,checks='The full 4,337-input mock for s=1 and s=2 passed the production E22 live validator and report denominator function.')
    writej(ROOT/'results/e22/precheck/mock_report_checks.json',rec)
    print(json.dumps(rec,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
