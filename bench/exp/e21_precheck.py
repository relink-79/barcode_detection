#!/usr/bin/env python3
"""E21 queue preparation replay on original frames 1150..1449."""
import gc
import hashlib
import json
import threading
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'exp'))
import cv2
import numpy as np

import e21_aux as Q
from e16a_cache import merge_frame
from e20_aux import E20Aux
VIDEO = ROOT.parent / 'barcode-reader/video/camera-20261126-204150-617198.avi'
ENGINE = ROOT/'engines/yolom_960_fp16.engine'
BASE_RUN = ROOT/'results/exp/e20_20a_G0/rep1-20261220-054359'
OUT = ROOT/'results/e21/precheck'
START, END = 1150, 1449


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_replay(limit):
    tag=f'queue_{limit}'
    out=OUT/tag
    if out.exists(): raise RuntimeError(f'precheck output exists: {out}')
    out.mkdir(parents=True)
    cap=cv2.VideoCapture(str(VIDEO))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==4337
    ok,first=cap.read(); assert ok and first.shape==(1080,1920,3)
    assert cap.set(cv2.CAP_PROP_POS_FRAMES,START)
    assert int(cap.get(cv2.CAP_PROP_POS_FRAMES))==START
    base_obs=json.load(open(BASE_RUN/'base_obs.json'))
    points={}
    for text,rows in base_obs.items():
        for k,x,y in rows: points.setdefault(int(k),[]).append((text,[float(x),float(y)]))
    manager=Q.E21Aux('assist',0,str(ENGINE),first,1920,1080,4337,out,limit)
    manager.prepare()
    assert manager.gc_enabled_before and gc.isenabled()
    t0=time.perf_counter(); seen=[]
    for k in range(START,END+1):
        a=time.perf_counter(); ok,frame=cap.read(); b=time.perf_counter()
        assert ok and frame is not None, f'original frame {k} unreadable'
        expected=t0+(k-START)/30
        if expected>time.perf_counter(): time.sleep(expected-time.perf_counter())
        tcap=time.perf_counter()
        assert frame.shape==(1080,1920,3)
        manager.input_rows[k].update(read_start=a,read_end=b,tcap=tcap,scheduled_t=expected,
                                     lateness_ms=(tcap-expected)*1000,scheduled_aux=(k%5==0))
        if k%5==0: manager.submit(k,tcap,frame)
        # Fixed CPU observations from E20 are used only as merge inputs; k=1230 intentionally has none.
        if k!=1230: manager.base_done(k,tcap,points.get(k,[]),time.perf_counter())
        manager.input_rows[k]['slot_handoff']=time.perf_counter()
        seen.append(k)
    cap.release()
    summary=manager.finish()
    assert not any(cb is manager.gc_callback for cb in gc.callbacks)
    assert seen==list(range(START,END+1))
    assert summary['decode_queue_limit']==limit and summary['decode_queue_high_water']<=limit and summary['error_count']==0
    assert summary['input_rows']==4337 and summary['gc_enabled_before'] and summary['gc_enabled_after']
    aux=[json.loads(x) for x in open(out/'e21_aux.jsonl')]
    sched=[r for r in aux if START<=r['k']<=END and r['k']%5==0]
    assert len(sched)==60 and all(r.get('tcap') is not None for r in sched)
    assert all(r.get('det_started') or r.get('status') in ('dropped_detection_queue','error_detection') for r in sched)
    return dict(limit=limit,frames=len(seen),first=seen[0],last=seen[-1],expected_keys=[r['k'] for r in sched],
                submitted=sum(r.get('tcap') is not None for r in sched),completed=sum(r.get('completed') is True for r in sched),
                statuses={s:sum(r['status']==s for r in sched) for s in sorted({r['status'] for r in sched})},
                decode_queue_high_water=summary['decode_queue_high_water'],decode_queue_limit=limit,
                maximum_transitions=len(manager.decode_q.transitions),base_missing=[k for k in range(START,END+1) if k not in {r['k'] for r in manager.base_rows}],
                original_frames_verified=True,run_dir=str(out.relative_to(ROOT)))


def regression():
    Q.run_self_checks()
    base=E20Aux('c',0,'unused',np.zeros((1080,1920,3),dtype=np.uint8),1920,1080,4337,OUT/'default_check')
    assert base.decode_q.maxsize==1
    # Inject a decode-stage exception through the worker and require an explicit failure record.
    manager=Q.E21Aux('assist',0,str(ENGINE),np.zeros((1080,1920,3),dtype=np.uint8),1920,1080,4337,OUT/'failure_injection',1)
    manager.requests[1150].update(tcap=1.0,status='queued_decoding',det_done=1.0)
    manager.decode_q.put_nowait((1150,1.0,manager.first,[],1.0,{}))
    ready=threading.Event()
    original_decode=Q.decode_boxes
    def injected_error(*_args): raise RuntimeError('E21 injected decode fault')
    Q.decode_boxes=injected_error
    worker=threading.Thread(target=manager._decode_loop,args=(ready,)); worker.start()
    try:
        assert ready.wait(120)
        manager.decode_q.put(None,timeout=30)
        worker.join(120)
    finally:
        Q.decode_boxes=original_decode
    assert not worker.is_alive() and manager.requests[1150]['status']=='error_decode' and manager.requests[1150]['decode_status']=='error'
    assert any(x['k']==1150 and x['stage']=='decode' and x['status']=='error' for x in manager.stage_rows)
    # Reverse arrival/completion order must still merge by original key.
    merger=Q.E21Aux('assist',0,str(ENGINE),np.zeros((1080,1920,3),dtype=np.uint8),1920,1080,4337,OUT/'reverse_merge',1)
    th=threading.Thread(target=merger._merge_loop); th.start()
    candidates=lambda k,x:[dict(k=k,text='0224095',c=[x,100.0],box=[x-10,90,x+10,110],roi=[x-10,90,x+10,110],source='test')]
    for k,x in ((1160,300.0),(1155,200.0)):
        merger.requests[k].update(tcap=1.0,status='decoded_wait_merge')
        merger.events.put(('aux',dict(k=k,tcap=1.0,boxes=[],candidates=candidates(k,x),detail=[],det_done=1.1,decode_started=1.2,decode_done=1.3,decode_ms=1.0,det_timing={})))
        merger.events.put(('base',dict(k=k,tcap=1.0,points=[],done=1.4)))
    merger.events.put(('stop',None)); th.join(5)
    assert not th.is_alive() and sorted(merger.merges)==[1155,1160]
    assert Q.decode_boxes(np.zeros((1080,1920,3),dtype=np.uint8),[],None)==([],[])
    # The same fixed base/candidate input is merged twice; output and both separated centers must survive.
    fixed_base=[('0224095',[100.0,100.0])]
    fixed_aux=[dict(k=1300,text='0224095',c=[200.0,170.0],box=[190,160,210,180],roi=[190,160,210,180],source='precheck'),
               dict(k=1300,text='0224095',c=[350.0,100.0],box=[340,90,360,110],roi=[340,90,360,110],source='precheck')]
    a,sa=merge_frame(fixed_base,fixed_aux); b,sb=merge_frame(fixed_base,list(reversed(fixed_aux)))
    sig=lambda xs: sorted((x['text'],tuple(round(v,3) for v in x['c'])) for x in xs)
    assert sig(a)==sig(b) and len([x for x in a if x['text']=='0224095'])==2
    return dict(queue_overflow_expected={str(n):{'limit':n,'high_water':n,'overflow_rejected':True} for n in (1,4)},
                default_decode_queue_limit=base.decode_q.maxsize,fixed_merge_order_independent=True,
                duplicate_centers_preserved=2,empty_decode_success_semantics='empty candidates is a completed decode',
                base_missing_test_key=1230,failed_decode_injection='worker exception was recorded as error_decode with a stage event',
                reverse_completion_order_tested=True,empty_decode_success=True)


def main():
    global OUT
    precheck_root=ROOT/'results/e21/precheck'
    attempts=ROOT/'results/e21/precheck_attempts.jsonl'
    attempt_n=(len(attempts.read_text().splitlines()) if attempts.exists() else 0)+1
    OUT=precheck_root/f'attempt_{attempt_n:02d}'
    if not VIDEO.is_file() or not ENGINE.is_file() or not BASE_RUN.is_dir(): raise SystemExit('E21 input or E20 base observations are missing')
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'precheck.json').exists(): raise SystemExit('E21 precheck already exists; preserving it')
    reg=regression()
    runs=[run_replay(n) for n in (1,4)]
    rec=dict(status='ready',plan_sha256=sha(ROOT/'plans/E21_yolo_decode_queue_20261220.md'),
             video_sha256=sha(VIDEO),engine_sha256=sha(ENGINE),
             base_obs_sha256=sha(BASE_RUN/'base_obs.json'),segment={'first':START,'last':END,'frames':300,'scheduled_keys':60},
             regression=reg,runs=runs,
             check='Real YOLO/decode queues and merge on actual frames; base observation inputs held fixed from saved E20 G0 output, with k=1230 intentionally missing.')
    (OUT/'precheck.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(rec,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
