#!/usr/bin/env python3
"""E22 mock audit and actual 300-frame queue preparation for offsets 1 and 2."""
import gc,hashlib,json,threading,time,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'exp'))
import cv2,numpy as np
import e21_aux as Q
from e20_aux import E20Aux
from e16a_cache import merge_frame
from e22_audit import N,ORDER,expected_keys,key_audit,completion_audit,final_latencies
VIDEO=ROOT.parent/'barcode-reader/video/camera-20261126-204150-617198.avi'
ENGINE=ROOT/'engines/yolom_960_fp16.engine'
G0=ROOT/'results/exp/e20_20a_G0/rep1-20261220-054359'
OUT=ROOT/'results/e22/precheck'
START,END=1150,1449

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def mock_audits():
    sets={s:expected_keys(s) for s in range(5)}
    assert [len(sets[s]) for s in range(5)]==[868,868,867,867,867]
    assert sets[1][-1]==4336 and sets[2][-1]==4332
    assert len(set().union(*(set(v) for v in sets.values())))==N
    assert all(not (set(sets[a])&set(sets[b])) for a in range(5) for b in range(a))
    for s in (1,2):
        aux=[dict(k=k,det_done=2.0,decode_status='completed',completed=True,merge_done=2.2,status='completed') for k in sets[s]]
        c=completion_audit(aux,s)
        assert c['submitted']['exact'] and all(v['exact'] for v in c['stages'].values())
        # A normal empty decode is still a successful completed request.
        aux[0].update(decoded_candidates=0,decode_empty=True)
        assert completion_audit(aux,s)['stages']['decode']['exact']
        inputs=[dict(k=k,tcap=1.0,scheduled_t=1.0,base_record=1.06) for k in range(N)]
        vals,missing=final_latencies(inputs,aux,s)
        assert len(vals)==N and not missing and len([x for x in vals if x[0] in set(sets[s])])==len(sets[s])
    # Same row count cannot hide a wrong offset, a duplicate replacing a missing key, or the last frame.
    s=1; wanted=sets[s]
    wrong=[dict(k=k) for k in wanted[:-1]+[4335]]
    assert len(wrong)==len(wanted) and not key_audit(wrong,s)['exact']
    duplicate=[dict(k=k) for k in wanted]; duplicate[-1]=dict(k=wanted[-2])
    assert not key_audit(duplicate,s)['exact'] and key_audit(duplicate,s)['duplicates']
    assert not key_audit([dict(k=k) for k in wanted if k!=4336],s)['exact']
    try: expected_keys(5); raise AssertionError('bad offset accepted')
    except ValueError: pass
    # A timestamp-only row is not a completion record; a logged queue rejection is a valid measured failure.
    broken=[dict(k=k,det_done=2.0,decode_status='completed',completed=True,merge_done=2.2,status='completed') for k in wanted]
    broken[0]={'k':wanted[0],'status':'completed'}
    assert not completion_audit(broken,s)['stages']['detection']['exact']
    dropped=[dict(k=k,det_done=2.0,decode_status='completed',completed=True,merge_done=2.2,status='completed') for k in wanted]
    dropped[0]=dict(k=wanted[0],det_done=2.0,status='dropped_decode_queue')
    assert completion_audit(dropped,s)['stages']['detection']['exact'] and not completion_audit(dropped,s)['stages']['decode']['exact']
    # Normal preparation retains base k=1230; the missing-base injection is separate below.
    assert 1230 in set(range(N))
    b=[('0224095',[100.0,100.0])]
    a=[dict(k=1300,text='0224095',c=[200.0,170.0],box=[190,160,210,180],roi=[190,160,210,180],source='mock'),
       dict(k=1300,text='0224095',c=[350.0,100.0],box=[340,90,360,110],roi=[340,90,360,110],source='mock')]
    x,_=merge_frame(b,a); y,_=merge_frame(b,list(reversed(a)))
    sig=lambda xs:sorted((z['text'],tuple(round(v,3) for v in z['c'])) for z in xs)
    assert sig(x)==sig(y) and len(x)==2
    # Explicitly inject a decoded request without base k=1230: it must remain unmerged, not vanish as success.
    mgr=Q.E21Aux('assist',0,'unused',np.zeros((1080,1920,3),np.uint8),1920,1080,N,OUT/'missing_1230_injection',4)
    th=threading.Thread(target=mgr._merge_loop); th.start()
    mgr.events.put(('aux',dict(k=1230,tcap=1.0,boxes=[],candidates=a,detail=[],det_done=1.1,decode_started=1.2,decode_done=1.3,decode_ms=1.0,det_timing={})))
    mgr.events.put(('stop',None)); th.join(5)
    assert not th.is_alive() and 1230 not in mgr.merges
    return dict(offset_keys={str(s):dict(n=len(sets[s]),first=sets[s][0],last=sets[s][-1]) for s in range(5)},
       partition_disjoint_and_complete=True,mock_4337_stage_and_final_denominators={str(s):len(sets[s]) for s in (1,2)},
       wrong_same_count_rejected=True,duplicate_replacing_missing_rejected=True,last_4336_checked=True,bad_offset_rejected=True,
       timestamp_only_not_complete=True,empty_decode_is_success=True,queue_drop_is_logged_failure=True,
       duplicate_centers_preserved=True,normal_base_includes_1230=True,missing_1230_injected_separately=True)

def run_replay(offset,target):
    dest=target/f'actual_s{offset}'
    if dest.exists(): raise RuntimeError(f'precheck replay exists: {dest}')
    dest.mkdir(parents=True)
    cap=cv2.VideoCapture(str(VIDEO))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==N
    ok,first=cap.read(); assert ok and first.shape==(1080,1920,3)
    assert cap.set(cv2.CAP_PROP_POS_FRAMES,START) and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==START
    base_obs=json.loads((G0/'base_obs.json').read_text()); points={}
    for text,rows in base_obs.items():
        for k,x,y in rows: points.setdefault(int(k),[]).append((text,[float(x),float(y)]))
    manager=Q.E21Aux('assist',offset,str(ENGINE),first,1920,1080,N,dest,4)
    manager.prepare(); assert manager.gc_enabled_before and gc.isenabled()
    t0=time.perf_counter(); seen=[]; scheduled=[]
    for k in range(START,END+1):
        a=time.perf_counter(); ok,frame=cap.read(); b=time.perf_counter()
        assert ok and frame is not None and frame.shape==(1080,1920,3),f'frame {k} unavailable'
        expected=t0+(k-START)/30
        if expected>time.perf_counter(): time.sleep(expected-time.perf_counter())
        tcap=time.perf_counter()
        manager.input_rows[k].update(read_start=a,read_end=b,tcap=tcap,scheduled_t=expected,
             lateness_ms=(tcap-expected)*1000,scheduled_aux=(k%5==offset))
        if k%5==offset: manager.submit(k,tcap,frame); scheduled.append(k)
        manager.base_done(k,tcap,points.get(k,[]),time.perf_counter())
        manager.input_rows[k]['slot_handoff']=time.perf_counter(); seen.append(k)
    cap.release(); summary=manager.finish()
    assert manager.decode_q.high_water<=4 and not summary['errors'] and 1230 in {r['k'] for r in manager.base_rows}
    assert not any(cb is manager.gc_callback for cb in gc.callbacks)
    aux=[json.loads(x) for x in (dest/'e21_aux.jsonl').read_text().splitlines()]
    sched=[r for r in aux if START<=r['k']<=END and r['k']%5==offset]
    assert seen==list(range(START,END+1)) and scheduled==expected_segment(offset)
    assert len(sched)==60 and all(r.get('tcap') is not None for r in sched)
    rec=dict(offset=offset,frames=len(seen),first=seen[0],last=seen[-1],scheduled_keys=scheduled,
       submitted=sum(r.get('tcap') is not None for r in sched),detection_completed=sum(r.get('det_done') is not None for r in sched),
       decode_completed=sum(r.get('decode_status')=='completed' for r in sched),merge_completed=sum(r.get('completed') is True for r in sched),
       statuses=dict(Counter(r['status'] for r in sched)),queue_high_water=summary['decode_queue_high_water'],queue_limit=4,
       base_rows=len([r for r in manager.base_rows if START<=r['k']<=END]),base_k1230_complete=True,
       input_timestamp_rows=sum(all(r.get(k) is not None for k in ('read_start','read_end','tcap','scheduled_t','slot_handoff')) for k,r in manager.input_rows.items() if START<=k<=END),
       gc_enabled_before=summary['gc_enabled_before'],gc_enabled_after=summary['gc_enabled_after'],run_dir=dest.relative_to(ROOT).as_posix())
    return rec

def expected_segment(offset): return [k for k in range(START,END+1) if k%5==offset]

def main():
    attempt_n=1
    while (OUT/f'attempt_{attempt_n:02d}').exists(): attempt_n+=1
    target=OUT/f'attempt_{attempt_n:02d}'; target.mkdir(parents=True,exist_ok=False)
    try:
        assert VIDEO.is_file() and ENGINE.is_file() and G0.is_dir()
        reg=mock_audits(); runs=[run_replay(s,target) for s in (1,2)]
        rec=dict(status='ready',plan_sha256=hashlib.sha256((ROOT/'plans/E22_yolo_offsets_20261220.md').read_bytes()).hexdigest(),
          video_sha256=sha(VIDEO),engine_sha256=sha(ENGINE),base_obs_sha256=sha(G0/'base_obs.json'),
          segment=dict(first=START,last=END,frames=300,scheduled_keys=60),regression=reg,runs=runs,
          check='Mocked full 4,337-key audit plus actual GPU YOLO/decode/merge replay for offsets 1 and 2; normal base data includes k=1230 and the missing-base case is separately injected.')
        (target/'precheck.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n')
        (OUT/'precheck_attempts.jsonl').open('a').write(json.dumps(dict(attempt=attempt_n,status='ready',path=target.relative_to(ROOT).as_posix()),ensure_ascii=False)+'\n')
        print(json.dumps(rec,ensure_ascii=False,indent=2))
    except Exception as ex:
        rec=dict(status='failed',attempt=attempt_n,error=f'{type(ex).__name__}: {ex}')
        (target/'precheck.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n')
        with (OUT/'precheck_attempts.jsonl').open('a') as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
        raise

if __name__=='__main__': main()
