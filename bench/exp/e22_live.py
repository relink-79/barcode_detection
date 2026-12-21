#!/usr/bin/env python3
"""E22 per-run integrity, instrumentation, environment and contamination gate."""
import argparse, csv, json, shutil, sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'results/e22'
sys.path.insert(0,str(ROOT/'exp'))
from e22_audit import N, expected_keys, key_audit, completion_audit
import e11_live as L11
import e15_live as L15

def j(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def jl(p): return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]

def validate(d, cfg, offset, avail=None, attempt=1, mock=False):
    d=Path(d).resolve(); exp=(ROOT/'results/exp').resolve()
    if not d.is_relative_to(exp) or d.parent.name != cfg: raise ValueError(f'run path is not isolated under cfg: {d}')
    s=j(d/'summary.json'); e=j(d/'e21_aux_summary.json'); inputs=j(d/'e21_input_timing.json')
    if not mock:
        ledger=jl(OUT/'order.jsonl'); cfgrows=[r for r in ledger if r.get('cfg')==cfg and r.get('offset')==offset and r.get('attempt')==attempt]
        if len(cfgrows)!=1: raise ValueError('actual invocation is absent or duplicated in the E22 order ledger')
        item=cfgrows[0]; conf=j(OUT/'config.json'); expected=dict(conf['run_args'],name=cfg,e20_offset=offset)
        if item.get('plan_sha256')!=conf.get('plan_sha256') or item.get('pos') not in range(1,6) or conf['order'][item['pos']-1]!=offset:
            raise ValueError('run order or approved plan hash does not match the attempt ledger')
        if item.get('command_config')!=expected or item.get('queue')!=4:
            raise ValueError('recorded invocation does not match the approved E21 B configuration')
    base=jl(d/'e21_base.jsonl'); aux=jl(d/'e21_aux.jsonl'); stage=jl(d/'e21_stage_events.jsonl')
    if not isinstance(inputs,list) or len(inputs)!=N: raise ValueError('input timing rows != 4337')
    if s.get('frames_total')!=N or s.get('name')!=cfg: raise ValueError('summary run name or frame total mismatch')
    if e.get('mode')!='assist' or e.get('offset')!=offset or e.get('decode_queue_limit')!=4 or e.get('base_expected')!=N:
        raise ValueError('actual E21 sidecar settings mismatch')
    in_keys=[int(r.get('k',-1)) for r in inputs]
    if in_keys!=list(range(N)): raise ValueError('input timing key order mismatch')
    if any(any(r.get(k) is None for k in ('read_start','read_end','tcap','scheduled_t','slot_handoff')) for r in inputs):
        raise ValueError('required input timestamp missing')
    if any(bool(r.get('scheduled_aux')) != (int(r['k'])%5==offset) for r in inputs):
        raise ValueError('scheduled offset flags do not match the declared offset')
    base_keys=[int(r['k']) for r in base]
    base_counts=Counter(base_keys)
    base_missing=sorted(set(range(N))-set(base_keys)); base_extra=sorted(set(base_keys)-set(range(N)))
    if base_extra or any(n!=1 for n in base_counts.values()) or sorted(e.get('base_missing_keys',[]))!=base_missing:
        raise ValueError('base output gaps/duplicates do not match the complete base audit')
    expected=expected_keys(offset)
    if len(aux)!=len(expected) or not key_audit(aux,offset)['exact']:
        raise ValueError('scheduled request rows have missing, extra or duplicate keys')
    # Stage event duplicates are audited before any set comparison.
    stage_audits={}
    for name in ('detection','decode','merge'):
        rows=[r for r in stage if r.get('stage')==name and r.get('status')=='completed']
        stage_audits[name]=key_audit(rows,offset)
    c=completion_audit(aux,offset)
    aux_by={int(r['k']):r for r in aux}
    successes={
        'detection':{int(r['k']) for r in aux if r.get('det_done') is not None},
        'decode':{int(r['k']) for r in aux if r.get('decode_status')=='completed'},
        'merge':{int(r['k']) for r in aux if r.get('completed') is True and r.get('merge_done') is not None},
    }
    allowed_missing={'detection':{'dropped_detection_queue','error_detection','incomplete'},
                     'decode':{'dropped_detection_queue','dropped_decode_queue','error_detection','error_decode','incomplete'},
                     'merge':{'dropped_detection_queue','dropped_decode_queue','error_detection','error_decode','error_merge','incomplete'}}
    for name,audit in stage_audits.items():
        event_keys={int(r['k']) for r in stage if r.get('stage')==name and r.get('status')=='completed'}
        if audit['duplicates'] or audit['extra'] or event_keys!=successes[name]:
            raise ValueError(f'{name} event keys disagree with per-request success rows')
        for k in set(expected)-successes[name]:
            if aux_by[k].get('status') not in allowed_missing[name]:
                raise ValueError(f'{name} completion missing for key {k} without a matching recorded failure')
    gc=j(d/'e21_gc.json')
    with (d/'frames.csv').open(newline='',encoding='utf-8') as f: frame_rows=list(csv.DictReader(f))
    frame_keys=[int(r['k']) for r in frame_rows]
    if len(frame_keys)!=s.get('processed') or len(set(frame_keys))!=len(frame_keys) or any(k<0 or k>=N for k in frame_keys):
        raise ValueError('base frame CSV keys do not match the logged processed count')
    if gc.get('enabled_before') is not True or gc.get('enabled_after') is not True or e.get('input_rows')!=N:
        raise ValueError('GC/input instrumentation incomplete')
    if mock:
        return dict(status='mock_valid',cfg=cfg,offset=offset,expected=len(expected),base_missing=base_missing,completion=c,stage_event_audits=stage_audits)
    if not (d/'tegrastats.log').is_file(): raise ValueError('tegrastats missing')
    others=L11.others_for(d); flags=L15.flags_of(s,others)
    avail_now=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])//1024
    if avail is not None and avail<2800: flags.append('launch available RAM < 2800 MiB')
    rec=dict(cfg=cfg,offset=offset,attempt=attempt,run_dir=d.relative_to(ROOT).as_posix(),avail_mb=avail,
             status='contaminated' if flags else ('ok' if all(x['exact'] for x in c['stages'].values()) and not base_missing and s.get('dropped')==0 and s.get('job_drop')==0 else 'valid_failure'),
             reasons=flags,others_user=None if others is None else round(others[0],3),
             others_samples=None if others is None else others[3],base_completed=len(base),
             expected_sidecar=len(expected),submitted=c['submitted']['rows'],
             detection_completed=sum(r.get('det_done') is not None for r in aux),
             decode_completed=sum(r.get('decode_status')=='completed' for r in aux),
             merge_completed=sum(r.get('completed') is True and r.get('merge_done') is not None for r in aux),
             stage_event_audits=stage_audits,completion=c,base_missing=base_missing,base_p95_ms=s.get('lag_p95_ms'),
             base_fps=s.get('proc_fps'),base_job_drop=s.get('job_drop'),tj_max=s.get('tj_max'),oc_events=s.get('oc_events'),
             current_available_mb=avail_now)
    if flags:
        dst=ROOT/'results/exp_contaminated/e22'/cfg/d.name; dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(d),str(dst)); rec['contaminated_dir']=dst.relative_to(ROOT).as_posix()
    with (OUT/'attempts.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(rec,ensure_ascii=False)+'\n')
    print(json.dumps(rec,ensure_ascii=False))
    return rec

def main():
    p=argparse.ArgumentParser(); p.add_argument('run_dir'); p.add_argument('--cfg',required=True); p.add_argument('--offset',type=int,choices=range(5),required=True); p.add_argument('--avail',type=int); p.add_argument('--attempt',type=int,default=1); p.add_argument('--mock',action='store_true'); a=p.parse_args()
    try: rec=validate(a.run_dir,a.cfg,a.offset,a.avail,a.attempt,a.mock)
    except Exception as ex:
        print(json.dumps(dict(status='measurement_error',reason=f'{type(ex).__name__}: {ex}'),ensure_ascii=False)); raise SystemExit(10)
    raise SystemExit(0 if a.mock or rec['status'] in ('ok','valid_failure') else 9)
if __name__=='__main__': main()
