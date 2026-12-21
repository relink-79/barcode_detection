#!/usr/bin/env python3
"""E21-only environment gate and attempt ledger."""
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; OUT=ROOT/'results/e21'
sys.path.insert(0,str(ROOT/'exp'))
import e11_live as L11
import e15_live as L15

def main():
    p=argparse.ArgumentParser(); p.add_argument('run_dir'); p.add_argument('--cfg',required=True); p.add_argument('--pos',type=int,required=True); p.add_argument('--avail',type=int,required=True); p.add_argument('--attempt',type=int,required=True); p.add_argument('--queue',type=int,choices=(1,4),required=True); a=p.parse_args()
    d=Path(a.run_dir).resolve(); exp=(ROOT/'results/exp').resolve()
    if not d.is_relative_to(exp) or d.parent.name!=a.cfg or not (d/'summary.json').is_file(): raise SystemExit(f'incomplete E21 run path: {d}')
    s=json.loads((d/'summary.json').read_text()); e=s.get('e21',{}); gc=json.loads((d/'e21_gc.json').read_text()); inputs=json.loads((d/'e21_input_timing.json').read_text()); aux=[json.loads(x) for x in (d/'e21_aux.jsonl').read_text().splitlines() if x]
    required=(len(inputs)==4337 and all(all(k in inputs[i] for k in ('read_start','read_end','tcap','scheduled_t','slot_handoff')) for i in range(4337)) and len(aux)==868 and e.get('input_rows')==4337 and gc.get('enabled_before') is True and gc.get('enabled_after') is True)
    if not required:
        rec=dict(cfg=a.cfg,pos=a.pos,attempt=a.attempt,queue=a.queue,run_dir=d.relative_to(ROOT).as_posix(),status='measurement_error',reason='required input/GC/sidecar timing missing')
        with (OUT/'attempts.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
        print(json.dumps(rec)); raise SystemExit(10)
    other=L11.others_for(d); flags=L15.flags_of(s,other)
    if other is None: flags.append('external CPU sample window missing')
    rec=dict(cfg=a.cfg,pos=a.pos,attempt=a.attempt,queue=a.queue,run_dir=d.relative_to(ROOT).as_posix(),avail_mb=a.avail,
             status='contaminated' if flags else 'ok',reasons=flags,others_user=None if other is None else round(other[0],3),
             others_samples=None if other is None else other[3],p95=s['lag_p95_ms'],fps=s['proc_fps'],job_drop=s['job_drop'],
             base_completed=e.get('base_completed'),decode_queue_high_water=e.get('decode_queue_high_water'),tj_max=s['tj_max'],oc_events=s['oc_events'])
    if flags:
        dst=ROOT/'results/exp_contaminated/e21'/a.cfg/d.name; dst.parent.mkdir(parents=True,exist_ok=True); shutil.move(str(d),str(dst)); rec['contaminated_dir']=dst.relative_to(ROOT).as_posix()
    with (OUT/'attempts.jsonl').open('a') as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
    print(json.dumps(rec,ensure_ascii=False))
    raise SystemExit(9 if flags else 0)
if __name__=='__main__': main()
