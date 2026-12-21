#!/usr/bin/env python3
"""E22 approved-plan, immutable input and isolated-source pin."""
import argparse, hashlib, json, shutil, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'results/e22'
PLAN=ROOT/'plans/E22_yolo_offsets_20261220.md'
PLAN_SHA='a612b419db5377340a0273ba68f728fe8f0d4903d26643765a7a3bed54b6c56b'
E21=ROOT/'results/e21'
E21_PIN=E21/'e21_pinned.sha256'
E20=ROOT/'results/e20'
VIDEO=ROOT.parent/'barcode-reader/video/camera-20261126-204150-617198.avi'
ENGINE=ROOT/'engines/yolom_960_fp16.engine'
NEW=['exp/e22_audit.py','exp/e22_live.py','exp/e22_precheck.py','exp/e22_preflight.py','exp/e22_analyze.py','exp/e22_mockcheck.py','run_queue_e22.sh']
ORDER=[2,4,0,3,1]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def j(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def verify_old():
    if sha(PLAN)!=PLAN_SHA: raise RuntimeError('E22 approved plan hash mismatch')
    checks=subprocess.run(['sha256sum','-c','results/e21/e21_pinned.sha256'],cwd=ROOT,capture_output=True,text=True)
    if checks.returncode: raise RuntimeError('E21 immutable source/input pin failed: '+checks.stdout+checks.stderr)
    e20=subprocess.run([sys.executable,'-I',str(ROOT/'exp/e20_preflight.py'),'--verify','--require-precheck'],cwd=ROOT,capture_output=True,text=True)
    if e20.returncode: raise RuntimeError('E20 pin/precheck failed: '+e20.stdout+e20.stderr)
    if j(E20/'report.json').get('proceed_20b') is not False: raise RuntimeError('E20b stop state changed')
    if any((ROOT/'results/exp').glob('e20_20b_*')): raise RuntimeError('unexpected E20b output exists')
    return checks.stdout.strip(),e20.stdout.strip()

def copy_snapshot(name='source_snapshot'):
    snap=OUT/name
    if snap.exists(): raise RuntimeError('E22 source snapshot already exists; preserving it')
    for rel in NEW:
        src=ROOT/rel
        if not src.is_file(): raise RuntimeError(f'missing E22 source: {rel}')
    entries=[]
    for line in E21_PIN.read_text(encoding='utf-8').splitlines():
        digest,rel=line.split(None,1); rel=rel.strip()
        src=ROOT/rel
        if sha(src)!=digest: raise RuntimeError(f'E21 pinned file changed: {rel}')
        if rel.startswith('../'):
            target=snap/'external'/rel[3:]
        else:
            target=snap/'bench'/rel
        target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,target)
        entries.append((sha(target),target.relative_to(snap).as_posix()))
    for rel in ['plans/E22_yolo_offsets_20261220.md']+NEW:
        src=ROOT/rel; target=snap/'bench'/rel
        target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,target)
        entries.append((sha(target),target.relative_to(snap).as_posix()))
    (OUT/f'{name}.sha256').write_text(''.join(f'{h}  {p}\n' for h,p in entries),encoding='utf-8')

def current_matches(snap):
    return all(sha(ROOT/rel)==sha(Path(snap)/'bench'/rel) for rel in ['plans/E22_yolo_offsets_20261220.md']+NEW)

def prepare():
    e21out,e20out=verify_old()
    if OUT.exists(): raise RuntimeError('E22 result path already exists; refusing duplicate preparation')
    for s in ORDER:
        cfg=f'e22_s{s}'
        if (ROOT/'results/exp'/cfg).exists(): raise RuntimeError(f'Existing E22 run path: results/exp/{cfg}')
    if (ROOT/'results/exp_contaminated/e22').exists(): raise RuntimeError('Existing E22 contamination path')
    OUT.mkdir(parents=True)
    config=dict(plan_sha256=PLAN_SHA,order=ORDER,queue=4,workers=3,base_queue=4,base_qpolicy='drop_oldest',fps=30,
                frames=4337,offset_rule='k % 5 == s',scheduled_counts={str(s):len(range(s,4337,5)) for s in range(5)},
                expected_in_order=[len(range(s,4337,5)) for s in ORDER],cooldown_seconds=60,
                minimum_available_mib=2800,external_user_cpu_max_cores=0.5,
                run_args=dict(mode='direct',nd='grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2',
                  workers=3,queue=4,qpolicy='drop_oldest',fps=30,reps=1,cooldown=58,dump_obs=True,motion='post',e20='assist',e21_queue=4,out='results/exp'))
    (OUT/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (OUT/'e21_pinned.sha256').write_bytes(E21_PIN.read_bytes())
    copy_snapshot()
    rec=dict(status='ready',checks=dict(plan_hash=True,e20_e21_pins=True,e20_20b_stopped=True,
         video_sha256=sha(VIDEO)=='48564ac8e6e0198c282befa57c8ac0d52eb094202e49127009819a2198fac1a5',
         engine_sha256=sha(ENGINE)=='f60ce3c1f7b8472360a8dc4d48820432948eddd33c5eb8b1949eea33e85649dd',
         isolated_output=True),order=ORDER,config=config,e21_verify=e21out,e20_verify=e20out,
         video_sha256=sha(VIDEO),engine_sha256=sha(ENGINE),source_snapshot='source_snapshot',source_snapshot_manifest='source_snapshot.sha256')
    rec['status']='ready' if all(rec['checks'].values()) else 'failed'
    (OUT/'preflight.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(rec,ensure_ascii=False,indent=2))
    return 0 if rec['status']=='ready' else 1

def pin():
    if not (OUT/'preflight.json').is_file() or j(OUT/'preflight.json').get('status')!='ready': raise RuntimeError('E22 prepare has not passed')
    rec=j(OUT/'preflight.json'); rec.setdefault('source_snapshot','source_snapshot'); rec.setdefault('source_snapshot_manifest','source_snapshot.sha256')
    manifest=OUT/rec['source_snapshot_manifest']; snap=OUT/rec['source_snapshot']
    check=subprocess.run(['sha256sum','-c',f'../{manifest.name}'],cwd=snap,capture_output=True,text=True)
    if check.returncode or not current_matches(snap):
        order=OUT/'order.jsonl'
        if order.exists() and order.stat().st_size:
            raise RuntimeError('E22 source changed after a measurement attempt; preserving the current pin and stopping')
        n=2
        while (OUT/f'source_snapshot_revision{n}').exists(): n+=1
        name=f'source_snapshot_revision{n}'; copy_snapshot(name)
        rec['source_snapshot']=name; rec['source_snapshot_manifest']=name+'.sha256'
        (OUT/'preflight.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        manifest=OUT/rec['source_snapshot_manifest']
    print(f'pinned {len(manifest.read_text().splitlines())} snapshot files')

def verify():
    rec=j(OUT/'preflight.json')
    if rec.get('status')!='ready' or sha(PLAN)!=PLAN_SHA: raise RuntimeError('E22 plan/preflight state invalid')
    p=subprocess.run(['sha256sum','-c','results/e22/e21_pinned.sha256'],cwd=ROOT,capture_output=True,text=True)
    if p.returncode: raise RuntimeError('E21 pin changed: '+p.stdout+p.stderr)
    snap=OUT/rec['source_snapshot']; manifest=OUT/rec['source_snapshot_manifest']
    p=subprocess.run(['sha256sum','-c',f'../{manifest.name}'],cwd=snap,capture_output=True,text=True)
    if p.returncode: raise RuntimeError('E22 snapshot changed: '+p.stdout+p.stderr)
    if not current_matches(snap): raise RuntimeError('Current E22 plan/source differs from the pinned snapshot; create a new source snapshot before measuring')
    verify_old()
    print('E22 plan, E21/E20 pins and source snapshot verified')

if __name__=='__main__':
    a=argparse.ArgumentParser(); g=a.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true'); g.add_argument('--pin',action='store_true'); g.add_argument('--verify',action='store_true')
    x=a.parse_args()
    try:
        if x.prepare: rc=prepare()
        elif x.pin: pin(); rc=0
        else: verify(); rc=0
    except Exception as ex: print(f'E22 preflight failed: {type(ex).__name__}: {ex}',file=sys.stderr); rc=2
    raise SystemExit(rc)
