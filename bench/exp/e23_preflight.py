#!/usr/bin/env python3
"""Pin E23 code and verify the approved plan, saved-data gate, and E22 base."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results/e23'
PLAN = ROOT / 'plans/E23_yolo_covered_boxes_20261220.md'
PLAN_SHA = '6439c5c6edb47c0354d8dda47be0bef6510062c106848e33ae2ad99405274a37'
VIDEO = ROOT.parent / 'barcode-reader/video/camera-20261126-204150-617198.avi'
ENGINE = ROOT / 'engines/yolom_960_fp16.engine'
NEW = ['exp/e23_aux.py','exp/e23_expbench.py','exp/e23_precheck.py','exp/e23_live.py',
       'exp/e23_preflight.py','exp/e23_analyze.py','run_queue_e23.sh']
PINNED = ['plans/E23_yolo_covered_boxes_20261220.md'] + NEW + [
    'results/e23/storage_audit_recheck.py','results/e23/storage_audit_recheck.json']
OLD = {
    'results/e23/storage_audit.py':'613be3d7051b09f432c860595a8e47c9f2ab29217adaaef592d70b136f8503b3',
    'results/e23/storage_audit.md':'2c8b27e658eb8d8ff842ee6f9ad12c3003783f3b4955d680f717857549b91498',
    'results/e23/storage_audit_compact.json':'5cf260c5792aa31f1eb0ec29521d2af69ab96d1f20337aebb1120e06337c8542',
    'results/e23/planner_reply.md':'60bf2d25770a89ed918f5b5377514b7e1ec120688623092625c5b59b25eec9d3',
}
ORDER = [2,4,0,3,1]
ND = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def j(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_base():
    if sha(PLAN) != PLAN_SHA:
        raise RuntimeError('E23 approved plan hash mismatch')
    for rel, digest in OLD.items():
        if sha(ROOT/rel) != digest:
            raise RuntimeError(f'preserved E23 stop artifact changed: {rel}')
    e21 = subprocess.run(['sha256sum','-c','results/e21/e21_pinned.sha256'],cwd=ROOT,capture_output=True,text=True)
    if e21.returncode:
        raise RuntimeError('E21 pin failed: '+e21.stdout+e21.stderr)
    e20 = subprocess.run([sys.executable,'-I',str(ROOT/'exp/e20_preflight.py'),'--verify','--require-precheck'],cwd=ROOT,capture_output=True,text=True)
    if e20.returncode:
        raise RuntimeError('E20 pin/precheck failed: '+e20.stdout+e20.stderr)
    e22 = subprocess.run([sys.executable,'-I',str(ROOT/'exp/e22_preflight.py'),'--verify'],cwd=ROOT,capture_output=True,text=True)
    if e22.returncode:
        raise RuntimeError('E22 pinned base failed: '+e22.stdout+e22.stderr)
    if j(ROOT/'results/e20/report.json').get('proceed_20b') is not False:
        raise RuntimeError('E20b stop state changed')
    if any((ROOT/'results/exp').glob('e20_20b_*')):
        raise RuntimeError('unexpected E20b output exists')
    audit = j(OUT/'storage_audit_recheck.json')
    gate = audit.get('replay_gate', {})
    denominator = gate.get('denominator', {})
    safety = audit.get('safety_regression', {})
    if audit.get('plan_sha256') != PLAN_SHA or audit.get('status') != 'proceed_allowed':
        raise RuntimeError('corrected saved-data gate is not approved')
    accepted_changes = gate.get('accepted_multiset_changes', {})
    baseline_errors = gate.get('baseline_reproduction_errors', {})
    if not gate.get('pass_') or sum(accepted_changes.values()) != 0 or sum(baseline_errors.values()) != 0:
        raise RuntimeError('corrected saved-data replay gate failed')
    if sum(x.get('merged',0) for x in denominator.values()) != 4335 or sum(x.get('compared',0) for x in denominator.values()) != 4335:
        raise RuntimeError('corrected replay denominator is not all 4,335 existing merges')
    if len(safety) != 5 or not all(r.get('regression_pass') for r in safety.values()):
        raise RuntimeError('actual-vs-restored candidate safety regression failed')
    if sha(VIDEO) != '48564ac8e6e0198c282befa57c8ac0d52eb094202e49127009819a2198fac1a5':
        raise RuntimeError('video input hash changed')
    if sha(ENGINE) != 'f60ce3c1f7b8472360a8dc4d48820432948eddd33c5eb8b1949eea33e85649dd':
        raise RuntimeError('YOLO engine input hash changed')
    return dict(e21=e21.stdout.strip(),e20=e20.stdout.strip(),e22=e22.stdout.strip(),
                audit_recheck_sha256=sha(OUT/'storage_audit_recheck.json'),video_sha256=sha(VIDEO),engine_sha256=sha(ENGINE))


def snapshot(name='source_snapshot'):
    snap = OUT/name
    if snap.exists():
        raise RuntimeError('E23 source snapshot already exists; preserving it')
    for rel in PINNED:
        if not (ROOT/rel).is_file():
            raise RuntimeError(f'missing pinned E23 file: {rel}')
    entries=[]
    for rel in PINNED:
        src=ROOT/rel; dst=snap/'bench'/rel
        dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst)
        entries.append((sha(dst),dst.relative_to(snap).as_posix()))
    (OUT/f'{name}.sha256').write_text(''.join(f'{h}  {p}\n' for h,p in entries),encoding='utf-8')


def current_matches(name='source_snapshot'):
    snap=OUT/name
    return all(sha(ROOT/rel)==sha(snap/'bench'/rel) for rel in PINNED)


def prepare():
    if (OUT/'preflight.json').exists():
        raise RuntimeError('E23 preflight already exists; verify its original pin instead')
    old=verify_base()
    for s in ORDER:
        cfg=f'e23_s{s}'
        if (ROOT/'results/exp'/cfg).exists(): raise RuntimeError(f'Existing E23 output path: results/exp/{cfg}')
    if (ROOT/'results/exp_contaminated/e23').exists(): raise RuntimeError('Existing E23 contamination path')
    config=dict(plan_sha256=PLAN_SHA,order=ORDER,queue=4,workers=3,base_queue=4,base_qpolicy='drop_oldest',
        fps=30,frames=4337,offset_rule='k % 5 == s',scheduled_counts={str(s):len(range(s,4337,5)) for s in range(5)},
        expected_in_order=[len(range(s,4337,5)) for s in ORDER],cooldown_seconds=60,minimum_available_mib=2800,
        external_user_cpu_max_cores=0.5,
        run_args=dict(mode='direct',nd=ND,workers=3,queue=4,qpolicy='drop_oldest',fps=30,reps=1,cooldown=58,
            dump_obs=True,motion='post',e20='assist',e21_queue=4,out='results/exp',entrypoint='exp/e23_expbench.py'))
    OUT.mkdir(parents=True,exist_ok=True)
    snapshot()
    (OUT/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    rec=dict(status='ready',plan_sha256=PLAN_SHA,checks=dict(old_e20_e21_e22_pins=True,
        corrected_saved_data_gate=True,preserved_stop_artifacts=True,isolated_output=True),
        input_hashes=dict(video=old['video_sha256'],engine=old['engine_sha256'],
                          storage_audit_recheck=old['audit_recheck_sha256']),
        old_verification={k:old[k] for k in ('e20','e21','e22')},config=config,
        source_snapshot='source_snapshot',source_manifest='source_snapshot.sha256',
        preserved_old_artifact_sha256=OLD)
    (OUT/'preflight.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(rec,ensure_ascii=False,indent=2))


def pin():
    rec=j(OUT/'preflight.json')
    current=rec.get('source_snapshot','source_snapshot')
    manifest=OUT/rec.get('source_manifest',current+'.sha256')
    snap=OUT/current
    p=subprocess.run(['sha256sum','-c',f'../{manifest.name}'],cwd=snap,capture_output=True,text=True)
    if p.returncode == 0 and current_matches(current):
        print(f'E23 source pin unchanged ({current})')
        return
    order=OUT/'order.jsonl'
    if order.exists() and order.stat().st_size:
        raise RuntimeError('E23 source changed after a measurement attempt; preserving the original pin')
    n=2
    while (OUT/f'source_snapshot_revision{n}').exists(): n+=1
    name=f'source_snapshot_revision{n}'
    snapshot(name)
    rec['source_snapshot']=name
    rec['source_manifest']=name+'.sha256'
    (OUT/'preflight.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'E23 source pinned as {name}')


def verify():
    rec=j(OUT/'preflight.json')
    if rec.get('status')!='ready' or rec.get('plan_sha256')!=PLAN_SHA:
        raise RuntimeError('E23 plan/preflight state invalid')
    snap=rec.get('source_snapshot','source_snapshot')
    manifest=rec.get('source_manifest',snap+'.sha256')
    check=subprocess.run(['sha256sum','-c',f'../{manifest}'],cwd=OUT/snap,capture_output=True,text=True)
    if check.returncode or not current_matches(snap):
        raise RuntimeError('E23 source snapshot changed')
    verify_base()
    print('E23 plan, corrected saved-data gate, E20/E21/E22 pins and source snapshot verified')


if __name__=='__main__':
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true'); g.add_argument('--pin',action='store_true'); g.add_argument('--verify',action='store_true')
    a=p.parse_args()
    try:
        if a.prepare: prepare()
        elif a.pin: pin()
        else: verify()
    except Exception as exc:
        print(f'E23 preflight failed: {type(exc).__name__}: {exc}',file=sys.stderr); raise SystemExit(2)
