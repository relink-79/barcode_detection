#!/usr/bin/env python3
"""E21 plan, input and isolated source pin."""
import argparse, hashlib, json, shutil, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'results/e21'
PLAN=ROOT/'plans/E21_yolo_decode_queue_20261220.md'
PLAN_SHA='91ac85d63a2bbf618462cba1644c3dc5750ab4b0cc092bcb94d0643485fe9735'
VIDEO=ROOT.parent/'barcode-reader/video/camera-20261126-204150-617198.avi'
ENGINE=ROOT/'engines/yolom_960_fp16.engine'
G0=ROOT/'results/exp/e20_20a_G0/rep1-20261220-054359'
BASE=ROOT/'results/exp/e15_base/rep1-20261218-183612'
NEW=['exp/e21_aux.py','exp/e21_expbench.py','exp/e21_precheck.py','exp/e21_preflight.py','exp/e21_live.py','exp/e21_analyze.py','run_queue_e21.sh']
PINNED=['plans/E21_yolo_decode_queue_20261220.md','plans/E20_inventory_yolo_20261220.md','results/e20/e20_pinned.sha256',
'exp/expbench.py','exp/e20_aux.py','exp/e20_precheck.py','exp/e20_preflight.py','exp/e20_live.py','exp/e20_analyze.py','exp/e16a_cache.py','exp/e13_offline.py','exp/e13_report.py','exp/nd.py','exp/nd_order.py','exp/order_eval.py','exp/shelf_assign.py','exp/inventory_metrics.py','exp/e15_step0.sh','exp/e11_live.py','exp/e15_live.py','exp/e21_aux.py','exp/e21_expbench.py','exp/e21_precheck.py','exp/e21_preflight.py','exp/e21_live.py','exp/e21_analyze.py','run_queue_e21.sh','results/e21/config.json',
'../barcode-reader/video/camera-20261126-204150-617198.avi','engines/yolom_960_fp16.engine','results/exp/e20_20a_G0/rep1-20261220-054359/base_obs.json','results/exp/e20_20a_G0/rep1-20261220-054359/motion.csv','results/exp/e15_base/rep1-20261218-183612/obs.json','results/exp/e15_base/rep1-20261218-183612/motion.csv']

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def j(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def snapshot():
    dest=OUT/'source_snapshot'
    if dest.exists(): raise SystemExit('E21 source snapshot already exists; preserving it')
    for rel in PINNED:
        src=ROOT/rel
        if not src.is_file(): raise SystemExit(f'missing source/input: {rel}')
    dest.mkdir(parents=True)
    for rel in PINNED:
        src=ROOT/rel; target=dest/rel
        target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,target)
def prepare():
    if sha(PLAN)!=PLAN_SHA: raise SystemExit('E21 plan hash mismatch')
    check=subprocess.run([sys.executable,'-I',str(ROOT/'exp/e20_preflight.py'),'--verify','--require-precheck'],cwd=ROOT,capture_output=True,text=True)
    if check.returncode: raise SystemExit('E20 original pin/precheck failed: '+check.stdout+check.stderr)
    r=j(ROOT/'results/e20/report.json')
    if r.get('proceed_20b') is not False: raise SystemExit('E20 report no longer records the original 20b stop')
    if not G0.is_dir() or any((ROOT/'results/exp').glob('e20_20b_*')): raise SystemExit('unexpected E20 output state')
    for rel in NEW:
        if not (ROOT/rel).is_file(): raise SystemExit(f'missing E21 implementation file: {rel}')
    if (OUT/'order.jsonl').exists() or (OUT/'slots.jsonl').exists() or (OUT/'attempts.jsonl').exists() or (OUT/'preflight.json').exists():
        raise SystemExit('E21 manifest already exists; preserving it')
    if any((ROOT/'results/exp').glob('e21_*')) or (ROOT/'results/exp_contaminated/e21').exists():
        raise SystemExit('E21 output path already exists; refusing duplicate runs')
    OUT.mkdir(parents=True,exist_ok=True)
    config=dict(video=VIDEO.name,video_sha256=sha(VIDEO),engine=str(ENGINE.relative_to(ROOT)),engine_sha256=sha(ENGINE),
                frames=4337,fps=30,workers=3,base_queue=4,base_qpolicy='drop_oldest',detector_queue=1,decode_thread=1,
                decode_queue_limits={'A':1,'B':4},offset=0,scheduled='k % 5 == 0',gc='enabled; same configured thresholds; collect once after workers ready')
    (OUT/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    snapshot()
    checks=dict(plan_hash=sha(PLAN)==PLAN_SHA,e20_source_pins=check.returncode==0,e20_20b_stopped=r.get('proceed_20b') is False,
                e20_g0_present=G0.is_dir(),video_hash=sha(VIDEO)=='48564ac8e6e0198c282befa57c8ac0d52eb094202e49127009819a2198fac1a5',
                engine_hash=sha(ENGINE)=='f60ce3c1f7b8472360a8dc4d48820432948eddd33c5eb8b1949eea33e85649dd',
                output_paths_isolated=True)
    rec=dict(status='ready' if all(checks.values()) else 'failed',checks=checks,e20_verify=check.stdout.strip(),plan_sha256=sha(PLAN),
             code_snapshot='source_snapshot/',input_hashes={'video':sha(VIDEO),'engine':sha(ENGINE)},config=config)
    (OUT/'preflight.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(rec,ensure_ascii=False,indent=2))
    return 0 if rec['status']=='ready' else 1

def pin():
    rec=j(OUT/'preflight.json'); assert rec['status']=='ready' and all(rec['checks'].values())
    manifest=OUT/'e21_pinned.sha256'
    if manifest.exists(): raise SystemExit('refusing to overwrite E21 source/input pin')
    items=PINNED
    missing=[x for x in items if not (ROOT/x).is_file()]
    if missing: raise SystemExit('missing pinned E21 files: '+', '.join(missing))
    manifest.write_text(''.join(f'{sha(ROOT/x)}  {x}\n' for x in items),encoding='utf-8')
    print(f'pinned {len(items)} E21 source/input files')

def verify():
    rec=j(OUT/'preflight.json'); assert rec['status']=='ready' and all(rec['checks'].values())
    assert sha(PLAN)==PLAN_SHA,'E21 plan changed'
    p=subprocess.run(['sha256sum','-c','results/e21/e21_pinned.sha256'],cwd=ROOT,capture_output=True,text=True)
    if p.returncode: raise SystemExit(p.stdout+p.stderr)
    e=subprocess.run([sys.executable,'-I',str(ROOT/'exp/e20_preflight.py'),'--verify','--require-precheck'],cwd=ROOT,capture_output=True,text=True)
    if e.returncode: raise SystemExit(e.stdout+e.stderr)
    print('E21 plan/source/input and E20 original pins verified')

if __name__=='__main__':
    ap=argparse.ArgumentParser(); g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true'); g.add_argument('--pin',action='store_true'); g.add_argument('--verify',action='store_true')
    a=ap.parse_args()
    if a.prepare: raise SystemExit(prepare())
    if a.pin: pin()
    else: verify()
