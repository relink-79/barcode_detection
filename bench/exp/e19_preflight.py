#!/usr/bin/env python3
"""E19 frozen-input preflight and source pinning."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results/e19'
PLAN_SHA = 'ff29fda92204cdf3be9560c1ffab4f18dbe721831c78f2602a7507534a5c119e'


def J(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_list():
    gate = J(OUT / 'reference_gate.json')
    files = {
        'plans/E19_selective_fallback_20261220.md', 'plans/E18_queue_merge_20261219.md',
        'plans/E17_pipeline_scheduling_20261219.md', 'run_queue_e19.sh',
        'exp/nd.py', 'exp/expbench.py', 'exp/e19_reference.py', 'exp/e19_precheck.py',
        'exp/e19_preflight.py', 'exp/e19_live.py', 'exp/e19_analyze.py',
        'exp/e17_merge_audit.py', 'exp/e18_analyze.py', 'exp/e15e_async_k2_report.py',
        'exp/e13_report.py', 'exp/e13_live.py', 'exp/e14_live.py', 'exp/e14_eye_evidence.py',
        'exp/e12_offline.py', 'exp/e11_offline.py', 'exp/inventory_metrics.py', 'exp/live_judge.py',
        'exp/nd_order.py', 'exp/order_eval.py', 'exp/shelf_assign.py', 'exp/roi_sets.py',
        'exp/recall.py', 'exp/gt_books.json', 'exp/e15_step0.sh', 'exp/e15_live.py', 'exp/e11_live.py',
        'results/e17/e17_17b_before_run.sha256', 'results/e17/17b_report.json',
        'results/e17/identity/full/full_output_identity.json', 'results/e17/m_smoke_check.json',
        'results/e18/e18_pinned.sha256', 'results/e19/reference_gate.json',
        'results/e19/source_snapshot_preimplementation.sha256',
        'results/e19/nd_e19_changes.patch',
        'results/e19/precheck_R.json', 'results/e19/precheck_X.json', 'results/e19/precheck_Y.json',
        'results/e19/precheck_X_logic_attempt1.json', 'results/e19/preflight.json',
        '../barcode-reader/video/camera-20261126-204150-617198.avi',
        '../barcode-reader/csv/4층 책 리스트.xlsx', '../BarBeR_Models/Saved Models/yolom_640_0.pt',
        'results/e14/offline/Zrrandf_1.json', 'results/e14/offline/Zrrandf_2.json',
        'results/e14/offline/Zrrandf_4.json', 'results/e14/eye_evidence.json', 'results/e14/eye_verdicts.json',
        'results/e13/eye_evidence.json',
        'results/e13/tracks.json', 'results/e13/nd9_rois.jsonl',
        'results/e12/offline/R0.json',
        'results/slot_cache/camera-20261126-204150-617198/frames.jsonl',
        'results/exp/e15_base/rep1-20261218-183612/codes.json',
        'results/exp/e15_base/rep1-20261218-183612/obs.json',
        'results/exp/e15_base/rep1-20261218-183612/motion.csv',
        'results/exp/e15e_a1/rep1-20261219-185238/config.json',
        'results/exp/e15e_a1/rep1-20261219-185238/summary.json',
        'results/exp/e15e_a1/rep1-20261219-185238/codes.json',
        'results/exp/e15e_a1/rep1-20261219-185238/obs.json',
        'results/exp/e15e_a1/rep1-20261219-185238/motion.csv',
        'results/exp/e15e_a1/rep1-20261219-185238/fb_sel.jsonl',
        'results/exp/e15e_a1/rep1-20261219-185238/fb_obs.jsonl',
    }
    files.update(gate['source_hashes'])
    files.update(str(p.relative_to(ROOT)) for p in (OUT / 'reference').rglob('*') if p.is_file())
    files.update(str(p.relative_to(ROOT)) for p in OUT.glob('safety_verdicts_*.json'))
    files.update(str(p.relative_to(ROOT)) for p in (ROOT / 'results/e19/source_snapshot_preimplementation').glob('*') if p.is_file())
    files.update(str(p.relative_to(ROOT)) for p in (ROOT / 'results/e18').rglob('*') if p.is_file())
    files.add('results/e19/e18_readonly.sha256')
    return sorted(files)


def manifest_check(path, nd_snapshot, e18_analysis_snapshot=None):
    failures, exempt = [], []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        expected, rel = line.split(None, 1)
        rel = rel.strip()
        if rel == 'exp/nd.py':
            if expected != nd_snapshot:
                failures.append(f'{rel}: old pin does not match E19 preimplementation snapshot')
            else:
                exempt.append(rel)
            continue
        if rel == 'exp/e18_analyze.py' and e18_analysis_snapshot:
            if sha(ROOT / rel) != e18_analysis_snapshot:
                failures.append(f'{rel}: final E18 analysis snapshot mismatch')
            else:
                exempt.append(rel)
            continue
        p = ROOT / rel
        if not p.is_file() or sha(p) != expected:
            failures.append(rel)
    return failures, exempt


def precheck():
    sys.path.insert(0, str(HERE))
    import e19_precheck as P

    gate = J(OUT / 'reference_gate.json')
    check = dict(plan=sha(ROOT / 'plans/E19_selective_fallback_20261220.md') == PLAN_SHA,
                 reference_ready=gate.get('status') == 'ready' and gate.get('R_proceed') is True
                 and gate.get('candidates_proceed') == ['X', 'Y'],
                 reference_generator=sha(HERE / 'e19_reference.py') == gate.get('generator_sha256'))
    check['reference_sources'] = all((ROOT / p).is_file() and sha(ROOT / p) == h
                                     for p, h in gate.get('source_hashes', {}).items())
    reference_counts = {'R': (8608, 212, 8171, 289), 'X': (10462, 387, 8330, 292), 'Y': (10859, 421, 8364, 293)}
    for cfg, expected in reference_counts.items():
        ref = J(OUT / f'reference/reference_{cfg}.json')
        paths = gate['reference_hashes'][cfg]
        check[f'{cfg}_reference_hashes'] = (
            sha(OUT / f'reference/reference_{cfg}.json') == paths['reference']
            and sha(OUT / f'reference/{cfg}/obs.json') == paths['observations']
            and sha(OUT / f'reference/{cfg}/codes.json') == paths['codes']
            and sha(OUT / f'reference/{cfg}/motion.csv') == paths['motion'])
        check[f'{cfg}_counts_and_proceed'] = (
            (ref['requests'], ref['fallback_outputs'], ref['observations'], len(ref['books'])) == expected
            and gate['candidates'][cfg]['proceed'] is True)
        sheet = J(OUT / f'safety_verdicts_{cfg}.json')
        check[f'{cfg}_frozen_safety'] = (
            sheet['config'] == cfg and sheet['arm'] == f'E19_{cfg}'
            and sheet['verdicts'] == ref['eye_verdicts']
            and all(v.get('v') == 'ok' and v.get('evidence') for v in sheet['verdicts'].values()))
    logic = P.logic_check()
    check['option_and_reference_self_checks'] = all(logic.values())
    prep = {cfg: J(OUT / f'precheck_{cfg}.json') for cfg in 'RXY'}
    check['actual_replays_ready'] = all(r.get('status') == 'ready' and all(r['checks'].values()) for r in prep.values())
    check['R_default_replay'] = (
        prep['R']['extra_cap'] == 0 and prep['R']['checks']['selection']
        and prep['R']['checks']['final_observations']
        and gate['candidates']['R']['gates']['fixed_selection'])
    check['actual_replay_source'] = all(r['source_hashes']['nd'] == sha(HERE / 'nd.py') for r in prep.values())
    check['actual_replay_frame_hashes_match'] = (
        prep['R']['frame_sha256'] == prep['X']['frame_sha256'] == prep['Y']['frame_sha256'])
    check['actual_replay_same_original_targets'] = (
        prep['R']['original_frames'] == prep['X']['original_frames'] == prep['Y']['original_frames']
        and set(range(3132, 3151)) <= set(prep['R']['original_frames']))
    check['first600_comparison_regression'] = (
        prep['X']['first600_review']['common_keys'] == 339
        and len(prep['X']['first600_review']['allowed_extra_observations']) == 2
        and prep['X']['first600_review']['allowed_extra_texts_exist_in_R_full_book_set']
        and not prep['X']['first600_review']['new_global_book_texts'])
    check['sixteen_center_changes'] = all(len(J(OUT / f'reference/reference_{cfg}.json').get('center_changes_vs_R', [])) == 16
                                            for cfg in ('X', 'Y'))
    old_nd = sha(OUT / 'source_snapshot_preimplementation/nd.py')
    e17_fail, e17_exempt = manifest_check(ROOT / 'results/e17/e17_17b_before_run.sha256', old_nd)
    e18_analysis = sha(ROOT / 'results/e18/source_snapshot_analysis_final/e18_analyze.py')
    e18_snap = subprocess.run(['sha256sum', '-c', 'results/e18/source_snapshot_analysis_final.sha256'],
                              cwd=ROOT, capture_output=True, text=True)
    check['E18_final_analysis_snapshot'] = (e18_snap.returncode == 0
                                            and sha(HERE / 'e18_analyze.py') == e18_analysis)
    e18_fail, e18_exempt = manifest_check(ROOT / 'results/e18/e18_pinned.sha256', old_nd, e18_analysis)
    check['E17_prior_sources_preserved'] = not e17_fail and e17_exempt == ['exp/nd.py']
    check['E18_prior_sources_preserved'] = not e18_fail and set(e18_exempt) == {'exp/nd.py', 'exp/e18_analyze.py'}
    snap = subprocess.run(['sha256sum', '-c', 'results/e19/source_snapshot_preimplementation.sha256'],
                          cwd=ROOT, capture_output=True, text=True)
    check['preimplementation_snapshot'] = snap.returncode == 0
    delta = subprocess.run(['diff', '-u', '--label=preimplementation/nd.py', '--label=E19/nd.py',
                           'results/e19/source_snapshot_preimplementation/nd.py', 'exp/nd.py'],
                          cwd=ROOT, capture_output=True, text=True)
    check['E19_nd_delta_matches'] = (delta.returncode == 1
                                     and delta.stdout == (OUT / 'nd_e19_changes.patch').read_text(encoding='utf-8'))
    e18_tree = (OUT / 'e18_readonly.sha256').is_file() and subprocess.run(
        ['sha256sum', '-c', 'results/e19/e18_readonly.sha256'], cwd=ROOT, capture_output=True).returncode == 0
    check['E18_results_unchanged'] = e18_tree
    details = dict(status='ready' if all(check.values()) else 'failed', checks=check, logic_checks=logic,
                   prior_E17_E18_nd_snapshot_sha256=old_nd,
                   prior_manifest_exemptions={'E17': e17_exempt, 'E18': e18_exempt},
                   prior_manifest_failures={'E17': e17_fail, 'E18': e18_fail},
                   actual_replay_counts={c: dict(requests=prep[c]['selected_requests'], outputs=prep[c]['fallback_outputs'],
                                                 target_texts=len(prep[c]['actual_target_observations'])) for c in 'RXY'})
    return details


def pin_sources():
    manifest = OUT / 'e19_pinned.sha256'
    readonly = OUT / 'e18_readonly.sha256'
    if manifest.exists():
        raise SystemExit('refusing to overwrite the existing E19 pin')
    if not readonly.exists():
        paths = sorted(p for p in (ROOT / 'results/e18').rglob('*') if p.is_file())
        with readonly.open('w', encoding='utf-8') as f:
            for p in paths:
                f.write(f'{sha(p)}  {p.relative_to(ROOT)}\n')
    else:
        p = subprocess.run(['sha256sum', '-c', 'results/e19/e18_readonly.sha256'], cwd=ROOT, capture_output=True)
        if p.returncode:
            raise SystemExit('E18 read-only result tree changed since its snapshot')
    record = precheck()
    (OUT / 'preflight.json').write_text(json.dumps(record, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    if record['status'] != 'ready':
        raise SystemExit(json.dumps(record, ensure_ascii=False, indent=1))
    files = file_list()
    missing = [p for p in files if not (ROOT / p).is_file()]
    if missing:
        raise SystemExit('cannot pin missing E19 inputs: ' + ', '.join(missing))
    with manifest.open('w', encoding='utf-8') as f:
        for p in files:
            f.write(f'{sha(ROOT / p)}  {p}\n')
    print(f'pinned {len(files)} E19 source/input files: {manifest}')


def verify():
    record_path, manifest = OUT / 'preflight.json', OUT / 'e19_pinned.sha256'
    assert record_path.is_file() and manifest.is_file(), 'E19 source pin or preflight record missing'
    record = J(record_path)
    assert record['status'] == 'ready' and all(record['checks'].values()), 'E19 preflight did not pass'
    p = subprocess.run(['sha256sum', '-c', 'results/e19/e19_pinned.sha256'], cwd=ROOT,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    assert not any((OUT / p).exists() for p in ('order.jsonl', 'slots.jsonl', 'attempts.jsonl')), 'E19 run manifest already exists; refusing duplicate run'
    print('E19 preflight and pinned source/input hashes verified')


def main():
    if '--prepare' in sys.argv:
        readonly = OUT / 'e18_readonly.sha256'
        if not readonly.exists():
            paths = sorted(p for p in (ROOT / 'results/e18').rglob('*') if p.is_file())
            with readonly.open('w', encoding='utf-8') as f:
                for p in paths:
                    f.write(f'{sha(p)}  {p.relative_to(ROOT)}\n')
        record = precheck()
        (OUT / 'preflight.json').write_text(json.dumps(record, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        print(json.dumps(record, ensure_ascii=False, indent=1))
        raise SystemExit(0 if record['status'] == 'ready' else 1)
    if '--pin' in sys.argv:
        pin_sources()
        return
    if '--verify' in sys.argv:
        verify()
        return
    raise SystemExit('choose --prepare, --pin, or --verify')


if __name__ == '__main__':
    main()
