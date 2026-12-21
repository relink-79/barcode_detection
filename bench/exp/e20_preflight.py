#!/usr/bin/env python3
"""E20 fixed-input checks and source pinning."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results/e20'
sys.path.insert(0, str(HERE))
PLAN_SHA = 'b5d095cd8e56be8c4e79405f97536ae2a32f706af38919e320b19ecd7aa3c317'
VIDEO = ROOT.parent / 'barcode-reader/video/camera-20261126-204150-617198.avi'
ENGINE = ROOT / 'engines/yolom_960_fp16.engine'
VIDEO_SHA = '48564ac8e6e0198c282befa57c8ac0d52eb094202e49127009819a2198fac1a5'
ENGINE_SHA = 'f60ce3c1f7b8472360a8dc4d48820432948eddd33c5eb8b1949eea33e85649dd'
E19 = ROOT / 'results/e19'
E16 = ROOT / 'results/e16/16a/offset_0'
BASE = ROOT / 'results/exp/e15_base/rep1-20261218-183612'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def J(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def files():
    paths = {
        'plans/E20_inventory_yolo_20261220.md', 'plans/E19_selective_fallback_20261220.md',
        'plans/E18_queue_merge_20261219.md', 'plans/E16_async_yolo_20261219.md',
        'run_queue_e20.sh', 'exp/expbench.py', 'exp/e20_aux.py', 'exp/e20_precheck.py',
        'exp/e20_live.py', 'exp/e20_analyze.py', 'exp/e20_preflight.py', 'exp/e18_analyze.py',
        'exp/e19_reference.py', 'exp/e16a_cache.py', 'exp/e13_offline.py', 'exp/e13_report.py',
        'exp/e15_live.py', 'exp/e11_live.py', 'exp/e15_step0.sh', 'exp/nd.py', 'exp/nd_order.py',
        'exp/order_eval.py', 'exp/shelf_assign.py', 'exp/inventory_metrics.py', 'exp/live_judge.py',
        'exp/gt_books.json', 'results/e20/expbench_e20.patch',
        '../barcode-reader/video/camera-20261126-204150-617198.avi',
        '../barcode-reader/csv/4층 책 리스트.xlsx', 'engines/yolom_960_fp16.engine',
        'results/slot_cache/camera-20261126-204150-617198/frames.jsonl',
        'results/exp/e15_base/rep1-20261218-183612/config.json',
        'results/exp/e15_base/rep1-20261218-183612/summary.json',
        'results/exp/e15_base/rep1-20261218-183612/codes.json',
        'results/exp/e15_base/rep1-20261218-183612/obs.json',
        'results/exp/e15_base/rep1-20261218-183612/motion.csv',
        'results/e16/16a/offset_0/result.json', 'results/e16/16a/offset_0/frame_status.json',
        'results/e16/16a/offset_0/aux_merged.json', 'results/e16/16a/offset_0/obs.json',
        'results/e16/16a/offset_0/motion.csv',
        'results/e19/reference_gate.json', 'results/e19/report.json', 'results/e19/report.md',
        'results/e19/analysis_amendment.json', 'results/e19/analysis_amendment_original/report.json',
        'results/e19/analysis_amendment_original/report.md', 'results/e19/e19_pinned.sha256',
        'results/e19/e18_readonly.sha256', 'results/e19/reference/reference_R.json',
        'results/e19/reference/R/obs.json', 'results/e19/reference/R/codes.json',
        'results/e19/reference/R/motion.csv', 'results/e19/precheck_R.json',
        'results/e14/offline/Zrrandf_1.json', 'results/e14/offline/Zrrandf_2.json',
        'results/e14/offline/Zrrandf_4.json', 'results/e14/eye_evidence.json',
        'results/e14/eye_verdicts.json', 'results/summary_results_20261211.md',
    }
    return sorted(paths)


def record_expbench_delta():
    base = ROOT / 'results/e19/source_snapshot_preimplementation/expbench.py'
    p = subprocess.run(['diff', '-u', '--label=E19-pinned/expbench.py', '--label=E20/expbench.py',
                        str(base), str(HERE/'expbench.py')], capture_output=True, text=True)
    if p.returncode not in (0, 1):
        raise RuntimeError(p.stderr)
    patch = OUT / 'expbench_e20.patch'
    OUT.mkdir(parents=True, exist_ok=True)
    if patch.exists() and patch.read_text(encoding='utf-8') != p.stdout:
        raise RuntimeError('existing expbench E20 delta differs; preserving it')
    patch.write_text(p.stdout, encoding='utf-8')
    return sha(patch)


def e19_pin_check():
    fails, exceptions = [], []
    for line in (E19/'e19_pinned.sha256').read_text(encoding='utf-8').splitlines():
        expected, rel = line.split(None, 1)
        rel = rel.strip()
        path = ROOT/rel
        if rel == 'exp/expbench.py':
            snapshot = ROOT/'results/e19/source_snapshot_preimplementation/expbench.py'
            if not snapshot.is_file() or sha(snapshot) != expected:
                fails.append('E19 expbench baseline snapshot mismatch')
            else:
                exceptions.append(rel)
        elif not path.is_file() or sha(path) != expected:
            fails.append(rel)
    return fails, exceptions


def prepare():
    import e20_analyze as A
    import e20_aux as X

    amendment = J(E19/'analysis_amendment.json')
    report = J(E19/'report.json')
    reference_gate = J(E19/'reference_gate.json')
    e16_result = J(E16/'result.json')
    e16_status = J(E16/'frame_status.json')
    old_pin_fails, old_pin_exceptions = e19_pin_check()
    e18_readonly = subprocess.run(['sha256sum', '-c', 'results/e19/e18_readonly.sha256'],
                                  cwd=ROOT, capture_output=True, text=True)
    raw_unchanged = all((ROOT/p).is_file() and sha(ROOT/p) == h
                        for p, h in amendment['unchanged_raw_inputs_sha256'].items())
    checks = {
        'plan_sha256': sha(ROOT/'plans/E20_inventory_yolo_20261220.md') == PLAN_SHA,
        'video_sha256': VIDEO.is_file() and sha(VIDEO) == VIDEO_SHA,
        'engine_sha256': ENGINE.is_file() and sha(ENGINE) == ENGINE_SHA,
        'E19_corrected_decision_R': report.get('status') == 'complete' and report.get('decision') == 'R'
            and report.get('run_qualifies_4_of_4', {}).get('R') is True,
        'E19_amendment_hashes': (sha(E19/'report.json') == amendment['corrected_reports_sha256']['report.json']
            and sha(E19/'report.md') == amendment['corrected_reports_sha256']['report.md']
            and sha(E19/'analysis_amendment_original/report.json') == amendment['original_reports_sha256']['report.json']
            and sha(E19/'analysis_amendment_original/report.md') == amendment['original_reports_sha256']['report.md']
            and raw_unchanged),
        'E19_reference_R_ready': reference_gate.get('R_proceed') is True
            and reference_gate.get('candidates', {}).get('R', {}).get('proceed') is True
            and J(E19/'precheck_R.json').get('status') == 'ready',
        'E19_pins_preserved_with_expbench_delta': not old_pin_fails and old_pin_exceptions == ['exp/expbench.py'],
        'E18_readonly_results': e18_readonly.returncode == 0,
        'E16_offset0_reference': (e16_result.get('offset') == 0 and e16_result.get('scheduled') == 868
            and len(e16_status) == 868 and all(r.get('status') == 'merged' for r in e16_status)),
        'E15_baseline_full_video': (J(BASE/'config.json').get('workers') == 3
            and J(BASE/'summary.json').get('processed') == 4337
            and J(BASE/'summary.json').get('dropped') == 0),
        'E20_self_checks': all(A.self_check() is None for _ in [0]) and X.run_self_checks() is None,
        'output_paths_isolated': not any((ROOT/'results/exp'/cfg).exists() for cfg in (
            'e20_20a_B','e20_20a_D0','e20_20a_G0',
            'e20_20b_1_C','e20_20b_1_G0','e20_20b_2_C','e20_20b_2_G1',
            'e20_20b_3_C','e20_20b_3_G2','e20_20b_4_C','e20_20b_4_G3',
            'e20_20b_5_C','e20_20b_5_G4')) and not (ROOT/'results/exp_contaminated/e20').exists()
            and not any((OUT/name).exists() for name in ('order.jsonl','slots.jsonl','attempts.jsonl','report.json')),
    }
    delta_sha = record_expbench_delta()
    return dict(status='ready' if all(checks.values()) else 'failed', checks=checks,
                E19_pin_failures=old_pin_fails, E19_pin_exceptions=old_pin_exceptions,
                expbench_delta_sha256=delta_sha, input_counts=dict(E16_offset0_frames=len(e16_status),
                    E19_R_requests=J(E19/'reference/reference_R.json')['requests']))


def pin():
    record = J(OUT/'preflight.json')
    assert record['status'] == 'ready' and all(record['checks'].values()), 'E20 preparation checks failed'
    manifest = OUT/'e20_pinned.sha256'
    assert not manifest.exists(), 'refusing to overwrite the E20 source/input pin'
    entries = files()
    missing = [p for p in entries if not (ROOT/p).is_file()]
    if missing:
        raise SystemExit('missing E20 source/input files: ' + ', '.join(missing))
    manifest.write_text(''.join(f'{sha(ROOT/p)}  {p}\n' for p in entries), encoding='utf-8')
    print(f'pinned {len(entries)} E20 source/input files')


def verify(require_precheck=False):
    record = J(OUT/'preflight.json')
    assert record['status'] == 'ready' and all(record['checks'].values()), 'E20 preparation checks failed'
    assert sha(ROOT/'plans/E20_inventory_yolo_20261220.md') == PLAN_SHA, 'E20 plan changed'
    p = subprocess.run(['sha256sum', '-c', 'results/e20/e20_pinned.sha256'], cwd=ROOT,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout+p.stderr
    if require_precheck:
        check_path = OUT/'precheck_actual.json'
        check = J(check_path)
        expected = {str(p.relative_to(ROOT.parent)): sha(p) for p in (VIDEO, ENGINE, ROOT/'results/slot_cache/camera-20261126-204150-617198/frames.jsonl')}
        assert check.get('status') == 'ready' and all(check.get('checks', {}).values()), 'actual-frame E20 precheck failed'
        assert check.get('frames_checked') == 171 and check.get('inputs_sha256') == expected, 'actual-frame E20 precheck input/count mismatch'
        evidence = dict(sha256=sha(check_path), inputs_sha256=expected, frames_checked=171, status=check['status'])
        evidence_path = OUT/'precheck_actual.sha256.json'
        if evidence_path.exists():
            assert J(evidence_path) == evidence, 'actual-frame E20 precheck evidence changed'
        else:
            evidence_path.write_text(json.dumps(evidence, indent=1)+'\n', encoding='utf-8')
    print('E20 plan and pinned source/input hashes verified')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prepare', action='store_true')
    ap.add_argument('--pin', action='store_true')
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--require-precheck', action='store_true')
    a = ap.parse_args()
    if a.prepare:
        result = prepare()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT/'preflight.json').write_text(json.dumps(result, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
        print(json.dumps(result, ensure_ascii=False, indent=1))
        raise SystemExit(0 if result['status'] == 'ready' else 1)
    if a.pin:
        pin()
        return
    if a.verify:
        verify(a.require_precheck)
        return
    ap.error('choose --prepare, --pin, or --verify')


if __name__ == '__main__':
    main()
