#!/usr/bin/env python3
"""E18 source pinning and pre-run checks; all outputs stay under results/e18."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results/e18'
PLAN_SHA = 'de2ad12717a3d34a4a02125e33bee1dafcb4fb920f9e7a4c162e47764c1da144'
VIDEO = '../barcode-reader/video/camera-20261126-204150-617198.avi'
MODEL = '../BarBeR_Models/Saved Models/yolom_640_0.pt'
FIXED = Path('results/exp/e15e_a1/rep1-20261219-185238')
E17_A2 = Path('results/exp/e17b_2_A/rep1-20261219-212039')
E17_M2 = Path('results/exp/e17b_2_M/rep1-20261219-212410')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_list():
    files = [
        'plans/E18_queue_merge_20261219.md', 'plans/E17_pipeline_scheduling_20261219.md',
        'run_queue_e17b.sh', 'run_queue_e18.sh',
        'exp/expbench.py', 'exp/nd.py', 'exp/e17_merge_audit.py', 'exp/e17_live.py',
        'exp/e17b_analyze.py', 'exp/e15_step0.sh', 'exp/e15_live.py', 'exp/e11_live.py',
        'exp/e13_live.py', 'exp/e13_report.py', 'exp/e14_live.py', 'exp/e15e_async_k2_report.py',
        'exp/nd_order.py', 'exp/order_eval.py', 'exp/shelf_assign.py', 'exp/roi_sets.py',
        'exp/recall.py', 'exp/gt_books.json', 'exp/e18_live.py', 'exp/e18_analyze.py', 'exp/e18_preflight.py',
        '../barcode-reader/csv/4층 책 리스트.xlsx', VIDEO, MODEL,
        'results/e14/offline/Zrrandf_2.json', 'results/e15/check/zr2c_off.json',
        'results/e14/eye_verdicts.json', 'results/exp/e15_base/rep1-20261218-183612/codes.json',
        'results/e17/e17_17b_before_run.sha256', 'results/e17/17b_report.json',
        'results/e17/identity/full/full_output_identity.json', 'results/e17/m_smoke_check.json',
    ]
    files += [f'{FIXED}/{name}' for name in ('config.json', 'summary.json', 'codes.json', 'obs.json', 'motion.csv',
                                               'fb_sel.jsonl', 'fb_async.jsonl', 'fb_merge.jsonl', 'fb_obs.jsonl',
                                               'fb_stats.json', 'e15_workers.csv', 'e15_input.csv')]
    files += [f'{E17_A2}/{name}' for name in ('config.json', 'summary.json', 'frames.csv', 'fb_sel.jsonl',
                                              'fb_async.jsonl', 'fb_merge.jsonl', 'e15_workers.csv', 'e15_input.csv')]
    files += [f'{E17_M2}/{name}' for name in ('config.json', 'summary.json', 'fb_sel.jsonl', 'fb_async.jsonl',
                                              'fb_merge.jsonl', 'e15_workers.csv')]
    return files


def e17_manifest_ok():
    p = subprocess.run(['sha256sum', '-c', 'results/e17/e17_17b_before_run.sha256'], cwd=ROOT,
                       capture_output=True, text=True)
    return p.returncode == 0, p.stdout + p.stderr


def pin_sources():
    dest = OUT / 'e18_pinned.sha256'
    if dest.exists():
        raise SystemExit(f'refusing to overwrite source pin: {dest}')
    paths = file_list()
    missing = [p for p in paths if not (ROOT / p).is_file()]
    if missing:
        raise SystemExit('cannot pin missing source/input files: ' + ', '.join(missing))
    OUT.mkdir(parents=True, exist_ok=True)
    with dest.open('w', encoding='utf-8') as f:
        for p in paths:
            f.write(f'{sha(ROOT / p)}  {p}\n')
    print(f'pinned {len(paths)} E18 source and input files: {dest}')


def preflight():
    sys.path.insert(0, str(HERE))
    import e18_analyze as E18
    checks = {}
    plan = ROOT / 'plans/E18_queue_merge_20261219.md'
    checks['plan_sha256'] = sha(plan) == PLAN_SHA
    e17ok, e17output = e17_manifest_ok()
    checks['e17_measurement_code_and_input_hashes'] = e17ok
    checks['e18_pinned_source_manifest'] = (OUT / 'e18_pinned.sha256').is_file() and subprocess.run(
        ['sha256sum', '-c', 'results/e18/e18_pinned.sha256'], cwd=ROOT, capture_output=True).returncode == 0
    self_checks = E18.run_self_checks()
    checks['pure_logic_self_checks'] = all(self_checks.values())
    checks['sixteen_planned_configs_unique'] = len({c for c, _, _ in E18.ORDER}) == 16 and [c for c, _, _ in E18.ORDER] == [
        'e18_1_A4','e18_1_A6','e18_1_M6','e18_1_M4','e18_2_A6','e18_2_M4','e18_2_A4','e18_2_M6',
        'e18_3_M4','e18_3_M6','e18_3_A6','e18_3_A4','e18_4_M6','e18_4_A4','e18_4_M4','e18_4_A6']
    fixed = ROOT / FIXED
    expected = E18.JL(fixed / 'fb_sel.jsonl')
    expected_map = {(int(r['k']), int(r['seq'])): tuple(r['box']) for r in expected}
    checks['fixed_keys_are_8608_unique'] = len(expected) == len(expected_map) == 8608
    a2 = ROOT / E17_A2
    a2_summary = E18.J(a2 / 'summary.json')
    a2_workers = E18.CSV(a2 / 'e15_workers.csv')
    a2_sel = E18.JL(a2 / 'fb_sel.jsonl')
    a2_async = E18.JL(a2 / 'fb_async.jsonl')
    a2_merge = E18.JL(a2 / 'fb_merge.jsonl')
    a2_selected = E18.selection_audit(expected, a2_sel)
    a2_completion = E18.completion_audit(expected_map, a2_async, a2_merge, {int(r['k']) for r in a2_workers})
    a2_missing_workers = sorted(set(range(E18.N)) - {int(r['k']) for r in a2_workers})
    checks['2_A_failure_calibration_2075_and_4336_denominators'] = (
        a2_summary['job_drop'] == 1 and a2_missing_workers == [2075]
        and a2_selected['actual'] == 8606 and len(a2_selected['missing']) == 2
        and a2_completion['request_count'] == 8606 and a2_completion['final_count'] == 4336
        and a2_summary['fb_merge']['frame_final_latency_count'] == 4336)
    m2 = ROOT / E17_M2
    m2_summary = E18.J(m2 / 'summary.json')
    m2_workers = E18.CSV(m2 / 'e15_workers.csv')
    m2_sel = E18.JL(m2 / 'fb_sel.jsonl')
    m2_async = E18.JL(m2 / 'fb_async.jsonl')
    m2_merge = E18.JL(m2 / 'fb_merge.jsonl')
    m2_selection = E18.selection_audit(expected, m2_sel)
    m2_completion = E18.completion_audit(expected_map, m2_async, m2_merge, {int(r['k']) for r in m2_workers})
    checks['normal_M_calibration_full_denominators'] = (
        m2_summary['job_drop'] == 0 and len(m2_workers) == 4337 and m2_selection['exact']
        and m2_completion['request_count'] == 8608 and m2_completion['final_count'] == 4337)
    checks['output_path_isolated'] = not any((ROOT / 'results/exp' / c).exists() for c, _, _ in E18.ORDER)
    checks['contamination_path_isolated'] = not (ROOT / 'results/exp_contaminated/e18').exists()
    details = dict(checks=checks, self_checks=self_checks, e17_manifest_excerpt=e17output.splitlines()[-4:],
                   source_count=len(file_list()), expected_request_keys=len(expected_map),
                   failed_A2=dict(job_drop=a2_summary['job_drop'], worker_missing=a2_missing_workers,
                                  selection_missing=a2_selected['missing'], request_denominator=a2_completion['request_count'],
                                  final_denominator=a2_completion['final_count'], summary_final_denominator=a2_summary['fb_merge']['frame_final_latency_count']),
                   normal_M=dict(worker_rows=len(m2_workers), selection_exact=m2_selection['exact'],
                                 request_denominator=m2_completion['request_count'], final_denominator=m2_completion['final_count']))
    return details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pin', action='store_true')
    ap.add_argument('--prepare', action='store_true')
    ap.add_argument('--verify', action='store_true')
    a = ap.parse_args()
    if a.pin:
        pin_sources()
    if a.prepare:
        result = preflight()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'precheck.json').write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        print(json.dumps(result, ensure_ascii=False, indent=1))
        raise SystemExit(0 if all(result['checks'].values()) else 1)
    if a.verify:
        pre = OUT / 'precheck.json'
        assert pre.is_file(), 'E18 precheck.json missing'
        recorded = json.loads(pre.read_text(encoding='utf-8'))
        assert all(recorded['checks'].values()), 'E18 source/data preflight did not pass'
        assert sha(ROOT / 'plans/E18_queue_merge_20261219.md') == PLAN_SHA, 'E18 plan changed'
        p = subprocess.run(['sha256sum', '-c', 'results/e18/e18_pinned.sha256'], cwd=ROOT, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        print('E18 preflight and pinned source/input hashes verified')
    if not (a.pin or a.prepare or a.verify):
        ap.error('select --pin, --prepare, or --verify')


if __name__ == '__main__':
    main()
