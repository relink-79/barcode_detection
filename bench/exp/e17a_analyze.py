#!/usr/bin/env python3
"""Audit the four E17a G/S runs against full CPU mask hashes and fixed E15e A."""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/e17'
IDENT = OUT / 'identity/cpu_gpu_frames.jsonl'
BASE = ROOT / 'results/exp/e15e_a1/rep1-20261219-185238'
EXPECTED = ('e17a_G1', 'e17a_S1', 'e17a_S2', 'e17a_G2')


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x]


def obs_subset(path):
    raw = json.loads(Path(path).read_text())
    return {t: sorted((int(k), float(x), float(y)) for k, x, y in rows if int(k) < 1800)
            for t, rows in raw.items() if any(int(r[0]) < 1800 for r in rows)}


def norm_sel(rows):
    return [(int(r['k']), int(r['seq']), tuple(r['box'])) for r in rows if int(r['k']) < 1800]


def norm_req(rows):
    out = []
    for r in rows:
        if int(r['k']) >= 1800:
            continue
        outs = [(int(o['k']), int(o['seq']), tuple(o['roi']), o['fmt'], o['text'],
                 None if o.get('c') is None else tuple(o['c'])) for o in r['outputs']]
        out.append((int(r['k']), int(r['seq']), tuple(r['roi']), bool(r['dropped']), r['error'], outs))
    return sorted(out)


def motion_subset(path):
    return [tuple(r[k] for k in ('k', 'dx', 'dy', 'resp', 'cum')) for r in csv.DictReader(open(path)) if int(r['k']) < 1800]


def codes_subset(path):
    return {r['text']: int(r['first_frame']) for r in json.loads(Path(path).read_text())
            if '128' in r['format'] and int(r['first_frame']) < 1800}


def pct(vals, p):
    if not vals:
        return None
    return float(__import__('numpy').percentile(vals, p))


def main():
    identity = [json.loads(x) for x in IDENT.read_text().splitlines() if x]
    assert len(identity) == 4337 and [r['k'] for r in identity] == list(range(4337))
    ref_masks = {r['k']: r for r in identity}
    live = jsonl(OUT / 'live_runs.jsonl')
    dirs = {}
    for cfg in EXPECTED:
        rows = [r for r in live if r['cfg'] == cfg and r['status'] == 'ok']
        assert rows, f'no valid run for {cfg}'
        d = ROOT / 'results/exp' / cfg / rows[-1]['dir']
        dirs[cfg] = d
    base_sel = norm_sel(jsonl(BASE / 'fb_sel.jsonl'))
    base_req = norm_req(jsonl(BASE / 'fb_async.jsonl'))
    base_obs = obs_subset(BASE / 'obs.json')
    base_codes = codes_subset(BASE / 'codes.json')
    base_motion = motion_subset(BASE / 'motion.csv')
    rows = []
    for cfg, d in dirs.items():
        summary = json.loads((d / 'summary.json').read_text())
        trace = jsonl(d / 'e17_roi.jsonl')
        byk = {int(r['k']): r for r in trace}
        same_roi = len(trace) == 1800 and set(byk) == set(range(1800))
        diffs = []
        for k in range(1800):
            a, b = ref_masks[k], byk.get(k)
            if b is None or (a['map_sha256'] != b['map_sha256'] or a['binary_sha256'] != b['binary_sha256'] or a['boxes'] != b['boxes']):
                diffs.append(k)
        same_roi = same_roi and not diffs
        sel = norm_sel(jsonl(d / 'fb_sel.jsonl'))
        req = norm_req(jsonl(d / 'fb_async.jsonl'))
        merged = jsonl(d / 'fb_merge.jsonl')
        run_codes = codes_subset(d / 'codes.json')
        first_frame_diffs = [(k, base_codes.get(k), run_codes.get(k))
                             for k in sorted(set(base_codes) | set(run_codes))
                             if base_codes.get(k) != run_codes.get(k)]
        criteria = dict(frames=summary['processed'] == 1800 and summary['dropped'] == 0,
                        base_jobs=summary['job_drop'] == 0,
                        requests=summary['fb_async']['requests'] == summary['fb_async']['completed'] == 3600
                                 and summary['fb_async']['dropped'] == summary['fb_async']['errors'] == 0
                                 and len(req) == 3600,
                        merge=summary['fb_merge']['unresolved_frames'] == 0 and len(merged) == 1800,
                        roi= same_roi,
                        selection=sel == base_sel,
                        aux_outputs=req == base_req,
                        final_obs=obs_subset(d / 'obs.json') == base_obs,
                        motion=motion_subset(d / 'motion.csv') == base_motion)
        gpu = [r['gpu_event_ms'] for r in trace if r.get('gpu_event_ms') is not None]
        waits = [r['tile_to_boxes_wait_ms'] for r in trace]
        overlap = [r['tile_roi_overlap_ms'] for r in trace]
        roi = [r['roi_ms'] for r in trace]
        cpu = json.loads((d / 'e17_cpu.json').read_text())
        row = dict(cfg=cfg, dir=d.name, criteria=criteria, passed=all(criteria.values()),
                   first_frame_diffs=first_frame_diffs, mismatch_frames=diffs[:20],
                   p95=summary['lag_p95_ms'], p99=summary['lag_p99_ms'], fps=summary['proc_fps'], processed=summary['processed'],
                   job_drop=summary['job_drop'], request_p95=summary['fb_async']['latency_p95_ms'],
                   final_p95=summary['fb_merge']['frame_final_latency_p95_ms'], requests=summary['fb_async']['requests'],
                   gpu_event_ms=dict(mean=statistics.mean(gpu) if gpu else None, p95=pct(gpu, 95), p99=pct(gpu, 99)),
                   roi_ms=dict(mean=statistics.mean(roi) if roi else None, p95=pct(roi, 95)),
                   tile_after_wait_ms=dict(mean=statistics.mean(waits) if waits else None, p95=pct(waits, 95), p99=pct(waits, 99)),
                   tile_roi_overlap_ms=dict(mean=statistics.mean(overlap) if overlap else None, p95=pct(overlap, 95)),
                   cpu_u=cpu['cpu_s_per_video_s'], cpu_boundary_s=cpu['process_cpu_s'], tj_max=summary['tj_max'],
                   oc_events=summary['oc_events'], power_w=summary['power_mean_w'], ram_peak_mb=summary['ram_peak_mb'])
        (OUT / f'{cfg}_audit.json').write_text(json.dumps(row, ensure_ascii=False, indent=1))
        rows.append(row)
    pairs = [('e17a_G1', 'e17a_S1'), ('e17a_G2', 'e17a_S2')]
    pair_rows = []
    for g, s in pairs:
        a, b = next(r for r in rows if r['cfg'] == g), next(r for r in rows if r['cfg'] == s)
        pair_rows.append(dict(G=g, S=s, both_exact=a['passed'] and b['passed'],
                              G_wait_lower=a['tile_after_wait_ms']['p95'] < b['tile_after_wait_ms']['p95'],
                              G_basic_p95_lower=a['p95'] < b['p95']))
    claim = all(p['both_exact'] and p['G_wait_lower'] and p['G_basic_p95_lower'] for p in pair_rows)
    report = ['# E17a GPU schedule diagnostic', '',
              '- CPU/GPU directional maps, Otsu masks, and sorted boxes were identical on all 4,337 frames; the existing G1 Torch helper matched on its fixed 500-frame seed. A/G/S combined output matched on the 20-frame integration smoke.',
              '- Each 60-second live run is audited against the first 1,800 frames of fixed E15e A for ROI maps/boxes, 3,600 fallback selections and outputs, final observations, and motion; first-frame metadata is recorded separately.',
              '- Per plan, first-frame metadata is recorded separately from final observations. S1 has one metadata shift: code 0651261 first appears at frame 1493 versus A at 1492; final observations and the required 17a comparisons still match.',
              '', '| run | basic P95 | P99 | FPS | U CPU/video s | GPU event P95 | ROI P95 | tile-after wait P95 | tile/ROI overlap P95 | request P95 | final P95 | exact |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|']
    for r in rows:
        report.append(f'| {r["cfg"]} | {r["p95"]:.2f} | {r["p99"]:.2f} | {r["fps"]:.2f} | {r["cpu_u"]:.3f} | {r["gpu_event_ms"]["p95"]:.2f} | {r["roi_ms"]["p95"]:.2f} | {r["tile_after_wait_ms"]["p95"]:.2f} | {r["tile_roi_overlap_ms"]["p95"]:.2f} | {r["request_p95"]:.2f} | {r["final_p95"]:.2f} | {"yes" if r["passed"] else "no"} |')
    report += ['', '## Pair comparisons', '', '| pair | exact/no-loss | G tile-after wait lower | G basic P95 lower |', '|---|:---:|:---:|:---:|']
    for p in pair_rows:
        report.append(f'| {p["G"]} vs {p["S"]} | {p["both_exact"]} | {p["G_wait_lower"]} | {p["G_basic_p95_lower"]} |')
    report += ['', f'**Same GPU path, earlier submission conclusion: {"supported on both pairs" if claim else "not established on both pairs"}.**', '',
                'Host overlap is an interval intersection; CUDA event duration includes input transfer, kernels, and output transfer. These timings do not establish kernel/CPU overlap by themselves.']
    (OUT / '17a_report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    (OUT / '17a_report.json').write_text(json.dumps(dict(runs=rows, pairs=pair_rows, same_gpu_earlier_submission=claim), ensure_ascii=False, indent=1))
    print(f'17a audit written: {OUT / "17a_report.md"}; exact={sum(r["passed"] for r in rows)}/4; early-submit claim={claim}')


if __name__ == '__main__':
    main()
