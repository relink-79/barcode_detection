#!/usr/bin/env python3
"""E16a: evaluate cached E0 detections with clahe_4x, then fresh Zr on failures."""
import hashlib
import json
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e13_offline as E13  # noqa: E402
import e13_report as R  # noqa: E402
import recall  # noqa: E402

CACHE = ROOT / 'results/slot_cache/camera-20261126-204150-617198'
BASE = ROOT / 'results/exp/e15_base/rep1-20261218-183612'
VIDEO = Path('/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi')
OUT = ROOT / 'results/e16/16a'
FIRST_PASS = ROOT / 'results/e16/16a_first_pass_before_inside_filter'
NFR, EXPECT_BOXES = 4337, 17549
ENGINE_SHA = 'f60ce3c1f7b8472360a8dc4d48820432948eddd33c5eb8b1949eea33e85649dd'
CODE128 = {'code128', 'code 128'}
PY = str(ROOT / 'venv-lab/bin/python')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def center_from_polygon(poly):
    p = np.asarray(poly, dtype=float).reshape(-1, 2)
    return [float(p[:, 0].mean()), float(p[:, 1].mean())]


def inside(c, b):
    return c is not None and b[0] - 5 <= c[0] <= b[2] + 5 and b[1] - 5 <= c[1] <= b[3] + 5


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def zr_crop_full(det, gray, roi):
    """E13 _zr path with its padded, rotated, upsampled center restored to frame coordinates."""
    x1, y1, x2, y2 = roi
    orient = det._orient(gray[y1:y2, x1:x2])
    crop, info = E13.Gallo.prep_roi(gray, roi, orient)
    angle = E13.Gallo.tilt_deg(crop)
    matrix = None
    if 0.3 <= abs(angle) <= 25:
        crop, matrix = E13.Gallo.rotate(crop, angle)
    raw = det._decode_one(det._pre(crop, ['up4', 'clahe']), None)
    return [(text, fmt, None if center is None else E13.Gallo.to_frame(info, matrix, (center[0] / 4.0, center[1] / 4.0)))
            for (fmt, text), center in raw.items()]


def merge_frame(base, candidates):
    """Keep base observations and apply the plan's deterministic same-spot rules."""
    ordered = sorted(candidates, key=lambda x: (*x['box'], x['text'], *x['c']))
    remaining, duplicate, conflicts = [], 0, 0
    for a in ordered:
        hits = [t for t, c in base if dist(a['c'], c) <= 25]
        if any(t != a['text'] for t in hits):
            conflicts += 1
        elif hits:
            duplicate += 1
        else:
            remaining.append(a)
    conflict = set()
    for i, a in enumerate(remaining):
        for j in range(i + 1, len(remaining)):
            b = remaining[j]
            if a['text'] != b['text'] and dist(a['c'], b['c']) <= 25:
                conflict.update((i, j))
    conflicts += len(conflict)
    accepted = []
    for i, a in enumerate(remaining):
        if i in conflict:
            continue
        if any(b['text'] == a['text'] and dist(b['c'], a['c']) <= 25 for b in accepted):
            duplicate += 1
        else:
            accepted.append(a)
    return accepted, dict(duplicates=duplicate, conflicts=conflicts)


def merge_checked(base, candidates, rng):
    expected = merge_frame(base, candidates)
    # Arrival order must not affect a frame's deterministic merge result.
    variants = [list(reversed(candidates)), candidates[:], candidates[:]]
    if variants[1]:
        variants[1] = variants[1][1:] + variants[1][:1]
    rng.shuffle(variants[2])
    for v in variants:
        got = merge_frame(base, v)
        assert ([(x['text'], x['c']) for x in got[0]], got[1]) == ([(x['text'], x['c']) for x in expected[0]], expected[1])
    return expected


def read_cache_and_decode():
    meta = json.loads((CACHE / 'meta.json').read_text())
    assert meta['frames_total'] == meta['frames_requested'] == NFR and meta['frames_done'] == NFR
    assert meta['boxes'] == EXPECT_BOXES and meta['width'] == 1920 and meta['height'] == 1080
    assert meta['imgsz'] == 960 and meta['conf'] == 0.25 and meta['iou'] == 0.7 and meta['margin'] == 20
    assert sha(meta['model']) == ENGINE_SHA
    assert sha(VIDEO) == sha(Path(meta['video']))
    det = E13.NDPipeline(E13.SPEC, 1920, 1080)
    cap = cv2.VideoCapture(str(VIDEO))
    assert cap.isOpened()
    candidates, stats, frame_rows = defaultdict(list), defaultdict(int), []
    boxes_total = frames = 0
    rng = random.Random(20261219)
    try:
        with open(CACHE / 'frames.jsonl', encoding='utf-8') as f:
            for expected_k, line in enumerate(f):
                row = json.loads(line)
                assert row['k'] == expected_k
                ok, frame = cap.read()
                assert ok, f'video missing frame {expected_k}'
                frames += 1
                boxes_total += len(row['boxes'])
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame_error = False
                for box in row['boxes']:
                    b = [float(x) for x in box['b']]
                    source = 'clahe_4x'
                    raw_clahe = box.get('v', {}).get('clahe_4x', {}).get('r', [])
                    clahe_all = [(str(x[0]).strip(), str(x[1]).strip().lower(), center_from_polygon(x[2])) for x in raw_clahe]
                    decoded = [x for x in clahe_all if inside(x[2], b)]
                    outside = len(clahe_all) - len(decoded)
                    stats['clahe_outside_outputs'] += outside
                    stats['clahe_empty_raw'] += not raw_clahe
                    stats['clahe_only_outside_boxes'] += bool(raw_clahe and not decoded)
                    stats['multi_inside_one_recovered'] += len(clahe_all) > 1 and len(decoded) == 1
                    if not decoded:
                        stats['clahe_no_inside'] += 1
                        source = 'zr'
                        roi = (max(0, int(b[0]) - 10), max(0, int(b[1]) - 10), min(1920, int(b[2]) + 10), min(1080, int(b[3]) + 10))
                        stats['zr_attempts'] += 1
                        try:
                            zr_all = [(str(t).strip(), str(fmt).strip().lower(), None if c is None else [float(c[0]), float(c[1])])
                                       for t, fmt, c in zr_crop_full(det, gray, roi)]
                            decoded = [x for x in zr_all if inside(x[2], b)]
                            outside += len(zr_all) - len(decoded)
                            stats['zr_outside_outputs'] += len(zr_all) - len(decoded)
                        except Exception as e:  # preserve a per-frame error status while continuing other boxes
                            frame_error = True
                            stats['decode_errors'] += 1
                            frame_rows.append(dict(k=row['k'], b=b, source=source, status='error', error=type(e).__name__,
                                                   clahe_outputs=[dict(text=t, format=fmt, center=c) for t, fmt, c in clahe_all]))
                            continue
                    if source == 'zr':
                        stats['zr_outputs'] += len(zr_all)
                    status = 'empty' if not decoded else 'held'
                    reason = 'decode_failure' if not decoded else None
                    if len(decoded) != 1:
                        if len(decoded) > 1:
                            stats['multi_held'] += 1
                            reason = 'multiple_outputs'
                    else:
                        text, fmt, c = decoded[0]
                        if fmt not in CODE128:
                            reason = 'non_code128'
                            stats['format_held'] += 1
                        elif not inside(c, b):
                            reason = 'center_outside_box'
                            stats['center_held'] += 1
                        else:
                            candidates[row['k']].append(dict(k=row['k'], text=text, c=c, box=b, roi=list(box['b']), source=source))
                            status, reason = 'candidate', None
                            stats[f'{source}_candidate'] += 1
                    if status == 'held':
                        stats[f'{reason}_held'] += 1
                    frame_rows.append(dict(k=row['k'], b=b, source=source, status=status, reason=reason,
                                           outside_outputs=outside,
                                           clahe_outputs=[dict(text=t, format=fmt, center=c) for t, fmt, c in clahe_all],
                                           zr_outputs=([dict(text=t, format=fmt, center=c) for t, fmt, c in zr_all] if source == 'zr' else None),
                                           outputs=[dict(text=t, format=fmt, center=c) for t, fmt, c in decoded]))
                if frame_error:
                    stats['frames_with_decode_error'] += 1
                if expected_k % 500 == 0:
                    print(f'16a cache: frame {expected_k}/{NFR}, Zr attempts {stats["zr_attempts"]}', flush=True)
            assert frames == NFR and boxes_total == EXPECT_BOXES
            ok_extra, _ = cap.read()
            assert not ok_extra, 'video has extra frames'
    finally:
        cap.release()
    assert stats['clahe_empty_raw'] == 6703
    assert stats['clahe_only_outside_boxes'] == 3
    assert stats['multi_inside_one_recovered'] == 20
    assert stats['zr_attempts'] == 6706, f'expected 6,706 Zr retries, got {stats["zr_attempts"]}'
    return candidates, stats, frame_rows, dict(frames=frames, boxes=boxes_total, cache_meta=meta,
        cache_sha256=sha(CACHE / 'frames.jsonl'), meta_sha256=sha(CACHE / 'meta.json'), engine_sha256=ENGINE_SHA,
        video_sha256=sha(VIDEO), decoder_spec=E13.SPEC)


def posthoc(run_dir):
    d = run_dir
    out = d / 'posthoc'
    out.mkdir(exist_ok=True)
    def run(script, *args):
        with open(out / (script.replace('.py', '.log')), 'w') as log:
            subprocess.run([PY, '-I', str(HERE / script), *map(str, args)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    prefix = out / 'nd'
    run('nd_order.py', '--obs', d / 'obs.json', '--motion', d / 'motion.csv', '--out', prefix)
    run('order_eval.py', '--codes', str(prefix) + '_codes.json', '--out', out / 'order.json')
    run('shelf_assign.py', '--obs', str(prefix) + '_obs.json', '--out', out / 'shelf.json')
    order, shelf, codes = (json.loads((out / n).read_text()) for n in ('order.json', 'shelf.json', 'nd_codes.json'))
    return dict(pair=order['pair_agree'], known='0372674' in codes and bool(order['known_in_obs']), labels=len(shelf['labels']),
                cross=sorted(t for t, b in shelf['books'].items() if b['cls'] == '타서가'))


def first_pass_audit():
    rows = [json.loads(x) for x in open(FIRST_PASS / 'cache_box_results.jsonl', encoding='utf-8')]
    zr = [r for r in rows if r['source'] == 'zr']
    zr_outs = [o for r in zr for o in r.get('outputs', [])]
    zr_oob = sum(not inside(o.get('center'), r['b']) for r in zr for o in r.get('outputs', []))
    clahe = [r for r in rows if r['source'] == 'clahe_4x']
    outside_only = sum(bool(r.get('outputs')) and not any(inside(o.get('center'), r['b']) for o in r['outputs']) for r in clahe)
    multi_one = sum(len(r.get('outputs', [])) > 1 and sum(inside(o.get('center'), r['b']) for o in r['outputs']) == 1 for r in clahe)
    return dict(box_records=len(rows), outside_only=outside_only, multi_with_one_inside=multi_one,
                zr_outputs=len(zr_outs), zr_centers_outside=zr_oob)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert FIRST_PASS.is_dir(), 'preserved first-pass results are required for comparison'
    first_audit = first_pass_audit()
    assert first_audit == dict(box_records=EXPECT_BOXES, outside_only=3, multi_with_one_inside=20,
                               zr_outputs=1049, zr_centers_outside=1049), first_audit
    candidates, decstats, frame_rows, provenance = read_cache_and_decode()
    (OUT / 'cache_box_results.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in frame_rows), encoding='utf-8')
    base_obs = json.loads((BASE / 'obs.json').read_text())
    base_codes = json.loads((BASE / 'codes.json').read_text())
    base_texts = {x['text'] for x in base_codes}
    assert len(base_obs) == 310 and sum(map(len, base_obs.values())) == 7980
    motion = (BASE / 'motion.csv').read_bytes()
    cx = R.Ctx()
    baseline_books = {t for t in base_texts if t in R.GT}
    base_loc = set()
    for t, vals in base_obs.items():
        if t in R.GT:
            if any(cx.li.place(int(k), (float(x), float(y)), t)[0] == '맞음' for k, x, y in vals):
                base_loc.add(t)
    assert len(baseline_books) == 284 and len(base_loc) == 278
    offset_reports = []
    rng = random.Random(1619)
    for offset in range(5):
        d = OUT / f'offset_{offset}'
        d.mkdir(parents=True, exist_ok=True)
        obs = {t: [list(p) for p in vals] for t, vals in base_obs.items()}
        aux_log, merge_stats, frame_status = [], defaultdict(int), []
        scheduled = [k for k in range(NFR) if k % 5 == offset]
        for k in scheduled:
            base_points = [(t, (float(x), float(y))) for t, vals in base_obs.items() for fk, x, y in vals if int(fk) == k]
            merged, ms = merge_checked(base_points, candidates.get(k, []), rng)
            for name, n in ms.items():
                merge_stats[name] += n
            for item in merged:
                obs.setdefault(item['text'], []).append([k, round(item['c'][0], 2), round(item['c'][1], 2)])
                aux_log.append(dict(k=k, text=item['text'], c=[round(v, 2) for v in item['c']], roi=item['roi'], source=item['source']))
            status = 'error_incomplete' if decstats.get('frames_with_decode_error', 0) and any(x['k'] == k and x['status'] == 'error' for x in frame_rows) else 'merged'
            frame_status.append(dict(k=k, status=status, candidates=len(candidates.get(k, [])), merged=len(merged)))
        assert len(frame_status) == len(scheduled) and len({x['k'] for x in frame_status}) == len(scheduled)
        assert len(scheduled) == (868 if offset < 2 else 867)
        (d / 'obs.json').write_text(json.dumps(obs, ensure_ascii=False), encoding='utf-8')
        shutil.copyfile(BASE / 'motion.csv', d / 'motion.csv')
        assert (d / 'motion.csv').read_bytes() == motion
        merged_texts = set(obs)
        books = merged_texts & R.GT
        loc_books = set()
        for t in books:
            if any(cx.li.place(int(k), (float(x), float(y)), t)[0] == '맞음' for k, x, y in obs[t]):
                loc_books.add(t)
        new_unl = sorted(t for t in merged_texts - base_texts if R.is_unl(t))
        ev = R.evaluate_arm(f'E16a_{offset}', dict(fb_log=aux_log, texts=merged_texts), {'texts': base_texts}, cx, {})
        tr = ev['tr']
        ph = posthoc(d)
        result = dict(offset=offset, scheduled=len(scheduled), frame_status=frame_status, decoder=dict(decstats),
            merge=dict(merge_stats), baseline=dict(texts=len(base_texts), books=len(baseline_books), location_books=len(base_loc)),
            final=dict(texts=len(merged_texts), books=len(books), location_books=len(loc_books), lost=sorted(baseline_books - books),
                       new_books=sorted(books - baseline_books), new_location_books=sorted((books - baseline_books) & loc_books), new_unlisted=new_unl),
            order=ph, safety=dict(new_unl=ev['new_unl'], wrong=len(tr['wrong']), pending=len(tr['pend']), unknown=len(tr['unk']),
                       label_error=len(tr['lab_err']), tier2=len(tr['t2']), cap_ok=tr['cap_ok'], loc_new=ev['n_loc']),
            criteria=dict(location_296=len(loc_books) >= 296, preserve=baseline_books <= books, new_unlisted_zero=not new_unl,
                          order=ph['pair'] >= 0.995, known=ph['known'], labels=ph['labels'] == 12, cross=not ph['cross'],
                          safety=not (tr['wrong'] or tr['pend'] or tr['unk'] or tr['lab_err']) and tr['cap_ok'],
                          frame_status_exact=len(frame_status) == len(scheduled) and all(x['status'] == 'merged' for x in frame_status)))
        result['pass'] = all(result['criteria'].values())
        (d / 'aux_merged.json').write_text(json.dumps(aux_log, ensure_ascii=False, indent=1), encoding='utf-8')
        (d / 'frame_status.json').write_text(json.dumps(frame_status, ensure_ascii=False, indent=1), encoding='utf-8')
        (d / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
        offset_reports.append(result)
        print(f'16a offset {offset}: books {len(books)}, location {len(loc_books)}, pair {ph["pair"]:.4f}, '
              f'labels {ph["labels"]}, cross {len(ph["cross"])}, new_loc {ev["n_loc"]}, '
              f'tier2/pending/wrong {len(tr["t2"])}/{len(tr["pend"])}/{len(tr["wrong"])}, pass={result["pass"]}', flush=True)
    summary = dict(provenance=provenance, first_pass_audit=first_audit, decoder=decstats, baseline_location_books=len(base_loc), offsets=offset_reports,
                   pass_all=all(x['pass'] for x in offset_reports))
    (OUT / 'result.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    lines = ['# E16a 오프라인 캐시 검증', '',
        f'- E0 source: {provenance["frames"]:,} frames, {provenance["boxes"]:,} boxes; engine SHA-256 `{ENGINE_SHA}`; E0 model 960, conf .25, IoU .7, margin 20.',
        f'- Decoder: `clahe_4x` first; only empty boxes reran fresh E13 Zr (10 px margin, tilt correction, ×4 CLAHE + zxing); accepted center checked inside original YOLO box ±5 px.',
        f'- First-pass audit (preserved at `{FIRST_PASS.relative_to(ROOT)}`): 6,703 raw-empty plus 3 outside-only boxes → corrected 6,706 Zr retries; 20 multi-output boxes had exactly one in-box string. Its 1,049 Zr centers were all still in padded/upscaled crop coordinates (including k552), so none were eligible for final use.',
        f'- B baseline: {len(baseline_books)} books, {len(base_loc)} automatically location-confirmed books. Motion file copied byte-for-byte.',
        f'- Corrected decode totals: Zr attempts {decstats.get("zr_attempts", 0)}, Zr outputs {decstats.get("zr_outputs", 0)}, restored Zr centers outside box {decstats.get("zr_outside_outputs", 0)}, decode errors {decstats.get("decode_errors", 0)}, multi-output holds {decstats.get("multiple_outputs_held", 0)}, other holds {decstats.get("center_outside_box_held", 0) + decstats.get("non_code128_held", 0)}.',
        '', '| offset | scheduled | listed books | location-confirmed | new location | lost base | pair agree | 0372674 | labels | cross-shelf | tier2 | pending | wrong | new unlisted | status complete | pass |',
        '|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|:---:|']
    for x in offset_reports:
        lines.append(f'| {x["offset"]} | {x["scheduled"]} | {x["final"]["books"]} | {x["final"]["location_books"]} | {len(x["final"]["new_location_books"])} | {len(x["final"]["lost"])} | {x["order"]["pair"]:.4f} | {"yes" if x["order"]["known"] else "no"} | {x["order"]["labels"]}/12 | {len(x["order"]["cross"])} | {x["safety"]["tier2"]} | {x["safety"]["pending"]} | {x["safety"]["wrong"]} | {len(x["final"]["new_unlisted"])} | {"yes" if x["criteria"]["frame_status_exact"] else "no"} | {"PASS" if x["pass"] else "FAIL"} |')
    lines += ['', f'**16a overall: {"PASS" if summary["pass_all"] else "FAIL"}.**', '',
              'Arrival-order self-check: each sampled frame was merged after reverse, rotated, and seeded-shuffle candidate order; all outputs and merge counts matched.',
              'Held multi-output, non-Code128, outside-box, decode-error, and same-spot conflict counts are preserved in `offset_*/result.json` and cache frame records.']
    (OUT / 'live_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'16a overall: {"PASS" if summary["pass_all"] else "FAIL"}; report {OUT / "live_report.md"}', flush=True)


if __name__ == '__main__':
    main()
