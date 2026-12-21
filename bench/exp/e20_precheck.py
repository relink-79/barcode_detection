#!/usr/bin/env python3
"""E20 original-frame YOLO/decode/merge check, outside performance runs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
VIDEO = ROOT.parent / 'barcode-reader/video/camera-20261126-204150-617198.avi'
ENGINE = ROOT / 'engines/yolom_960_fp16.engine'
BASE = ROOT / 'results/exp/e15_base/rep1-20261218-183612'
CACHE = ROOT / 'results/slot_cache/camera-20261126-204150-617198/frames.jsonl'
E16 = ROOT / 'results/e16/16a/offset_0'
OUT = ROOT / 'results/e20/precheck_actual.json'
TARGETS = set(range(0, 600, 5)) | set(range(3100, 3351, 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO
    import e13_offline as E13
    import e16a_cache as E16cache
    from e20_analyze import compare_boxes
    from e20_aux import decode_boxes, in_box
    torch.set_num_threads(1)
    det = YOLO(str(ENGINE), task='detect')
    kw = dict(imgsz=960, conf=0.25, iou=0.7, rect=False, device='cuda', verbose=False)
    cap = cv2.VideoCapture(str(VIDEO))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 4337
    ok, first = cap.read()
    assert ok and first is not None and first.shape[:2] == (1080, 1920)
    for _ in range(5):
        det.predict(first, **kw)
    torch.cuda.synchronize()
    ndp = E13.NDPipeline(E13.SPEC, 1920, 1080)
    base = json.loads((BASE/'obs.json').read_text(encoding='utf-8'))
    base_by_k = {}
    for text, rows in base.items():
        for k, x, y in rows:
            base_by_k.setdefault(int(k), []).append((text, [float(x), float(y)]))
    cache = {}
    with CACHE.open(encoding='utf-8') as f:
        for k, line in enumerate(f):
            if k in TARGETS:
                row = json.loads(line)
                assert row['k'] == k
                cache[k] = [list(map(float, b['b'])) for b in row['boxes']]
    expected = {}
    for row in json.loads((E16/'aux_merged.json').read_text(encoding='utf-8')):
        if row['k'] in TARGETS:
            expected.setdefault(int(row['k']), []).append(row)

    results, frame_n, box_n = [], 0, 0
    for k in range(max(TARGETS)+1):
        if k in TARGETS and k != 0:
            ok, frame = cap.read()
        elif k == 0:
            frame = first
            ok = True
        else:
            ok, frame = cap.read()
        assert ok and frame is not None, f'original frame {k} missing'
        if k not in TARGETS:
            continue
        res = det.predict(frame, **kw)[0]
        boxes = [list(map(float, b)) for b, cl in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.cls.cpu().tolist())
                 if res.names[int(cl)] == '1D']
        torch.cuda.synchronize()
        candidates, detail = decode_boxes(frame, boxes, ndp)
        for c in candidates:
            c['k'] = k
        accepted, merge = E16cache.merge_frame(base_by_k.get(k, []), candidates)
        assert len(detail) == len(boxes) and all(in_box(x['c'], x['box']) for x in candidates)
        pairs = compare_boxes(boxes, cache.get(k, []))
        expected_codes = expected.get(k, [])
        actual_sig = sorted((x['text'], tuple(round(float(v), 1) for v in x['c'])) for x in accepted)
        cache_sig = sorted((x['text'], tuple(round(float(v), 1) for v in x['c'])) for x in expected_codes)
        results.append(dict(k=k, detections=len(boxes), cache_detections=len(cache.get(k, [])),
                            box_matches=len(pairs), iou_mean=sum(x['iou'] for x in pairs)/len(pairs) if pairs else None,
                            box_pairs=pairs, decoder_boxes=len(detail), clahe_outputs=sum(len(x['clahe_outputs']) for x in detail),
                            zr_outputs=sum(len(x['zr_outputs']) for x in detail), outside_outputs=sum(x['outside_outputs'] for x in detail),
                            candidates=len(candidates), merged=len(accepted), merge=merge,
                            cached_merged=len(expected_codes), exact_final_signature=actual_sig == cache_sig,
                            final_text_differences=sorted({x[0] for x in actual_sig} ^ {x[0] for x in cache_sig}),
                            actual_final=actual_sig, cached_final=cache_sig))
        frame_n += 1; box_n += len(boxes)
        if frame_n % 50 == 0:
            print(f'E20 original-frame check {frame_n}/{len(TARGETS)} frames', flush=True)
    cap.release()
    assert frame_n == len(TARGETS) and set(cache) == TARGETS
    first = [r for r in results if r['k'] < 600]
    late = [r for r in results if 3100 <= r['k'] <= 3350]
    checks = dict(all_original_frames_checked=(frame_n == len(TARGETS) == 171),
                   all_scheduled_offset0=(all(k % 5 == 0 for k in TARGETS)),
                   no_decoded_centers_outside_boxes=(sum(x['outside_outputs'] for x in results) == 0),
                   both_video_regions_checked=(len(first) == 120 and len(late) == 51),
                   detections_in_both_regions=(sum(x['detections'] for x in first) > 0 and sum(x['detections'] for x in late) > 0))
    summary = dict(status='ready' if all(checks.values()) else 'failed', checks=checks, box_match_iou_min=0.5,
                   inputs_sha256={str(p.relative_to(ROOT.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (VIDEO, ENGINE, CACHE)},
                   frames_checked=frame_n, requests_scheduled=sum(k % 5 == 0 for k in TARGETS),
                   detections=box_n, first600=dict(frames=len(first), detections=sum(x['detections'] for x in first),
                      cache_detections=sum(x['cache_detections'] for x in first), boxes_matched=sum(x['box_matches'] for x in first),
                      outside_outputs=sum(x['outside_outputs'] for x in first), final_exact=sum(x['exact_final_signature'] for x in first)),
                   late3100_3350=dict(frames=len(late), detections=sum(x['detections'] for x in late),
                      cache_detections=sum(x['cache_detections'] for x in late), boxes_matched=sum(x['box_matches'] for x in late),
                      outside_outputs=sum(x['outside_outputs'] for x in late), final_exact=sum(x['exact_final_signature'] for x in late)),
                   candidate_count=sum(x['candidates'] for x in results), outside_outputs=sum(x['outside_outputs'] for x in results),
                   final_signature_exact_count=sum(x['exact_final_signature'] for x in results), results=results)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k != 'results'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
