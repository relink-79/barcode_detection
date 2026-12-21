#!/usr/bin/env python3
"""E23 adds dequeue-time basic-result skips and pixel audit to E21."""
import hashlib
import json
import math
import re
import time

import cv2

import e20_aux as E20
from e16a_cache import zr_crop_full
from e21_aux import E21Aux


def pixel_signature(frame):
    raw_bytes = frame.tobytes(order='C')
    return dict(shape=list(frame.shape), dtype=str(frame.dtype), strides=list(frame.strides),
                byte_order='BGR row-major C', bytes=len(raw_bytes),
                sha256=hashlib.sha256(raw_bytes).hexdigest())


def eligibility(boxes, points):
    out = []
    for bi, raw in enumerate(boxes):
        box = [float(v) for v in raw]
        hits = [(text, x, y) for text, x, y in points if E20.in_box((x, y), box)]
        one = len(hits) == 1
        text, x, y = hits[0] if one else (None, None, None)
        inside = bool(one and box[0] <= x <= box[2] and box[1] <= y <= box[3])
        distance = math.hypot(x-(box[0]+box[2])/2, y-(box[1]+box[3])/2) if one else None
        ascii_seven = bool(one and re.fullmatch(r'[0-9]{7}', text, re.ASCII))
        overlaps = bool(one and any(j != bi and E20.in_box((x, y), other) for j, other in enumerate(boxes)))
        out.append(dict(box_index=bi, box=box, eligible=bool(one and inside and distance <= 25 and ascii_seven and not overlaps),
                        padded_center_count=len(hits), hits=[dict(text=t, center=[px, py]) for t, px, py in hits],
                        text=text, center=None if not one else [x, y], inside_original=inside,
                        distance_to_box_center_px=distance, ascii_seven=ascii_seven,
                        overlaps_other_detection=overlaps,
                        reason=None if one and inside and distance <= 25 and ascii_seven and not overlaps else 'eligibility_clause_failed'))
    return out


class E23Aux(E21Aux):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import threading
        self._snapshot_lock = threading.Lock()
        self._snapshots = {}
        self._snapshot_seq = 0
        self._snapshot_rows = []
        self._box_rows = []
        self._pixel_rows = []
        self._sample_rows = []
        self._decoded_box_ordinal = 0

    def _snapshot_at_dequeue(self, k):
        with self._snapshot_lock:
            queried = time.perf_counter()
            snapshot = self._snapshots.get(k)
        return queried, snapshot

    def base_done(self, k, tcap, points, done):
        frozen = tuple((str(text), float(center[0]), float(center[1])) for text, center in points)
        with self._snapshot_lock:
            if k in self._snapshots:
                raise RuntimeError(f'duplicate E23 base snapshot for frame {k}')
            self._snapshot_seq += 1
            published = time.perf_counter()
            snapshot = (self._snapshot_seq, published, frozen)
            self._snapshots[k] = snapshot
            self._snapshot_rows.append(dict(k=k, sequence=self._snapshot_seq, published_at=published,
                                            points=[dict(text=t, center=[x, y]) for t, x, y in frozen]))
        super().base_done(k, tcap, points, done)
        self.input_rows[k].update(e23_snapshot_published=published, e23_snapshot_sequence=snapshot[0],
                                  e23_snapshot_count=len(frozen))

    def _decode_loop(self, ready):
        try:
            import zxingcpp
            import e13_offline as E13
            from nd import NDPipeline
            sample = self.first[300:500, 600:1200]
            gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (sample.shape[1]*4, sample.shape[0]*4), interpolation=cv2.INTER_CUBIC)
            clahe = cv2.createCLAHE(2.0, (8, 8)).apply(resized)
            for _ in range(3):
                list(zxingcpp.read_barcodes(clahe, formats=zxingcpp.BarcodeFormat.Code128,
                    binarizer=zxingcpp.Binarizer.LocalAverage, try_rotate=True, try_downscale=True,
                    try_invert=True, return_errors=False))
            ndp = NDPipeline(E13.SPEC, self.width, self.height)
            gray_first = cv2.cvtColor(self.first, cv2.COLOR_BGR2GRAY)
            for _ in range(3):
                zr_crop_full(ndp, gray_first, [600, 300, 1000, 500])
            ready.set()
            while True:
                item = self.decode_q.get()
                if item is None:
                    break
                k, tcap, frame, boxes, det_done, timing = item
                started = time.perf_counter()
                row = self.requests[k]
                queried, snapshot = self._snapshot_at_dequeue(k)
                seq, published, points = snapshot if snapshot is not None else (None, None, ())
                decisions = eligibility(boxes, points) if snapshot is not None else [
                    dict(box_index=i, box=[float(v) for v in b], eligible=False, padded_center_count=0, hits=[],
                         text=None, center=None, inside_original=False, distance_to_box_center_px=None,
                         ascii_seven=False, overlaps_other_detection=False, reason='basic_snapshot_missing')
                    for i, b in enumerate(boxes)]
                skip_indices = {d['box_index'] for d in decisions if d['eligible']}
                candidates, details, samples = [], [], []
                pixel = None
                pixel_error = None

                def frame_hash(ref):
                    nonlocal pixel, pixel_error
                    if pixel is None:
                        if pixel_error is not None:
                            return None
                        hs = time.perf_counter()
                        try:
                            signature = pixel_signature(frame)
                        except BaseException as exc:
                            pixel_error = f'{type(exc).__name__}: {exc}'
                            return None
                        he = time.perf_counter()
                        pixel = dict(k=k, **signature, hash_started=hs,
                                     hash_done=he, hash_ms=(he-hs)*1000, references=[])
                        self._pixel_rows.append(pixel)
                    pixel['references'].append(ref)
                    return pixel

                try:
                    h, w = frame.shape[:2]
                    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                except BaseException as exc:
                    h = w = 0
                    gray_frame = None
                    frame_error = f'{type(exc).__name__}: {exc}'
                else:
                    frame_error = None
                for decision in decisions:
                    bi, box = decision['box_index'], decision['box']
                    if decision['eligible']:
                        ref = dict(kind='skip', k=k, box_index=bi)
                        px = frame_hash(ref)
                        if px is None:
                            details.append(dict(box_index=bi, box=box, source=None, status='failure',
                                reason='whole_frame_hash_failed: '+pixel_error, clahe_outputs=[], zr_outputs=[],
                                outside_outputs=0, selected_outputs=[], decision=decision))
                            self._box_rows.append(dict(k=k, box_index=bi, box=box, status='failure',
                                reason='whole_frame_hash_failed: '+pixel_error, decision=decision, candidates=[]))
                            continue
                        detail = dict(box_index=bi, box=box, source=None, status='skipped',
                                      reason='basic_observation_covers_box', clahe_outputs=[], zr_outputs=[],
                                      outside_outputs=0, selected_outputs=[], decision=decision,
                                      pixel_sha256=px['sha256'])
                        details.append(detail)
                        record = dict(k=k, box_index=bi, status='skipped', decision=decision,
                                      snapshot_sequence=seq, snapshot_published_at=published,
                                      snapshot_queried_at=queried, pixel_sha256=px['sha256'])
                        self._box_rows.append(record)
                        continue
                    ordinal = self._decoded_box_ordinal
                    self._decoded_box_ordinal += 1
                    audit = ordinal % 20 == 0
                    raw, zr, chosen = [], [], []
                    source = 'clahe_4x'
                    status, reason = 'failure', frame_error
                    before = time.perf_counter()
                    try:
                        if frame_error:
                            raise RuntimeError(frame_error)
                        x1, y1, x2, y2 = box
                        roi20 = [max(0, math.floor(x1)-20), max(0, math.floor(y1)-20),
                                 min(w, math.ceil(x2)+20), min(h, math.ceil(y2)+20)]
                        xa, ya, xb, yb = roi20
                        raw = E20.clahe_decode(frame[ya:yb, xa:xb], xa, ya) if xb > xa and yb > ya else []
                        inside = [x for x in raw if E20.in_box(x['c'], box)]
                        chosen = inside
                        if not inside:
                            source = 'zr'
                            roi10 = [max(0, math.floor(x1)-10), max(0, math.floor(y1)-10),
                                     min(w, math.ceil(x2)+10), min(h, math.ceil(y2)+10)]
                            zr = zr_crop_full(ndp, gray_frame, roi10) if roi10[2] > roi10[0] and roi10[3] > roi10[1] else []
                            chosen = [dict(text=str(t).strip(), format=str(fmt).strip().lower(), c=c)
                                      for t, fmt, c in zr if E20.in_box(c, box)]
                        status, reason = 'held', None
                        if len(chosen) == 1:
                            got = chosen[0]
                            if got['format'] in ('code128', 'code 128') and E20.in_box(got['c'], box):
                                candidate = dict(k=k, text=got['text'], c=got['c'], box=box, roi=box,
                                                 source=source, box_index=bi, output_index=len(candidates))
                                candidates.append(candidate)
                                status = 'candidate'
                            else:
                                reason = 'non_code128_or_invalid_center'
                        elif not chosen:
                            status, reason = 'empty', 'decode_failure'
                        else:
                            reason = 'multiple_outputs'
                    except BaseException as exc:
                        reason = f'{type(exc).__name__}: {exc}'
                    detail = dict(box_index=bi, box=box, source=source, status=status, reason=reason,
                                  clahe_outputs=raw, zr_outputs=[dict(text=t, format=fmt, c=c) for t, fmt, c in zr],
                                  outside_outputs=sum(not E20.in_box(x['c'], box) for x in raw)
                                      + sum(not E20.in_box(c, box) for _, _, c in zr), selected_outputs=chosen,
                                  decision=decision, decoded_ordinal=ordinal, sample=audit)
                    details.append(detail)
                    record = dict(k=k, box_index=bi, status=status, decision=decision, decoded_ordinal=ordinal,
                                  source=source, reason=reason, candidates=[c for c in candidates if c['box_index'] == bi])
                    self._box_rows.append(record)
                    if audit:
                        ref = dict(kind='sample', k=k, box_index=bi, ordinal=ordinal)
                        px = frame_hash(ref)
                        samples.append(dict(k=k, box_index=bi, ordinal=ordinal, box=box, source=source,
                                            status=status, reason=reason, clahe_outputs=raw,
                                            zr_outputs=[dict(text=t, format=fmt, c=c) for t, fmt, c in zr],
                                            selected_outputs=chosen, candidates=record['candidates'],
                                            pixel_sha256=None if px is None else px['sha256'],
                                            pixel_hash_error=pixel_error))
                if pixel is not None:
                    self._sample_rows.extend(samples)
                done = time.perf_counter()
                for c in candidates:
                    c['k'] = k
                failure_count = sum(d['status'] == 'failure' for d in details)
                row.update(decode_status='completed', decode_started=started, decode_done=done,
                           decode_ms=(done-started)*1000, decode_queue_wait_ms=(started-det_done)*1000,
                           decoded_candidates=len(candidates), decode_detail=details,
                           decode_empty=(len(candidates)==0), status='decoded_wait_merge',
                           e23_snapshot_sequence=seq, e23_snapshot_published_at=published,
                           e23_snapshot_queried_at=queried, e23_snapshot_count=len(points),
                           e23_box_count=len(boxes), e23_skip_count=len(skip_indices),
                           e23_decoded_count=len(boxes)-len(skip_indices), e23_box_failures=failure_count,
                           e23_pixel_sha256=None if pixel is None else pixel['sha256'])
                self.stage_rows.append(dict(k=k, stage='decode', status='completed', started=started, ended=done,
                                            output_count=len(candidates), empty=(len(candidates)==0),
                                            skipped=len(skip_indices), box_failures=failure_count))
                self.events.put(('aux', dict(k=k, tcap=tcap, boxes=boxes, candidates=candidates, detail=details,
                    det_done=det_done, decode_started=started, decode_done=done, decode_ms=(done-started)*1000,
                    det_timing=timing, e23_snapshot_sequence=seq, e23_snapshot_published_at=published,
                    e23_snapshot_queried_at=queried, e23_snapshot_points=points)))
        except BaseException as exc:
            self.errors.append(f'{type(exc).__name__}: {exc}')
            ready.set()

    def write_outputs(self):
        known = {(r['k'], r['box_index']) for r in self._box_rows}
        for k, req in self.requests.items():
            for bi, box in enumerate(req.get('detection_boxes') or []):
                if (k, bi) not in known:
                    self._box_rows.append(dict(k=k, box_index=bi, box=box, status='failure',
                        reason=req.get('error') or req.get('status') or 'decode_not_completed',
                        decision=None, candidates=[]))
                    known.add((k, bi))
        self.summary_data['e23'] = dict(
            detected_boxes=sum(int(r.get('boxes') or 0) for r in self.requests.values()),
            normal_skips=sum(x['status']=='skipped' for x in self._box_rows),
            actually_decoded=sum(x['status'] in ('candidate','held','empty','failure') and x.get('decoded_ordinal') is not None for x in self._box_rows),
            box_failures=sum(x['status']=='failure' for x in self._box_rows),
            candidate_boxes=sum(x['status']=='candidate' for x in self._box_rows),
            held_boxes=sum(x['status']=='held' for x in self._box_rows),
            empty_boxes=sum(x['status']=='empty' for x in self._box_rows),
            pixel_frames=len(self._pixel_rows), decode_samples=len(self._sample_rows),
            snapshot_publications=len(self._snapshot_rows),
        )
        super().write_outputs()
        for name, rows in (('e23_snapshots.jsonl', self._snapshot_rows), ('e23_boxes.jsonl', self._box_rows),
                           ('e23_skips.jsonl', [r for r in self._box_rows if r['status']=='skipped']),
                           ('e23_pixels.jsonl', self._pixel_rows), ('e23_decode_samples.jsonl', self._sample_rows)):
            (self.out/name).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
