#!/usr/bin/env python3
"""Bounded E20 YOLO sidecar for expbench's unchanged CPU frame path."""
import json
import math
import queue
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
VIDEO_FRAMES = 4337
ENGINE = ROOT / 'engines/yolom_960_fp16.engine'


def pct(values, q):
    import numpy as np
    return float(np.percentile(values, q)) if values else None


def scheduled(k, offset):
    return 0 <= k < VIDEO_FRAMES and k % 5 == offset


def in_box(center, box):
    return center is not None and box[0] - 5 <= center[0] <= box[2] + 5 and box[1] - 5 <= center[1] <= box[3] + 5


def clahe_decode(crop, ox, oy):
    import zxingcpp
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    target = cv2.resize(gray, (crop.shape[1] * 4, crop.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
    img = cv2.createCLAHE(2.0, (8, 8)).apply(target)
    found = []
    for code in zxingcpp.read_barcodes(
        img, formats=zxingcpp.BarcodeFormat.Code128, binarizer=zxingcpp.Binarizer.LocalAverage,
        try_rotate=True, try_downscale=True, try_invert=True, return_errors=False,
    ):
        if not code.valid or not code.text:
            continue
        p = code.position
        pts = [(pt.x / 4 + ox, pt.y / 4 + oy)
               for pt in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)]
        found.append(dict(text=str(code.text).strip(), format=str(code.format).strip().lower(),
                          c=[sum(x for x, _ in pts) / 4, sum(y for _, y in pts) / 4]))
    return found


def decode_boxes(frame, boxes, ndp):
    from e16a_cache import zr_crop_full
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    candidates, details = [], []
    for raw_box in boxes:
        box = [float(x) for x in raw_box]
        x1, y1, x2, y2 = box
        roi20 = [max(0, math.floor(x1) - 20), max(0, math.floor(y1) - 20),
                 min(w, math.ceil(x2) + 20), min(h, math.ceil(y2) + 20)]
        x1c, y1c, x2c, y2c = roi20
        raw = clahe_decode(frame[y1c:y2c, x1c:x2c], x1c, y1c) if x2c > x1c and y2c > y1c else []
        inside = [x for x in raw if in_box(x['c'], box)]
        zr = []
        source = 'clahe_4x'
        chosen = inside
        if not inside:
            source = 'zr'
            roi10 = [max(0, math.floor(x1) - 10), max(0, math.floor(y1) - 10),
                     min(w, math.ceil(x2) + 10), min(h, math.ceil(y2) + 10)]
            zr = zr_crop_full(ndp, gray, roi10) if roi10[2] > roi10[0] and roi10[3] > roi10[1] else []
            chosen = [dict(text=str(t).strip(), format=str(fmt).strip().lower(), c=c)
                      for t, fmt, c in zr if in_box(c, box)]
        status, reason = 'held', None
        if len(chosen) == 1:
            item = chosen[0]
            if item['format'] in ('code128', 'code 128') and in_box(item['c'], box):
                candidates.append(dict(k=None, text=item['text'], c=item['c'], box=box, roi=box, source=source))
                status = 'candidate'
            else:
                reason = 'non_code128_or_invalid_center'
        elif not chosen:
            status, reason = 'empty', 'decode_failure'
        else:
            reason = 'multiple_outputs'
        details.append(dict(box=box, source=source, status=status, reason=reason,
                            clahe_outputs=raw, zr_outputs=[dict(text=t, format=fmt, c=c) for t, fmt, c in zr],
                            outside_outputs=sum(not in_box(x['c'], box) for x in raw)
                            + sum(not in_box(c, box) for _, _, c in zr), selected_outputs=chosen))
    return candidates, details


class E20Aux:
    def __init__(self, mode, offset, model, first, width, height, total, out):
        assert mode in ('base', 'det', 'assist', 'c') and 0 <= offset <= 4 and total == VIDEO_FRAMES
        self.mode, self.offset, self.model = mode, offset, str(model or ENGINE)
        self.first, self.width, self.height, self.total = first.copy(), width, height, total
        self.out = Path(out)
        self.det_q, self.decode_q, self.events = queue.Queue(1), queue.Queue(1), queue.SimpleQueue()
        self.requests = {} if mode in ('base', 'c') else {k: dict(k=k, status='not_submitted') for k in range(offset, total, 5)}
        self.base_rows, self.merges, self.det_rows = [], {}, {}
        self.accepted, self.errors = [], []
        self.queue_max = dict(detection=0, decoding=0)
        self.ready = []
        self.threads = []
        self.det_ready, self.decode_ready = threading.Event(), threading.Event()
        self.det_thread = self.decode_thread = self.merge_thread = None
        self.started = self.ended = None
        self.summary_data = None

    def prepare(self):
        if self.mode in ('base', 'c'):
            return
        self.merge_stop = object()
        if self.mode == 'assist':
            self.merge_thread = threading.Thread(target=self._merge_loop, daemon=True, name='e20-merge')
            self.merge_thread.start()
        self.det_thread = threading.Thread(target=self._detect_loop, args=(self.det_ready,), daemon=True, name='e20-yolo')
        self.det_thread.start()
        if self.mode == 'assist':
            self.decode_thread = threading.Thread(target=self._decode_loop, args=(self.decode_ready,), daemon=True, name='e20-decode')
            self.decode_thread.start()
        self.ready = [self.det_ready] + ([self.decode_ready] if self.mode == 'assist' else [])
        for ev in self.ready:
            if not ev.wait(180):
                raise TimeoutError('E20 worker preparation timed out')
        if self.errors:
            raise RuntimeError('E20 worker preparation failed: ' + self.errors[0])

    def mark_start(self):
        self.started = (time.perf_counter(), time.process_time())

    def submit(self, k, tcap, frame):
        if self.mode in ('base', 'c') or not scheduled(k, self.offset):
            return
        row = self.requests[k]
        row.update(tcap=tcap, enqueued=time.perf_counter(), status='queued_detection')
        item = (k, tcap, frame)
        try:
            self.det_q.put_nowait(item)
            self.queue_max['detection'] = max(self.queue_max['detection'], self.det_q.qsize())
        except queue.Full:
            row.update(status='dropped_detection_queue', completed=False)

    def base_done(self, k, tcap, points, done):
        self.base_rows.append(dict(k=k, tcap=tcap, base_record=done))
        if self.mode == 'assist' and k in self.requests and self.requests[k].get('tcap') is not None:
            self.events.put(('base', dict(k=k, tcap=tcap, points=points, done=done)))

    def _detect_loop(self, ready):
        try:
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(1)
            model = YOLO(self.model, task='detect')
            kw = dict(imgsz=960, conf=0.25, iou=0.7, rect=False, device='cuda', verbose=False)

            def detect(frame):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                result = model.predict(frame, **kw)[0]
                e1.record()
                t = time.perf_counter()
                xyxy, cls, conf = result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()
                transfer = (time.perf_counter() - t) * 1000
                e1.synchronize()
                boxes = [list(map(float, b)) for b, cl in zip(xyxy, cls) if result.names[int(cl)] == '1D']
                return boxes, dict(pre_ms=result.speed['preprocess'], inference_ms=result.speed['inference'],
                                   post_ms=result.speed['postprocess'], transfer_ms=transfer,
                                   gpu_ms=e0.elapsed_time(e1))

            for _ in range(5):
                detect(self.first)
            torch.cuda.synchronize()
            ready.set()
            while True:
                item = self.det_q.get()
                if item is None:
                    break
                k, tcap, frame = item
                row = self.requests[k]
                started = time.perf_counter()
                try:
                    boxes, timing = detect(frame)
                    done = time.perf_counter()
                    row.update(det_started=started, det_done=done, det_queue_wait_ms=(started-row['enqueued'])*1000,
                               det_ms=(done-started)*1000, det_timing=timing, boxes=len(boxes), detection_boxes=boxes)
                    if self.mode == 'det':
                        row.update(status='completed', completed=True, completed_at=done)
                    else:
                        task = (k, tcap, frame, boxes, done, timing)
                        row['status'] = 'queued_decoding'
                        try:
                            self.decode_q.put_nowait(task)
                            self.queue_max['decoding'] = max(self.queue_max['decoding'], self.decode_q.qsize())
                        except queue.Full:
                            row.update(status='dropped_decode_queue', completed=False)
                except BaseException as e:
                    row.update(status='error_detection', completed=False, error=f'{type(e).__name__}: {e}')
                    self.errors.append(row['error'])
        except BaseException as e:
            self.errors.append(f'{type(e).__name__}: {e}')
            ready.set()

    def _decode_loop(self, ready):
        try:
            import e13_offline as E13
            from nd import NDPipeline
            import zxingcpp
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
                from e16a_cache import zr_crop_full
                zr_crop_full(ndp, gray_first, [600, 300, 1000, 500])
            ready.set()
            while True:
                item = self.decode_q.get()
                if item is None:
                    break
                k, tcap, frame, boxes, det_done, timing = item
                started = time.perf_counter()
                try:
                    candidates, detail = decode_boxes(frame, boxes, ndp)
                    for c in candidates:
                        c['k'] = k
                    done = time.perf_counter()
                    self.requests[k]['status'] = 'decoded_wait_merge'
                    self.events.put(('aux', dict(k=k, tcap=tcap, boxes=boxes, candidates=candidates, detail=detail,
                                                  det_done=det_done, decode_started=started, decode_done=done,
                                                  decode_ms=(done-started)*1000, det_timing=timing)))
                except BaseException as e:
                    row = self.requests[k]
                    row.update(status='error_decode', completed=False, error=f'{type(e).__name__}: {e}')
                    self.errors.append(row['error'])
        except BaseException as e:
            self.errors.append(f'{type(e).__name__}: {e}')
            ready.set()

    def _merge_loop(self):
        from e16a_cache import merge_frame
        bases, aux = {}, {}
        while True:
            kind, item = self.events.get()
            if kind == 'stop':
                return
            k = item['k']
            (bases if kind == 'base' else aux)[k] = item
            if k not in bases or k not in aux:
                continue
            b, a = bases.pop(k), aux.pop(k)
            start = time.perf_counter()
            row = self.requests[k]
            try:
                accepted, stats = merge_frame(b['points'], a['candidates'])
                done = time.perf_counter()
            except BaseException as e:
                row.update(status='error_merge', completed=False, error=f'{type(e).__name__}: {e}')
                self.errors.append(row['error'])
                continue
            row.update(status='completed', completed=True, completed_at=done,
                       base_record=b['done'], det_done=a['det_done'], decode_started=a['decode_started'],
                       decode_done=a['decode_done'], merge_started=start, merge_done=done,
                       decode_queue_wait_ms=(a['decode_started']-a['det_done'])*1000,
                       decode_ms=a['decode_ms'], merge_ms=(done-start)*1000,
                       latency_ms=(done-row['tcap'])*1000, candidates=len(a['candidates']),
                       accepted=len(accepted), merge_stats=stats)
            self.merges[k] = dict(k=k, base_record=b['done'], detection_done=a['det_done'],
                                  decode_done=a['decode_done'], merge_start=start, merge_done=done,
                                  candidates=a['candidates'], accepted=accepted, stats=stats,
                                  detections=a['boxes'], decode_detail=a['detail'])
            self.accepted.extend(dict(k=k, text=x['text'], c=x['c'], box=x['box'], source=x['source']) for x in accepted)

    def finish(self):
        if self.mode in ('det', 'assist'):
            try:
                self.det_q.put(None, timeout=30)
            except queue.Full:
                self.errors.append('detection queue could not be stopped in 30 seconds')
            self.det_thread.join(timeout=30)
            if self.det_thread.is_alive():
                self.errors.append('detection thread did not stop in 30 seconds')
            if self.mode == 'assist':
                try:
                    self.decode_q.put(None, timeout=30)
                except queue.Full:
                    self.errors.append('decode queue could not be stopped in 30 seconds')
                self.decode_thread.join(timeout=30)
                if self.decode_thread.is_alive():
                    self.errors.append('decode thread did not stop in 30 seconds')
                self.events.put(('stop', None))
                self.merge_thread.join(timeout=30)
                if self.merge_thread.is_alive():
                    self.errors.append('merge thread did not stop in 30 seconds')
        for k, row in self.requests.items():
            if row['status'] == 'not_submitted':
                row['status'] = 'input_missing'
            elif row['status'] in ('queued_detection', 'queued_decoding', 'decoded_wait_merge'):
                row['status'] = 'incomplete'
            if row['status'] == 'completed':
                row['latency_ms'] = (row['completed_at'] - row['tcap']) * 1000
                if self.mode == 'det':
                    row['det_latency_ms'] = row['latency_ms']
        if self.started is not None:
            self.ended = (time.perf_counter(), time.process_time())
        completed = [r for r in self.requests.values() if r.get('completed') is True]
        self.summary_data = dict(
            mode=self.mode, offset=self.offset, expected=len(self.requests), submitted=sum(r.get('tcap') is not None for r in self.requests.values()),
            completed=len(completed), failed=len(self.requests)-len(completed), status_counts=dict(Counter(r['status'] for r in self.requests.values())),
            detector_queue_max=self.queue_max['detection'], decoder_queue_max=self.queue_max['decoding'],
            detection_p95_ms=pct([r['det_latency_ms'] for r in completed if 'det_latency_ms' in r], 95),
            completion_p95_ms=pct([r['latency_ms'] for r in completed], 95),
            completion_p99_ms=pct([r['latency_ms'] for r in completed], 99),
            completion_max_ms=max((r['latency_ms'] for r in completed), default=None),
            error_count=len(self.errors), errors=self.errors,
            process_cpu_s=None if self.started is None or self.ended is None else self.ended[1]-self.started[1],
            wall_s=None if self.started is None or self.ended is None else self.ended[0]-self.started[0],
            cpu_s_per_video_s=None if self.started is None or self.ended is None else (self.ended[1]-self.started[1])/(self.total/30),
        )
        self.write_outputs()
        return self.summary_data

    def write_outputs(self):
        self.out.mkdir(parents=True, exist_ok=True)
        for name, rows in (('e20_base.jsonl', sorted(self.base_rows, key=lambda row: row['k'])),
                           ('e20_aux.jsonl', list(self.requests.values())),
                           ('e20_merge.jsonl', [self.merges[k] for k in sorted(self.merges)])):
            (self.out/name).write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows), encoding='utf-8')
        if self.summary_data is not None:
            (self.out/'e20_aux_summary.json').write_text(json.dumps(self.summary_data, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
            (self.out/'e20_cpu.json').write_text(json.dumps(dict(
                boundary='immediately before first cap.read through final sidecar merge',
                wall_start=None if self.started is None else self.started[0],
                wall_end=None if self.ended is None else self.ended[0],
                process_cpu_s=self.summary_data['process_cpu_s'],
                video_s=self.total/30,
                cpu_s_per_video_s=self.summary_data['cpu_s_per_video_s']), indent=1)+'\n', encoding='utf-8')


def run_self_checks():
    assert [sum(scheduled(k, o) for k in range(VIDEO_FRAMES)) for o in range(5)] == [868, 868, 867, 867, 867]
    import tempfile
    import numpy as np
    with tempfile.TemporaryDirectory() as temp:
        common = E20Aux('c', 0, 'unused', np.zeros((1, 1, 3), dtype=np.uint8), 1, 1, VIDEO_FRAMES, temp)
        common.prepare()
        common.mark_start()
        common.base_done(1, 0.1, [], 0.2)
        common.base_done(0, 0.0, [], 0.1)
        assert common.finish()['expected'] == 0
        rows = [json.loads(line) for line in (Path(temp)/'e20_base.jsonl').read_text().splitlines()]
        assert [r['k'] for r in rows] == [0, 1]
    from e16a_cache import merge_checked
    import random
    got, stats = merge_checked([('0123456', [10, 10])], [
        dict(box=[0, 0, 20, 10], text='0123456', c=[11, 10]),
        dict(box=[30, 0, 50, 10], text='0654321', c=[40, 5]),
    ], random.Random(20261220))
    assert len(got) == 1 and got[0]['text'] == '0654321' and stats['duplicates'] == 1


if __name__ == '__main__':
    run_self_checks()
    print('E20 sidecar self-checks passed')
