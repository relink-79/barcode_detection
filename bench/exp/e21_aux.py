#!/usr/bin/env python3
"""E21-only queue sizing, stage evidence, GC and input timing."""
import gc
import json
import queue
import threading
import time
from pathlib import Path

from e16a_cache import merge_frame
from e20_aux import E20Aux, VIDEO_FRAMES, scheduled, decode_boxes, pct


class CountedQueue(queue.Queue):
    """The queue's internal hooks run under its mutex, so high-water is exact."""
    def __init__(self, maxsize):
        self.high_water = 0
        self.transitions = []
        super().__init__(maxsize)

    def _put(self, item):
        super()._put(item)
        depth = sum(x is not None for x in self.queue)
        self.high_water = max(self.high_water, depth)
        self.transitions.append((time.perf_counter(), 'put', depth))

    def _get(self):
        item = super()._get()
        depth = sum(x is not None for x in self.queue)
        self.transitions.append((time.perf_counter(), 'get', depth))
        return item


class E21Aux(E20Aux):
    def __init__(self, mode, offset, model, first, width, height, total, out, decode_queue_limit):
        assert decode_queue_limit in (1, 4)
        super().__init__(mode, offset, model, first, width, height, total, out)
        self.decode_queue_limit = decode_queue_limit
        self.det_q = CountedQueue(1)
        self.decode_q = CountedQueue(decode_queue_limit)
        self.input_rows = {k: {'k': k, 'scheduled_aux': scheduled(k, offset)} for k in range(total)}
        self.stage_rows = []
        self.gc_rows = []
        self.gc_callback = self._gc_event
        self.gc_enabled_before = None
        self.gc_threshold_before = None
        self.manual_gc = None
        self._input_lock = threading.Lock()
        self._started_at = None
        self._gc_callback_added = False

    def prepare(self):
        super().prepare()
        self.gc_enabled_before = gc.isenabled()
        self.gc_threshold_before = gc.get_threshold()
        gc.callbacks.append(self.gc_callback)
        self._gc_callback_added = True
        t0 = time.perf_counter()
        collected = gc.collect()
        self.manual_gc = dict(start=t0, end=time.perf_counter(), duration_ms=(time.perf_counter()-t0)*1000,
                              collected=collected, enabled_before=self.gc_enabled_before,
                              enabled_after=gc.isenabled(), threshold_before=self.gc_threshold_before,
                              threshold_after=gc.get_threshold())

    def _gc_event(self, phase, info):
        self.gc_rows.append(dict(phase=phase, t=time.perf_counter(), generation=info.get('generation'),
                                 collected=info.get('collected'), uncollectable=info.get('uncollectable')))

    def mark_start(self):
        super().mark_start()
        self._started_at = self.started[0]

    def record_read_start(self, k, t):
        self.input_rows[k]['read_start'] = t

    def record_read_end(self, k, t):
        self.input_rows[k]['read_end'] = t

    def record_tcap(self, k, tcap, scheduled_t):
        self.input_rows[k].update(tcap=tcap, scheduled_t=scheduled_t, lateness_ms=(tcap-scheduled_t)*1000)

    def record_slot(self, k, t):
        self.input_rows[k]['slot_handoff'] = t

    def submit(self, k, tcap, frame):
        if scheduled(k, self.offset):
            row = self.requests[k]
            row['sidecar_submit'] = time.perf_counter()
        super().submit(k, tcap, frame)
        if scheduled(k, self.offset):
            row = self.requests[k]
            if row['status'] == 'dropped_detection_queue':
                row['detection_queue_rejected_at'] = time.perf_counter()

    def base_done(self, k, tcap, points, done):
        super().base_done(k, tcap, points, done)
        self.input_rows[k].update(base_record=done, base_complete=True)
        self.stage_rows.append(dict(k=k, stage='base', status='completed', started=None, ended=done,
                                    output_count=len(points)))

    def _detect_loop(self, ready):
        try:
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(1)
            model = YOLO(self.model, task='detect')
            kw = dict(imgsz=960, conf=0.25, iou=0.7, rect=False, device='cuda', verbose=False)
            def detect(frame):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); result = model.predict(frame, **kw)[0]; e1.record()
                t = time.perf_counter()
                xyxy, cls, conf = result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()
                transfer = (time.perf_counter()-t)*1000; e1.synchronize()
                boxes = [list(map(float,b)) for b,cl in zip(xyxy,cls) if result.names[int(cl)]=='1D']
                return boxes, dict(pre_ms=result.speed['preprocess'], inference_ms=result.speed['inference'],
                                   post_ms=result.speed['postprocess'], transfer_ms=transfer, gpu_ms=e0.elapsed_time(e1))
            for _ in range(5): detect(self.first)
            torch.cuda.synchronize(); ready.set()
            while True:
                item=self.det_q.get()
                if item is None: break
                k,tcap,frame=item; row=self.requests[k]; started=time.perf_counter()
                try:
                    boxes,timing=detect(frame); done=time.perf_counter()
                    row.update(det_started=started,det_done=done,det_queue_wait_ms=(started-row['enqueued'])*1000,
                               det_ms=(done-started)*1000,det_latency_ms=(done-tcap)*1000,det_timing=timing,boxes=len(boxes),detection_boxes=boxes,
                               detection_status='completed')
                    self.stage_rows.append(dict(k=k,stage='detection',status='completed',started=started,ended=done,
                                                output_count=len(boxes),timing=timing))
                    if self.mode=='det': row.update(status='completed',completed=True,completed_at=done)
                    else:
                        row['status']='queued_decoding'; task=(k,tcap,frame,boxes,done,timing)
                        try: self.decode_q.put_nowait(task)
                        except queue.Full:
                            row.update(status='dropped_decode_queue',completed=False,decode_queue_rejected_at=time.perf_counter())
                except BaseException as e:
                    done=time.perf_counter(); row.update(status='error_detection',completed=False,error=f'{type(e).__name__}: {e}',det_started=started,det_error_at=done)
                    self.stage_rows.append(dict(k=k,stage='detection',status='error',started=started,ended=done,error=row['error']))
                    self.errors.append(row['error'])
        except BaseException as e:
            self.errors.append(f'{type(e).__name__}: {e}'); ready.set()

    def _decode_loop(self, ready):
        try:
            import cv2, zxingcpp
            import e13_offline as E13
            from nd import NDPipeline
            sample=self.first[300:500,600:1200]; gray=cv2.cvtColor(sample,cv2.COLOR_BGR2GRAY)
            resized=cv2.resize(gray,(sample.shape[1]*4,sample.shape[0]*4),interpolation=cv2.INTER_CUBIC)
            clahe=cv2.createCLAHE(2.0,(8,8)).apply(resized)
            for _ in range(3): list(zxingcpp.read_barcodes(clahe,formats=zxingcpp.BarcodeFormat.Code128,binarizer=zxingcpp.Binarizer.LocalAverage,try_rotate=True,try_downscale=True,try_invert=True,return_errors=False))
            ndp=NDPipeline(E13.SPEC,self.width,self.height); gray_first=cv2.cvtColor(self.first,cv2.COLOR_BGR2GRAY)
            for _ in range(3):
                from e16a_cache import zr_crop_full
                zr_crop_full(ndp,gray_first,[600,300,1000,500])
            ready.set()
            while True:
                item=self.decode_q.get()
                if item is None: break
                k,tcap,frame,boxes,det_done,timing=item; started=time.perf_counter(); row=self.requests[k]
                try:
                    candidates,detail=decode_boxes(frame,boxes,ndp)
                    for c in candidates: c['k']=k
                    done=time.perf_counter()
                    row.update(decode_status='completed',decode_started=started,decode_done=done,decode_ms=(done-started)*1000,
                               decode_queue_wait_ms=(started-det_done)*1000,decoded_candidates=len(candidates),
                               decode_detail=detail,decode_empty=(len(candidates)==0),status='decoded_wait_merge')
                    self.stage_rows.append(dict(k=k,stage='decode',status='completed',started=started,ended=done,
                                                output_count=len(candidates),empty=(len(candidates)==0)))
                    self.events.put(('aux',dict(k=k,tcap=tcap,boxes=boxes,candidates=candidates,detail=detail,
                                                det_done=det_done,decode_started=started,decode_done=done,
                                                decode_ms=(done-started)*1000,det_timing=timing)))
                except BaseException as e:
                    done=time.perf_counter(); row.update(status='error_decode',completed=False,decode_status='error',decode_started=started,decode_error_at=done,error=f'{type(e).__name__}: {e}')
                    self.stage_rows.append(dict(k=k,stage='decode',status='error',started=started,ended=done,error=row['error']))
                    self.errors.append(row['error'])
        except BaseException as e:
            self.errors.append(f'{type(e).__name__}: {e}'); ready.set()

    def _merge_loop(self):
        bases,aux={},{}
        while True:
            kind,item=self.events.get()
            if kind=='stop': return
            k=item['k']; (bases if kind=='base' else aux)[k]=item
            if k not in bases or k not in aux: continue
            b,a=bases.pop(k),aux.pop(k); start=time.perf_counter(); row=self.requests[k]
            try:
                accepted,stats=merge_frame(b['points'],a['candidates'])
                # Completion is recorded after accepted output has entered the retained result list.
                self.accepted.extend(dict(k=k,text=x['text'],c=x['c'],box=x['box'],source=x['source']) for x in accepted)
                done=time.perf_counter()
            except BaseException as e:
                done=time.perf_counter(); row.update(status='error_merge',completed=False,merge_started=start,merge_error_at=done,error=f'{type(e).__name__}: {e}')
                self.stage_rows.append(dict(k=k,stage='merge',status='error',started=start,ended=done,error=row['error']))
                self.errors.append(row['error']); continue
            row.update(status='completed',completed=True,completed_at=done,base_record=b['done'],det_done=a['det_done'],
                       decode_started=a['decode_started'],decode_done=a['decode_done'],merge_started=start,merge_done=done,
                       decode_queue_wait_ms=(a['decode_started']-a['det_done'])*1000,decode_ms=a['decode_ms'],merge_ms=(done-start)*1000,
                       latency_ms=(done-row['tcap'])*1000,candidates=len(a['candidates']),accepted=len(accepted),merge_stats=stats)
            self.merges[k]=dict(k=k,base_record=b['done'],detection_done=a['det_done'],decode_done=a['decode_done'],merge_start=start,
                                merge_done=done,candidates=a['candidates'],accepted=accepted,stats=stats,detections=a['boxes'],decode_detail=a['detail'])
            self.stage_rows.append(dict(k=k,stage='merge',status='completed',started=start,ended=done,output_count=len(accepted),stats=stats))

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
            if row.get('decode_status') == 'completed' and k not in self.merges:
                row['failure_cause'] = 'base_missing_or_merge_incomplete'
        if self._gc_callback_added:
            try:
                gc.callbacks.remove(self.gc_callback)
            except ValueError:
                pass
            self._gc_callback_added = False
        if self.started is not None:
            self.ended = (time.perf_counter(), time.process_time())
        completed = [r for r in self.requests.values() if r.get('completed') is True]
        detected = [r for r in self.requests.values() if r.get('det_done') is not None]
        missing_base = sorted(set(range(self.total)) - {r['k'] for r in self.base_rows})
        from collections import Counter
        base_counts = Counter(r['k'] for r in self.base_rows)
        duplicate_base = sorted(k for k, n in base_counts.items() if n > 1)
        self.queue_max['detection'] = self.det_q.high_water
        self.queue_max['decoding'] = self.decode_q.high_water
        self.summary_data = dict(
            mode=self.mode, offset=self.offset, expected=len(self.requests),
            submitted=sum(r.get('tcap') is not None for r in self.requests.values()),
            completed=len(completed), failed=len(self.requests)-len(completed),
            status_counts=dict(__import__('collections').Counter(r['status'] for r in self.requests.values())),
            detector_queue_max=self.det_q.high_water, decoder_queue_max=self.decode_q.high_water,
            decode_queue_high_water=self.decode_q.high_water, decode_queue_limit=self.decode_queue_limit, decode_queue_transitions=len(self.decode_q.transitions),
            detection_p95_ms=pct([r['det_latency_ms'] for r in detected],95), completion_p95_ms=pct([r['latency_ms'] for r in completed],95),
            completion_p99_ms=pct([r['latency_ms'] for r in completed],99),
            completion_max_ms=max((r['latency_ms'] for r in completed),default=None),
            error_count=len(self.errors),errors=self.errors,
            process_cpu_s=None if self.started is None or self.ended is None else self.ended[1]-self.started[1],
            wall_s=None if self.started is None or self.ended is None else self.ended[0]-self.started[0],
            cpu_s_per_video_s=None if self.started is None or self.ended is None else (self.ended[1]-self.started[1])/(self.total/30),
            base_expected=self.total,base_completed=len(self.base_rows),base_missing_keys=missing_base,
            base_duplicate_keys=duplicate_base,input_rows=len(self.input_rows),
            manual_gc=self.manual_gc,gc_enabled_before=self.gc_enabled_before,gc_enabled_after=gc.isenabled(),
            gc_threshold_before=self.gc_threshold_before,gc_threshold_after=gc.get_threshold())
        self.write_outputs()
        return self.summary_data

    def write_outputs(self):
        self.out.mkdir(parents=True,exist_ok=True)
        # Reuse E20's exact record serializers; E21 artifacts are named independently.
        for name,rows in (('e21_base.jsonl',sorted(self.base_rows,key=lambda r:r['k'])),
                          ('e21_aux.jsonl',list(self.requests.values())),
                          ('e21_merge.jsonl',[self.merges[k] for k in sorted(self.merges)])):
            (self.out/name).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
        (self.out/'e21_stage_events.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in self.stage_rows),encoding='utf-8')
        (self.out/'e21_input_timing.json').write_text(json.dumps(list(self.input_rows.values()),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
        (self.out/'e21_gc.json').write_text(json.dumps(dict(rows=self.gc_rows,manual=self.manual_gc,
            enabled_before=self.gc_enabled_before,enabled_after=gc.isenabled(),threshold_before=self.gc_threshold_before,
            threshold_after=gc.get_threshold()),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
        (self.out/'e21_queue_transitions.json').write_text(json.dumps(dict(limit=self.decode_queue_limit,high_water=self.decode_q.high_water,
            transitions=self.decode_q.transitions),indent=1)+'\n',encoding='utf-8')
        if self.summary_data is not None:
            (self.out/'e21_aux_summary.json').write_text(json.dumps(self.summary_data,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
            (self.out/'e21_cpu.json').write_text(json.dumps(dict(boundary='immediately before first cap.read through final sidecar merge',
              wall_start=None if self.started is None else self.started[0],wall_end=None if self.ended is None else self.ended[0],
              process_cpu_s=self.summary_data['process_cpu_s'],video_s=self.total/30,
              cpu_s_per_video_s=self.summary_data['cpu_s_per_video_s']),indent=1)+'\n',encoding='utf-8')


def run_self_checks():
    for limit in (1,4):
        q=CountedQueue(limit)
        for i in range(limit): q.put_nowait(i)
        assert q.high_water==limit
        try: q.put_nowait('overflow')
        except queue.Full: pass
        else: raise AssertionError('full queue accepted an extra decode bundle')
        for i in range(limit): assert q.get_nowait()==i
        assert [x[2] for x in q.transitions if x[1]=='put']==list(range(1,limit+1))
        assert [x[2] for x in q.transitions if x[1]=='get']==list(reversed(range(limit)))
    accepted,_=merge_frame([], [dict(k=1150,text='0224095',c=[100.0,100.0],box=[90,90,110,110],roi=[90,90,110,110],source='test'),
                                 dict(k=1150,text='0224095',c=[210.0,170.0],box=[200,160,220,180],roi=[200,160,220,180],source='test')])
    assert len(accepted)==2 and len({tuple(x['c']) for x in accepted})==2
    assert scheduled(1150,0) is True and scheduled(1155,0) is True and scheduled(1151,0) is False
    print('E21 queue and duplicate-center self-checks passed')
