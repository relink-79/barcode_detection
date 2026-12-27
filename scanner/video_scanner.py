"""Analyze a local recording at a controlled pace."""
import argparse
import json
import shutil
import subprocess
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scanner import (ROOT, BarcodeScanner as LiveScanner, Recorder, MODELS, DECODERS, TEST_MODELS, TEST_MODEL_SPECS, FILTERS,
                     Panorama, LiveOverlay, annotate, check_catalog, merge_inventories,
                     printed_shelf, restormer_has_room)
from lite_shelf import LiteShelfTracker


def same_footprint(a, b):
    first, second = (cv2.convexHull(np.asarray(p, dtype=np.float32)) for p in (a,b))
    overlap, _ = cv2.intersectConvexConvex(first, second)
    union = cv2.contourArea(first) + cv2.contourArea(second) - overlap
    return union > 0 and overlap / union >= .5


class BarcodeScanner(LiveScanner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen_numbers = set()
        self.tracks = []

    def track_known(self, gray, masked):
        h, w = gray.shape
        active, located = [], []
        for x,y,patch,record in self.tracks:
            ph,pw = patch.shape
            x0,y0 = max(0,x-48),max(0,y-48)
            search = gray[y0:min(h,y+ph+48), x0:min(w,x+pw+48)]
            if search.shape[0] < ph or search.shape[1] < pw:
                continue
            score = cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED)
            _, confidence, _, offset = cv2.minMaxLoc(score)
            if confidence < .995:
                continue
            nx,ny = x0+offset[0],y0+offset[1]
            points = [[u+nx-x,v+ny-y] for u,v in record['points']]
            moved = dict(record, points=points)
            cv2.fillConvexPoly(masked,cv2.convexHull(np.int32(points)),255)
            active.append((nx,ny,patch,moved))
            located.append(moved)
        self.tracks = active
        return located

    def decode(self, frame, enhance=True):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame
        h, w = gray.shape
        original = gray
        gray = gray.copy()
        tracked = self.track_known(original, gray)
        found = []

        def scan(img, label, ox=0, oy=0, scale=1):
            decoded = []
            if img.min() == img.max():
                return decoded
            for text, fmt, points in self.read_codes(img):
                pts = [[round(x / scale + ox), round(y / scale + oy)] for x,y in points]
                dec_tag = f'{self.decoder} {"FP16" if self.decoder_fp16 else "GPU"}' if self.decoder in TEST_MODEL_SPECS else self.decoder
                result = dict(text=text, format=fmt, points=pts, method=f'{dec_tag} {label}')
                decoded.append(result)
                if not any(r['text'] == text and r['format'] == fmt
                           and same_footprint(r['points'], pts) for r in found):
                    found.append(result)
            return decoded

        regions = []
        seen_crops = set()
        for (x1, y1, x2, y2), score, kind in self.backend.regions(color):
            # Include quiet zones around all edges, including vertically oriented codes.
            pad = max(12, int(max(x2-x1, y2-y1) * 0.15))
            left, top = max(0, int(x1)-pad), max(0, int(y1)-pad)
            right, bottom = min(w, int(x2)+pad), min(h, int(y2)+pad)
            if right <= left or bottom <= top:
                continue
            crop_key = (left,top,right,bottom,kind)
            if crop_key in seen_crops:
                continue
            seen_crops.add(crop_key)
            roi = gray[top:bottom, left:right]
            if roi.min() == roi.max():
                continue
            matches = []
            raw_first = self.filter_name == 'Restormer'
            if raw_first:
                matches = scan(roi, f'{self.name} ROI', left, top)
                if not restormer_has_room():
                    self.set_filter('Off')
                    self.filter_notice = 'Low memory - Restormer off'
            if self.restoration is not None and not matches:
                try:
                    restored = self.restoration.apply(roi)
                except (MemoryError, RuntimeError) as exc:
                    if not raw_first:
                        raise
                    self.set_filter('Off')
                    self.filter_notice = 'Restormer unavailable - using original'
                    print(f'{self.filter_notice}: {exc}', flush=True)
                else:
                    matches = scan(restored, f'{self.name} ROI {self.filter_name}', left, top)
            if not matches and not raw_first:
                matches = scan(roi, f'{self.name} ROI', left, top)
            if enhance and not matches:
                scale = min(3.0, max(1.0, 1000 / max(roi.shape)))
                enlarged = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                matches = scan(enlarged, f'{self.name} ROI enlarged', left, top, scale)
                if not matches:
                    contrast = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(enlarged)
                    matches = scan(contrast, f'{self.name} ROI CLAHE', left, top, scale)
                    if not matches:
                        sharp = cv2.addWeighted(contrast, 1.7, cv2.GaussianBlur(contrast, (0, 0), 1.2), -0.7, 0)
                        matches = scan(sharp, f'{self.name} ROI unsharp', left, top, scale)
                    if not matches:
                        _, binary = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                        matches = scan(binary, f'{self.name} ROI Otsu', left, top, scale)
            if not matches and x2-x1 >= 25 and y2-y1 >= 25:
                shelf = printed_shelf(gray,(x1,y1,x2,y2))
                if shelf:
                    item = dict(text=shelf, format='Shelf OCR', method='printed shelf label',
                                points=[[int(x),int(y)] for x,y in ((x1,y1),(x2,y1),(x2,y2),(x1,y2))])
                    found.append(item)
                    matches = [item]
            regions.append(dict(box=[int(x1), int(y1), int(x2), int(y2)],
                                confidence=round(score, 3),
                                label=kind, decoded=bool(matches)))
        # Whole-image fallback covers codes missed by the detector. No center restriction.
        if not getattr(self.reader, 'roi_only', False):
            scan(gray, 'full frame')
        first_reads = []
        for item in found:
            x,y,bw,bh = cv2.boundingRect(np.int32(item['points']))
            x0,y0 = max(0,x),max(0,y)
            patch = original[y0:min(h,y+bh),x0:min(w,x+bw)]
            if patch.size and min(patch.shape) >= 3 and patch.std() >= 12:
                self.tracks.append((x0,y0,patch.copy(),item))
            if item['text'] not in self.seen_numbers:
                self.seen_numbers.add(item['text'])
                first_reads.append(item)
        return dict(results=first_reads, detections=regions, observations=tracked+found)


from shelf_tracking import bridge_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-panorama', action='store_true', help='Disable route mosaic recording')
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--interval', type=float, default=.5, help='Seconds of footage between samples')
    parser.add_argument('--image', type=Path)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--frames', type=int, default=0, help='Stop after N camera frames; 0 means unlimited')
    parser.add_argument('--enhance', action='store_true', help='Enable preprocessing retries')
    parser.add_argument('--fast', action='store_false', dest='enhance', help='Disable preprocessing retries')
    parser.set_defaults(enhance=False)
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--model', type=Path, default=ROOT / 'models/barcode-yolov8s-fp16.engine')
    parser.add_argument('--device', default='0', help='CUDA device index (default 0); cpu for explicit CPU mode')
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--confidence', type=float, default=0.05)
    parser.add_argument('--detector', choices=MODELS, default='YOLO')
    parser.add_argument('--decoder', choices=DECODERS, default='ZXing')
    parser.add_argument('--restore', choices=FILTERS, default='Off')
    parser.add_argument('--shelf-boundaries',action='store_true',help='Use verified frame matches and paired shelf labels')
    args = parser.parse_args()
    boundary = args.shelf_boundaries
    requested_boundary = boundary
    lite_mode = False
    requested_lite = False
    pending_bridge = []
    if not np.isfinite(args.interval) or args.interval <= 0:
        parser.error('--interval must be positive')
    cv2.setNumThreads(2)
    recorder = Recorder(args.output)
    scanner = BarcodeScanner(args.model, args.device, args.confidence, args.imgsz, args.detector, args.decoder, args.restore)
    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise RuntimeError(f'Cannot read image: {args.image}')
        analysis = scanner.decode(frame, args.enhance)
        results = analysis['results']
        recorder.record(results)
        print(json.dumps({'count': len(results), **analysis}, ensure_ascii=False))
        return
    video_path = args.video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {video_path}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30
    stride = max(1, round(fps * args.interval))
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError('Cannot read first video frame')
    first_pending = True
    paused = not args.headless
    selection = None
    next_sample = 0.
    finished = reset_preview = False
    message = ''
    panorama = None if args.no_panorama else Panorama(args.output, boundary=boundary)
    if panorama:
        print(f'Panorama viewer: {panorama.directory / "index.html"}', flush=True)
    overlay = LiveOverlay()
    pano_preview = np.zeros((240,960,3),np.uint8)
    pano_status = 'Panorama disabled' if panorama is None else 'Starting panorama'
    force_panorama = False
    def analyze_frame(image, enhance, captured, force, reset, area, bridge):
        if reset and panorama:
            panorama.reset_preview()
        if area:
            x,y,w,h = area
            result = scanner.decode(image[y:y+h,x:x+w], enhance)
            for field in ('results','observations'):
                result[field] = [dict(item, points=[[u+x,v+y] for u,v in item['points']])
                                 for item in result[field]]
            for item in result['detections']:
                a,b,c,e = item['box']
                item['box'] = [a+x,b+y,c+x,e+y]
        else:
            result = scanner.decode(image, enhance)
        if panorama:
            result['panorama'],result['panorama_status'] = panorama.update(image,result['observations'],captured,force,bridge)
        return result
    pool = ThreadPoolExecutor(max_workers=1)
    future = None
    snapshot = None
    results = []
    detections = []
    last_text = 'Space: start | B: select area'
    enhanced = args.enhance
    processed = count = failures = 0
    scan_ms = 0
    window = 'test-tenor - Video analysis'
    requested = scanner.name
    wanted_decoder, wanted_filter = None, None
    test_mode = False
    requested_test_mode = False
    test_model = TEST_MODELS[0]
    requested_test_model = TEST_MODELS[0]
    test_fp16 = False
    requested_test_fp16 = False
    saved_normal_decoder = scanner.decoder
    controls = []
    for row, names in enumerate((DECODERS, FILTERS)):
        step = 164 if row == 0 else 180
        width = 156 if row == 0 else 168
        for index, name in enumerate(names):
            x = 140 + index * step
            y = 918 + 44 * row
            controls.append((x, y, width, row, name))
    test_controls = [
        (140, 918, 190, TEST_MODELS[0]),
        (340, 918, 190, TEST_MODELS[1]),
    ]
    test_fp16_rect = (540, 918, 240, 36)
    test_mode_rect = (800, 918, 158, 36)
    button_left, button_top, button_step, button_width = 978, 802, 113, 107

    def model_click(event, x, y, flags, param):
        nonlocal requested, wanted_decoder, wanted_filter, requested_boundary, force_panorama, requested_lite, requested_test_mode, requested_test_model, requested_test_fp16
        if panorama and event == cv2.EVENT_LBUTTONUP and 978 <= x <= 1425 and 866 <= y <= 904:
            requested_boundary = not requested_boundary
            return
        if panorama and event == cv2.EVENT_LBUTTONUP and 978 <= x <= 1425 and 910 <= y <= 948:
            force_panorama = not force_panorama
            return
        if panorama and event == cv2.EVENT_LBUTTONUP and 978 <= x <= 1425 and 954 <= y <= 992:
            requested_lite = not requested_lite
            return
        if event == cv2.EVENT_LBUTTONUP:
            tx, ty, tw, th = test_mode_rect
            if tx <= x < tx + tw and ty <= y < ty + th:
                requested_test_mode = not requested_test_mode
                return
            if test_mode:
                for left, top, width, name in test_controls:
                    if left <= x < left + width and top <= y < top + 36:
                        requested_test_model = name
                        return
                fx, fy, fw, fh = test_fp16_rect
                if fx <= x < fx + fw and fy <= y < fy + fh:
                    requested_test_fp16 = not requested_test_fp16
                    return
            for left, top, width, row, name in controls:
                if row == 0 and test_mode:
                    continue
                if left <= x < left + width and top <= y < top + 36:
                    if row == 0:
                        wanted_decoder = name
                    else:
                        wanted_filter = name
                    return
        if event == cv2.EVENT_LBUTTONUP and button_top <= y < button_top + 58:
            for index, name in enumerate(MODELS):
                left = button_left + index * button_step
                if left <= x < left + button_width:
                    requested = name
    slider = 'Video position'
    slider_created = False
    updating_slider = False
    pending_seek = None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    shown_frame = 0

    def request_seek(value):
        nonlocal pending_seek
        if not updating_slider and video_path and total_frames > 1:
            pending_seek = round(value * (total_frames - 1) / 1000)

    completed_inventories = {'normal': [], 'boundary': [], 'lite': []}
    latest_report = panorama.directory / "catalog-latest.html" if panorama else None
    check_number = 0

    def route_mode_key(p):
        if isinstance(p, LiteShelfTracker):
            return 'lite'
        return 'boundary' if getattr(p, 'tracker', None) else 'normal'

    def new_route():
        nonlocal pending_bridge
        pending_bridge = []
        nonlocal future, panorama, overlay, snapshot, results, detections, last_text, reset_preview, pano_status
        if future is not None:
            recorder.record(future.result()['results'])
            future = None
        if panorama:
            panorama.save()
            completed_inventories[route_mode_key(panorama)].append(json.loads((panorama.directory/'shelf-inventory.json').read_text()))
            panorama = LiteShelfTracker(args.output) if lite_mode else Panorama(args.output, boundary=boundary)
            panorama.save()
        overlay = LiveOverlay()
        snapshot = None
        results, detections = [], []
        last_text = ''
        scanner.tracks.clear()
        reset_preview = False
        pano_preview.fill(0)
        pano_status = 'Starting new panorama' if panorama else 'Panorama disabled'

    try:
        if not args.headless:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 1200, 760)
            cv2.setMouseCallback(window, model_click)
        while True:
            if panorama and requested_lite != lite_mode:
                lite_mode = requested_lite
                new_route()
                message = 'Lite shelf ' + ('ON (no panorama lag)' if lite_mode else 'OFF')
            if panorama and requested_boundary != boundary:
                boundary = requested_boundary
                if lite_mode:
                    lite_mode = requested_lite = False
                new_route()
                message = 'New map: boundary tracking ' + ('ON' if boundary else 'OFF')
            frame_bridge = pending_bridge
            if pending_seek is not None:
                if cap.set(cv2.CAP_PROP_POS_FRAMES, pending_seek):
                    new_route()
                    frame_bridge = []
                    preview_ok, preview_frame = cap.read()
                    if preview_ok:
                        frame = preview_frame
                        shown_frame = pending_seek
                    first_pending = preview_ok
                    finished = False
                    message = 'Seek: new route'
                else:
                    message = 'Video seek unavailable'
                pending_seek = None
            ok = False
            if not finished and future is None and not paused and time.monotonic() >= next_sample:
                if first_pending:
                    first_pending = False
                    ok = True
                else:
                    ok, incoming = cap.read()
                    if ok:
                        frame = incoming
                if ok:
                    shown_frame = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES))-1)
                    pending_bridge = bridge_frames(cap,stride,not lite_mode and boundary and panorama is not None,fps)
                else:
                    finished = True
            count += int(ok)
            if future is not None and future.done():
                analysis = future.result()
                results, detections = analysis['results'], analysis['detections']
                scan_ms = (time.monotonic() - scan_start) * 1000
                next_sample = time.monotonic() + max(.25, scan_ms / 1000)
                recorder.record(results)
                processed += 1
                if results:
                    last_text = ' | '.join(r['text'] for r in results)
                snapshot = annotate(scan_frame, analysis)
                overlay.reset(scan_frame, analysis, scan_start)
                if panorama and not reset_preview:
                    pano_preview, pano_status = analysis['panorama'], analysis['panorama_status']
                future = None
            if future is None and requested != scanner.name:
                previous = scanner.name
                try:
                    scanner.select(requested)
                    message = ''
                except Exception as exc:
                    print(f'Model switch failed: {exc}', flush=True)
                    message = f'{requested} load failed'
                    requested = previous
                    scanner.select(previous)
                snapshot = None
                overlay = LiveOverlay()
                results, detections = [], []
                last_text = ''
            if future is None:
                try:
                    if requested_test_mode != test_mode:
                        test_mode = requested_test_mode
                        if test_mode:
                            if scanner.decoder in DECODERS:
                                saved_normal_decoder = scanner.decoder
                            test_model = requested_test_model
                            test_fp16 = requested_test_fp16
                            scanner.set_decoder(test_model, fp16=test_fp16)
                            message = f'TEST: {test_model} ({"FP16" if test_fp16 else "GPU FP32"})'
                        else:
                            scanner.set_decoder(saved_normal_decoder)
                            message = f'Normal: {saved_normal_decoder}'
                    elif test_mode and (requested_test_model != test_model or requested_test_fp16 != test_fp16):
                        test_model = requested_test_model
                        test_fp16 = requested_test_fp16
                        scanner.set_decoder(test_model, fp16=test_fp16)
                        message = f'TEST: {test_model} ({"FP16" if test_fp16 else "GPU FP32"})'
                    if not test_mode and wanted_decoder is not None and wanted_decoder != scanner.decoder:
                        scanner.set_decoder(wanted_decoder)
                        saved_normal_decoder = scanner.decoder
                        message = ''
                    wanted_decoder = None
                    if wanted_filter is not None and wanted_filter != scanner.filter_name:
                        scanner.set_filter(wanted_filter)
                        message = ''
                    wanted_filter = None
                except Exception as exc:
                    message = str(exc)[:48]
                    print(f'Selection failed: {exc}', flush=True)
                    wanted_decoder, wanted_filter = None, None
            if future is None and ok:
                scan_frame = frame.copy()
                scan_start = time.monotonic()
                future = pool.submit(analyze_frame, scan_frame, enhanced, datetime.now().astimezone().isoformat(), force_panorama, reset_preview, selection, frame_bridge)
                reset_preview = False
            if not args.headless:
                aligned, tracking = overlay.draw(frame)
                if selection:
                    x,y,w,h = selection
                    aligned = aligned.copy()
                    cv2.rectangle(aligned,(x,y),(x+w-1,y+h-1),(0,220,220),2)
                live = cv2.resize(aligned, (960, 540))
                reviewed = cv2.resize(snapshot, (480, 270)) if snapshot is not None else np.zeros((270, 480, 3), np.uint8)
                panel = np.zeros((1010, 1440, 3), np.uint8)
                panel[:540, :960] = live
                panel[:270, 960:] = reviewed
                panel[660:900,:960] = pano_preview
                labels = [(20, 570, 'Space: play/pause | B: select area | A: whole frame | [ ]: interval'),
                          (980, 300, 'LAST ANALYZED FRAME'),
                          (980, 335, f'{len(detections)} detected / {len(results)} new'),
                          (980, 370, f'Decode: {scan_ms:.0f} ms'),
                          (980, 405, scanner.device_label),
                          (980, 710, 'PANORAMA: image coordinates'),
                          (980, 745, 'P: open saved barcode map'),
                          (20, 655, pano_status),
                          (20, 605, 'Last: ' + last_text[:105]),
                          (20, 637, f'Q/ESC Quit | E Enhance: {"ON" if enhanced else "OFF"} | S Photo | P Panorama map | Auto-save')]
                source = 'Done' if finished else ('Paused' if paused else 'Analyzing')
                labels.append((980, 445, f'{source} | sample every {stride/fps:.2f}s'))
                if panorama:
                    labels.append((980, 565, 'C: check books against XLSX'))
                    labels.append((980, 525, 'F: Force panorama ' + ('ON' if force_panorama else 'OFF')))
                labels.append((980, 605, 'Yellow box: analysis area'))
                if panorama:
                    labels.append((980, 645, 'R: Reset preview | N: New map'))
                if scanner.filter_notice:
                    labels.append((720, 993, scanner.filter_notice))
                if scanner.decoder_notice:
                    labels.append((720, 954, scanner.decoder_notice))
                if message:
                    labels.append((980, 485, message))
                for x, y, label in labels:
                    cv2.putText(panel, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 1, cv2.LINE_AA)
                if video_path and total_frames > 1:
                    updating_slider = True
                    try:
                        if not slider_created:
                            cv2.createTrackbar(slider, window, 0, 1000, request_seek)
                            slider_created = True
                        cv2.setTrackbarPos(slider, window, min(1000, round(1000 * shown_frame / (total_frames - 1))))
                    finally:
                        updating_slider = False
                for index, name in enumerate(MODELS):
                    left = button_left + index * button_step
                    color = (65, 110, 40) if scanner.name == name else (70, 70, 70)
                    cv2.rectangle(panel, (left, button_top), (left+button_width, button_top+58), color, -1)
                    cv2.putText(panel, f'{index+1} {name}', (left+5, button_top+36),
                                cv2.FONT_HERSHEY_SIMPLEX, .54, (255,255,255), 1, cv2.LINE_AA)
                for row, title in enumerate(('Test Dec' if test_mode else 'Decoder', 'Restore ROI')):
                    cv2.putText(panel,title,(18,944+44*row),cv2.FONT_HERSHEY_SIMPLEX,.60,(235,235,235),1,cv2.LINE_AA)
                if test_mode:
                    for left, top, width, name in test_controls:
                        color = (65,110,40) if scanner.decoder == name else (70,70,70)
                        cv2.rectangle(panel,(left,top),(left+width,top+36),color,-1)
                        cv2.putText(panel,name,(left+10,top+24),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1,cv2.LINE_AA)
                    fx, fy, fw, fh = test_fp16_rect
                    fcolor = (35,125,135) if test_fp16 else (70,70,70)
                    cv2.rectangle(panel,(fx,fy),(fx+fw,fy+fh),fcolor,-1)
                    flabel = 'FP16: ON (TRT GPU)' if test_fp16 else 'FP16: OFF (TRT GPU)'
                    cv2.putText(panel,flabel,(fx+10,fy+24),cv2.FONT_HERSHEY_SIMPLEX,.56,(255,255,255),1,cv2.LINE_AA)
                for left, top, width, row, name in controls:
                    if row == 0 and test_mode:
                        continue
                    selected = scanner.decoder if row == 0 else scanner.filter_name
                    color = (65,110,40) if name == selected else (70,70,70)
                    cv2.rectangle(panel,(left,top),(left+width,top+36),color,-1)
                    fscale = .55 if row == 0 else .65
                    cv2.putText(panel,name,(left+7,top+24),cv2.FONT_HERSHEY_SIMPLEX,fscale,(255,255,255),1,cv2.LINE_AA)
                tx, ty, tw, th = test_mode_rect
                tcolor = (30,130,210) if test_mode else (70,70,70)
                cv2.rectangle(panel,(tx,ty),(tx+tw,ty+th),tcolor,-1)
                cv2.putText(panel,'M Test: '+('ON' if test_mode else 'OFF'),
                            (tx+10,ty+24),cv2.FONT_HERSHEY_SIMPLEX,.56,(255,255,255),1,cv2.LINE_AA)
                if panorama:
                    cv2.rectangle(panel,(978,866),(1425,904),(65,110,40) if boundary else (70,70,70),-1)
                    cv2.putText(panel,'G  Shelf boundaries: '+('ON' if boundary else 'OFF'),
                                (988,892),cv2.FONT_HERSHEY_SIMPLEX,.68,(255,255,255),1,cv2.LINE_AA)
                    cv2.rectangle(panel,(978,910),(1425,948),(65,110,40) if force_panorama else (70,70,70),-1)
                    cv2.putText(panel,'F  Force panorama: '+('ON' if force_panorama else 'OFF'),
                                (988,936),cv2.FONT_HERSHEY_SIMPLEX,.68,(255,255,255),1,cv2.LINE_AA)
                    cv2.rectangle(panel,(978,954),(1425,992),(35,125,135) if lite_mode else (70,70,70),-1)
                    cv2.putText(panel,'L  Lite shelf: '+('ON' if lite_mode else 'OFF'),
                                (988,980),cv2.FONT_HERSHEY_SIMPLEX,.68,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow(window, panel)
                key = cv2.waitKey(30 if not ok else 1) & 0xff
                if key in (ord('m'), ord('M')):
                    requested_test_mode = not requested_test_mode
                if panorama and key in (ord('l'),ord('L')):
                    requested_lite = not requested_lite
                if panorama and key in (ord('g'),ord('G')):
                    requested_boundary = not requested_boundary
                if ord('1') <= key < ord('1') + len(MODELS):
                    requested = MODELS[key-ord('1')]
                if key in (27, ord('q')):
                    break
                try:
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
                if key == ord(' '):
                    paused = not paused
                if key in (ord('b'),ord('B')):
                    rw = min(960,frame.shape[1])
                    rh = max(1, round(frame.shape[0]*rw/frame.shape[1]))
                    box = cv2.selectROI('Select area - Enter confirms',cv2.resize(frame,(rw,rh)),False,False)
                    cv2.destroyWindow('Select area - Enter confirms')
                    if box[2] and box[3]:
                        x,y,w,h = box
                        sx,sy = frame.shape[1]/rw,frame.shape[0]/rh
                        selection = (int(x*sx),int(y*sy),max(1,round(w*sx)),max(1,round(h*sy)))
                if key in (ord('a'),ord('A')):
                    selection = None
                if key in (ord('['),ord(']')):
                    stride = min(max(1,round(fps*10)),max(1,round(stride/2) if key == ord('[') else stride*2))
                if key in (ord('c'), ord('C')) and panorama:
                    if future is not None:
                        future.result()
                    panorama.save()
                    report = panorama.directory/datetime.now().strftime('catalog-check-%Y%m%d-%H%M%S-%f.html')
                    try:
                        recorded = json.loads((panorama.directory/'shelf-inventory.json').read_text())
                        mode_key = route_mode_key(panorama)
                        combined = merge_inventories([*completed_inventories[mode_key], recorded])
                        check_catalog(ROOT/'csv', combined, report,
                                      fallback_folder=Path('/home/jetson/바탕화면/barcode-reader/csv'))
                        check_number += 1
                        updated = datetime.now().strftime('%H:%M:%S')
                        page = report.read_text(encoding='utf-8')
                        mode = ('초경량 서가 추적(Lite) ON' if mode_key == 'lite'
                                else ('서가 경계 추적 ON' if boundary else '서가 경계 추적 OFF'))
                        page = page.replace('</h1>', f'</h1><p>{mode} · 같은 모드의 구간만 집계</p>', 1)
                        report.write_text(page, encoding='utf-8')
                        page = page.replace('<meta charset="utf-8">', '<meta charset="utf-8"><meta http-equiv="refresh" content="3">', 1)
                        page = page.replace('</h1>', f'</h1><p>갱신 {check_number}회 · {updated} · 인식기 창에서 C를 누르면 다시 대조합니다.</p>', 1)
                        temporary = latest_report.with_suffix('.tmp')
                        temporary.write_text(page, encoding='utf-8')
                        temporary.replace(latest_report)
                    except Exception as exc:
                        message = str(exc) if isinstance(exc, ValueError) else 'Cannot read XLSX / write report'
                        print(f'Catalog check failed: {exc}', flush=True)
                    else:
                        message = f'Check #{check_number} saved {updated}'
                        browser = shutil.which('firefox')
                        uri = latest_report.resolve().as_uri()
                        try:
                            if browser:
                                subprocess.Popen([browser, '--new-window', uri], start_new_session=True)
                            elif not webbrowser.open_new(uri):
                                message = 'Report saved; browser could not open'
                        except OSError as exc:
                            message = 'Report saved; browser could not open'
                            print(f'Browser launch failed: {exc}', flush=True)
                if key == ord('p') and panorama and (panorama.directory/'index.html').exists():
                    webbrowser.open((panorama.directory/'index.html').as_uri())
                if key in (ord('f'), ord('F')) and panorama:
                    force_panorama = not force_panorama
                if key in (ord('n'), ord('N')) and panorama:
                    new_route()
                    message = 'New panorama started'
                if key in (ord('r'),ord('R')) and panorama:
                    reset_preview = True
                    pano_preview = np.zeros_like(pano_preview)
                if key == ord('e'):
                    enhanced = not enhanced
                if key == ord('s'):
                    target = args.output / (datetime.now().strftime('%Y%m%d-%H%M%S-%f') + '.png')
                    if not cv2.imwrite(str(target), frame):
                        raise RuntimeError(f'Cannot save {target}')
                    print(f'Saved: {target}', flush=True)
            if args.headless and future is None and not ok:
                if finished:
                    break
                time.sleep(.02)
            elif args.headless and future is not None:
                future.result()
            if args.frames and processed >= args.frames:
                break
        if future is not None:
            recorder.record(future.result()['results'])
            processed += 1
        print(json.dumps({'sampled_frames': count, 'decoded_frames': processed,
                          'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                          'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}), flush=True)
    finally:
        cap.release()
        pool.shutdown(wait=True)
        if panorama:
            panorama.save()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, cv2.error) as exc:
        raise SystemExit(f'Barcode Reader: {exc}')
