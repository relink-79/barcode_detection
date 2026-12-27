#!/usr/bin/env python3
"""Local AR0234 barcode reader. Full-frame YOLO detection and per-region decoding."""
import argparse
import csv
import json
import time
import shutil
import subprocess
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from decoding import DECODERS, TEST_MODELS, TEST_MODEL_SPECS, FILTERS, ZXing, Dynamsoft, ResNet50Onnx, CtcOnnx, Restoration, restormer_has_room
from catalog_check import check_catalog, merge_inventories
from shelf_ocr import printed_shelf
from mapping import LiveOverlay, Panorama, annotate
from lite_shelf import LiteShelfTracker

ROOT = Path(__file__).resolve().parent


from detectors import MODELS, Yolo, RtDetr, Bafalo, NoDetector


def same_footprint(a, b):
    first, second = (cv2.convexHull(np.asarray(p, dtype=np.float32)) for p in (a, b))
    overlap, _ = cv2.intersectConvexConvex(first, second)
    union = cv2.contourArea(first) + cv2.contourArea(second) - overlap
    return union > 0 and overlap / union >= 0.5


def frame_sharpness(frame, boxes=()):
    """Fast Laplacian sharpness score, prioritizing undecoded barcode regions when present."""
    if frame is None or frame.size == 0:
        return 0.0
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if boxes:
        scores = []
        for x1, y1, x2, y2 in boxes:
            pad = 36
            l, t = max(0, int(x1) - pad), max(0, int(y1) - pad)
            r, b = min(w, int(x2) + pad), min(h, int(y2) + pad)
            if r - l >= 16 and b - t >= 16:
                crop = gray[t:b, l:r]
                if max(crop.shape) > 256:
                    scale = 256.0 / max(crop.shape)
                    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                scores.append(float(cv2.Laplacian(crop, cv2.CV_32F).var()))
        if scores:
            return max(scores)
    band = gray[h // 5:4 * h // 5, :]
    small = cv2.resize(band, (640, max(1, round(band.shape[0] * 640 / w))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_32F).var())


def select_sharpest_window(cap, first_frame, stride, boxes, track_bridge, fps):
    """Evaluate all frames in the video stride window and return the sharpest one."""
    best_frame = first_frame
    best_score = frame_sharpness(first_frame, boxes)
    bridge = []
    every = max(1, round(fps / 10)) if np.isfinite(fps) else 1
    for step in range(1, stride):
        ok, cand = cap.read()
        if not ok:
            break
        sc = frame_sharpness(cand, boxes)
        if sc > best_score:
            best_score = sc
            best_frame = cand
        if track_bridge and step % every == 0:
            ch, cw = cand.shape[:2]
            bridge.append(cv2.resize(
                cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY),
                (640, max(1, round(ch * 640 / cw))),
                interpolation=cv2.INTER_AREA,
            ))
    return best_frame, bridge, best_score


class BarcodeScanner:
    def __init__(self, model, device='0', confidence=0.05, imgsz=960, detector='YOLO', decoder='ZXing', restoration='Off'):
        import torch
        torch.set_num_threads(3)
        self.yolo_args = (model, device, confidence, imgsz)
        self.tracks = []
        self.backend = None
        self.select(detector)
        self.decoder_notice = ""
        self.decoder_fp16 = False
        self.reader = None
        self.set_decoder(decoder)
        self.filter_notice = ''
        self.restoration, self.filter_name = None, 'Off'
        self.set_filter(restoration)

    def reset_tracks(self):
        self.tracks = []

    def track_known(self, gray, masked):
        h, w = gray.shape
        active, located = [], []
        for x, y, patch, record in self.tracks:
            ph, pw = patch.shape
            x0, y0 = max(0, x - 48), max(0, y - 48)
            search = gray[y0:min(h, y + ph + 48), x0:min(w, x + pw + 48)]
            if search.shape[0] < ph or search.shape[1] < pw:
                continue
            score = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
            _, confidence, _, offset = cv2.minMaxLoc(score)
            if confidence < 0.995:
                continue
            nx, ny = x0 + offset[0], y0 + offset[1]
            points = [[u + nx - x, v + ny - y] for u, v in record['points']]
            moved = dict(record, points=points)
            cv2.fillConvexPoly(masked, cv2.convexHull(np.int32(points)), 255)
            active.append((nx, ny, patch, moved))
            located.append(moved)
        self.tracks = active
        return located

    def set_decoder(self, name, fp16=False):
        import gc
        import torch
        self.decoder_notice = ''
        self.reader = None
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        if name in TEST_MODEL_SPECS:
            spec = TEST_MODEL_SPECS[name]
            engine = spec['fp16_engine'] if fp16 else spec['fp32_engine']
            tag = f'{name} {"FP16" if fp16 else "GPU"}'
            try:
                reader = CtcOnnx(path=spec['onnx'], engine_path=engine)
                list(reader.read(np.full((64,256),255,np.uint8)))
            except Exception as exc:
                self.use_backup(exc, tag)
                return
            self.reader, self.decoder, self.decoder_fp16 = reader, name, bool(fp16)
            return
        if name == 'Dynamsoft AI':
            try:
                reader = Dynamsoft()
                list(reader.read(np.full((96,160),255,np.uint8)))
            except Exception as exc:
                self.use_backup(exc, 'Dynamsoft AI')
                return
        elif name == 'CTC v2 GPU':
            try:
                reader = CtcOnnx(
                    path=ROOT / 'models/ctc_barcode_decoder_v2.onnx',
                    engine_path=ROOT / 'models/ctc_v2_fp32.engine',
                )
                list(reader.read(np.full((64,256),255,np.uint8)))
            except Exception as exc:
                self.use_backup(exc, 'CTC v2 GPU')
                return
        elif name == 'CTC v2 FP16':
            try:
                reader = CtcOnnx(
                    path=ROOT / 'models/ctc_barcode_decoder_v2.onnx',
                    engine_path=ROOT / 'models/ctc_v2_fp16.engine',
                )
                list(reader.read(np.full((64,256),255,np.uint8)))
            except Exception as exc:
                self.use_backup(exc, 'CTC v2 FP16')
                return
        else:
            reader = ZXing()
        self.reader, self.decoder, self.decoder_fp16 = reader, name, False

    def use_backup(self, error, failed=None):
        source = failed or self.decoder
        self.reader, self.decoder, self.decoder_fp16 = ZXing(), 'ZXing', False
        self.decoder_notice = f'{source} unavailable - using ZXing'
        print(f'{self.decoder_notice}: {error}', flush=True)

    def read_codes(self, image):
        if self.decoder != 'ZXing':
            try:
                return list(self.reader.read(image))
            except Exception as exc:
                self.use_backup(exc)
        return self.reader.read(image)

    def set_filter(self, name):
        self.filter_notice = ''
        self.restoration, self.filter_name = None, 'Off'
        try:
            restored = None if name == 'Off' else Restoration(name, self.yolo_args[1])
            if restored is not None:
                restored.apply(np.zeros((64,96),np.uint8))
        except MemoryError:
            self.filter_notice = 'Low memory - restoration off'
            return
        self.restoration, self.filter_name = restored, name

    def select(self, name):
        import gc
        import torch
        self.backend = None
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        if name == 'YOLO':
            backend = Yolo(*self.yolo_args)
        elif name == 'RT-DETR':
            backend = RtDetr()
        elif name == 'BaFaLo':
            backend = Bafalo()
        else:
            backend = NoDetector()
        backend.regions(np.zeros((320, 480, 3), np.uint8))
        self.backend = backend
        self.name, self.device_label = name, backend.label
        print('Detector:', self.device_label, flush=True)

    def decode(self, frame, enhance=True, skip_known=False, sharp_first=False, yolo_960=False, rot90_mode=False, shelf_ocr=False):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame
        h, w = gray.shape
        original = gray
        tracked = []
        if skip_known:
            gray = gray.copy()
            tracked = self.track_known(original, gray)
        elif self.tracks:
            self.tracks = []
        found = []

        def scan(img, label, ox=0, oy=0, scale=1):
            decoded = []
            if img.size == 0 or img.min() == img.max():
                return decoded
            for text, fmt, points in self.read_codes(img):
                pts = [[round(x / scale + ox), round(y / scale + oy)] for x,y in points]
                dec_tag = f'{self.decoder} {"FP16" if self.decoder_fp16 else "GPU"}' if self.decoder in TEST_MODEL_SPECS else self.decoder
                result = dict(text=text, format=fmt, points=pts, method=f'{dec_tag} {label}')
                decoded.append(result)
                center = np.mean(pts, axis=0)
                # Preserve multiple physical copies of the same code in different places.
                if not any(r['text'] == text and r['format'] == fmt
                           and np.linalg.norm(np.mean(r['points'], axis=0) - center) < 30 for r in found):
                    found.append(result)
            return decoded

        regions = []
        if rot90_mode and self.name == 'YOLO':
            rot = cv2.rotate(color, cv2.ROTATE_90_COUNTERCLOCKWISE)
            rh, rw = rot.shape[:2]  # rh == w, rw == h
            old_conf = self.backend.options.get('conf', self.yolo_args[2])
            self.backend.options['conf'] = min(old_conf, 0.03)
            try:
                if yolo_960 and (rh != 960 or rw != 960):
                    det_img = cv2.resize(rot, (960, 960), interpolation=cv2.INTER_AREA)
                    sx, sy = rw / 960.0, rh / 960.0
                    rot_boxes = [
                        ([u1 * sx, v1 * sy, u2 * sx, v2 * sy], score, kind)
                        for (u1, v1, u2, v2), score, kind in self.backend.regions(det_img)
                    ]
                else:
                    rot_boxes = list(self.backend.regions(rot))
            finally:
                self.backend.options['conf'] = old_conf
            # Map 90° CCW boxes (u, v) back to original (x = w - v, y = u)
            raw_regions = [
                ([max(0.0, w - v2), max(0.0, u1), min(float(w), w - v1), min(float(h), u2)], score, kind)
                for (u1, v1, u2, v2), score, kind in rot_boxes
            ]
        elif yolo_960 and self.name == 'YOLO' and (h != 960 or w != 960):
            det_img = cv2.resize(color, (960, 960), interpolation=cv2.INTER_AREA)
            sx, sy = w / 960.0, h / 960.0
            raw_regions = [
                ([x1 * sx, y1 * sy, x2 * sx, y2 * sy], score, kind)
                for (x1, y1, x2, y2), score, kind in self.backend.regions(det_img)
            ]
        else:
            raw_regions = list(self.backend.regions(color))
        if sharp_first and len(raw_regions) > 1:
            def _roi_sharp(entry):
                (rx1, ry1, rx2, ry2), _, _ = entry
                rl, rt = max(0, int(rx1)), max(0, int(ry1))
                rr, rb = min(w, int(rx2)), min(h, int(ry2))
                if rr - rl < 8 or rb - rt < 8:
                    return 0.0
                return float(cv2.Laplacian(gray[rt:rb, rl:rr], cv2.CV_32F).var())
            raw_regions.sort(key=_roi_sharp, reverse=True)
        for (x1, y1, x2, y2), score, kind in raw_regions:
            # Include quiet zones around all edges, including vertically oriented codes.
            bw, bh = x2 - x1, y2 - y1
            if rot90_mode:
                if bh >= bw:
                    pad_y = max(16, int(bh * 0.14))
                    pad_x = max(12, int(bw * 0.15))
                else:
                    pad_x = max(16, int(bw * 0.14))
                    pad_y = max(12, int(bh * 0.15))
                left, top = max(0, int(x1) - pad_x), max(0, int(y1) - pad_y)
                right, bottom = min(w, int(x2) + pad_x), min(h, int(y2) + pad_y)
            else:
                pad = max(12, int(max(bw, bh) * 0.15))
                left, top = max(0, int(x1)-pad), max(0, int(y1)-pad)
                right, bottom = min(w, int(x2)+pad), min(h, int(y2)+pad)
            if right <= left or bottom <= top:
                continue
            roi = gray[top:bottom, left:right]
            if skip_known:
                box_poly = [[int(x1), int(y1)], [int(x2), int(y1)], [int(x2), int(y2)], [int(x1), int(y2)]]
                if roi.min() == roi.max() or any(same_footprint(box_poly, t['points']) for t in tracked):
                    regions.append(dict(box=[int(x1), int(y1), int(x2), int(y2)],
                                        confidence=round(score, 3),
                                        label=kind, decoded=True))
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
            if shelf_ocr and not matches and x2-x1 >= 25 and y2-y1 >= 25:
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
        if skip_known:
            for item in found:
                x, y, bw, bh = cv2.boundingRect(np.int32(item['points']))
                x0, y0 = max(0, x), max(0, y)
                patch = original[y0:min(h, y + bh), x0:min(w, x + bw)]
                if patch.size and min(patch.shape) >= 3 and patch.std() >= 12:
                    self.tracks.append((x0, y0, patch.copy(), item))
            return dict(results=tracked + found, detections=regions)
        return dict(results=found, detections=regions)


class Recorder:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / ('scans-' + datetime.now().strftime('%Y%m%d') + '.csv')
        self.seen = {}

    def record(self, results):
        for item in results:
            key = (item['format'], item['text'])
            now = time.monotonic()
            if now - self.seen.get(key, -100) < 5:
                continue
            self.seen[key] = now
            new = not self.path.exists() or self.path.stat().st_size == 0
            with self.path.open('a', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                if new:
                    writer.writerow(['time', 'format', 'text', 'method'])
                # Protect text values if opened in a spreadsheet.
                value = item['text']
                if value.startswith(('=', '+', '-', '@', '\t', '\r')):
                    value = "'" + value
                writer.writerow([datetime.now().astimezone().isoformat(), item['format'], value, item['method']])
            print(json.dumps(item, ensure_ascii=False), flush=True)


def camera_open(device, width, height):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open camera {device}. Close other camera apps and check the USB cable.')
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


from shelf_tracking import bridge_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-panorama', action='store_true', help='Disable route mosaic recording')
    parser.add_argument('--camera', default='/dev/video0')
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--frames', type=int, default=0, help='Stop after N camera frames; 0 means unlimited')
    parser.add_argument('--enhance', action='store_true', help='Enable preprocessing retries')
    parser.add_argument('--fast', action='store_false', dest='enhance', help='Disable preprocessing retries')
    parser.set_defaults(enhance=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--model', type=Path, default=ROOT / 'models/barcode-yolov8s-fp16.engine')
    parser.add_argument('--device', default='0', help='CUDA device index (default 0); cpu for explicit CPU mode')
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--confidence', type=float, default=0.05)
    parser.add_argument('--detector', choices=MODELS, default='YOLO')
    parser.add_argument('--decoder', choices=DECODERS, default='CTC v2 FP16')
    parser.add_argument('--restore', choices=FILTERS, default='Off')
    parser.add_argument('--force-960', action='store_true', help='Force resize input frame to 960x960 before detection')
    parser.add_argument('--shelf-boundaries',action='store_true',help='Use verified frame matches and paired shelf labels')
    args = parser.parse_args()
    boundary = args.shelf_boundaries
    requested_boundary = boundary
    lite_mode = not boundary
    requested_lite = lite_mode
    force_960 = args.force_960
    prev_force_960 = force_960
    pending_bridge = []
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
    try:
        cap = camera_open(args.camera, args.width, args.height)
    except RuntimeError:
        if args.headless:
            raise
        cap = cv2.VideoCapture()
    video_path = None
    writer = None
    reset_preview = False
    video_index = 0
    stride = 1
    finished = False
    message = ''
    frame = np.zeros((540,960,3),np.uint8)
    panorama = None if args.no_panorama else (LiteShelfTracker(args.output) if lite_mode else Panorama(args.output, boundary=boundary))
    if panorama and not lite_mode:
        print(f'Panorama viewer: {panorama.directory / "index.html"}', flush=True)
    overlay = LiveOverlay()
    pano_preview = np.zeros((240,960,3),np.uint8)
    pano_status = 'Panorama disabled' if panorama is None else ('Lite shelf: waiting for first shelf label' if lite_mode else 'Starting panorama')
    force_panorama = False
    sharp_select = True
    rot90_mode = True
    shelf_ocr_mode = False
    best_live = None  # (score, frame, monotonic_ts)
    def analyze_frame(image, enhance_perf, use_960, captured, force, reset, bridge, use_sharp=False, use_rot90=False, use_ocr=False):
        if reset and panorama:
            panorama.reset_preview()
        result = scanner.decode(image, enhance=False, skip_known=enhance_perf, sharp_first=use_sharp, yolo_960=use_960, rot90_mode=use_rot90, shelf_ocr=use_ocr)
        if panorama:
            result['panorama'],result['panorama_status'] = panorama.update(image,result['results'],captured,force,bridge)
        return result
    pool = ThreadPoolExecutor(max_workers=1)
    future = None
    snapshot = None
    results = []
    detections = []
    last_text = 'Point camera at a barcode'
    enhanced = args.enhance
    processed = count = failures = 0
    scan_ms = 0
    window = 'test-tenor-decoder'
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
        nonlocal requested, wanted_decoder, wanted_filter, requested_boundary, force_panorama, requested_lite, force_960, enhanced, sharp_select, rot90_mode, shelf_ocr_mode, requested_test_mode, requested_test_model, requested_test_fp16
        if event == cv2.EVENT_LBUTTONUP and 978 <= x <= 1198 and 664 <= y <= 702:
            force_960 = not force_960
            return
        if event == cv2.EVENT_LBUTTONUP and 1204 <= x <= 1425 and 664 <= y <= 702:
            rot90_mode = not rot90_mode
            return
        if event == cv2.EVENT_LBUTTONUP and 978 <= x <= 1425 and 708 <= y <= 746:
            enhanced = not enhanced
            return
        if event == cv2.EVENT_LBUTTONUP and 978 <= x <= 1198 and 752 <= y <= 790:
            sharp_select = not sharp_select
            return
        if event == cv2.EVENT_LBUTTONUP and 1204 <= x <= 1425 and 752 <= y <= 790:
            shelf_ocr_mode = not shelf_ocr_mode
            return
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
    total_frames = 0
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
        recorder.seen.clear()
        scanner.reset_tracks()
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
                    finished = False
                    message = 'Seek: new route'
                else:
                    message = 'Video seek unavailable'
                pending_seek = None
            if video_path and future is not None:
                # Wait for this sample before advancing the recording.
                future.result()
            ok, incoming = cap.read() if cap.isOpened() and not finished else (False, None)
            if ok:
                frame = incoming
                if writer is not None:
                    writer.write(frame)
                if video_path:
                    shown_frame = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES))-1)
                    if sharp_select and stride > 1:
                        undecoded_boxes = [d['box'] for d in detections if not d.get('decoded')]
                        frame, pending_bridge, _ = select_sharpest_window(
                            cap, frame, stride, undecoded_boxes,
                            not lite_mode and boundary and panorama is not None,
                            cap.get(cv2.CAP_PROP_FPS),
                        )
                    else:
                        pending_bridge = bridge_frames(cap,stride,not lite_mode and boundary and panorama is not None,cap.get(cv2.CAP_PROP_FPS))
                elif sharp_select:
                    now_ts = time.monotonic()
                    undecoded_boxes = [d['box'] for d in detections if not d.get('decoded')]
                    sc = frame_sharpness(frame, undecoded_boxes)
                    if best_live is None or (now_ts - best_live[2]) > 0.35 or sc >= best_live[0]:
                        best_live = (sc, frame.copy(), now_ts)
                else:
                    best_live = None
            elif video_path:
                finished = True
            if not ok and cap.isOpened() and not video_path:
                failures += 1
                if failures >= 10:
                    raise RuntimeError('Camera stopped delivering frames. Reconnect the camera and restart.')
                continue
            failures = 0
            count += 1
            if future is not None and future.done():
                analysis = future.result()
                results, detections = analysis['results'], analysis['detections']
                scan_ms = (time.monotonic() - scan_start) * 1000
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
                if force_960 != prev_force_960:
                    scanner.reset_tracks()
                    prev_force_960 = force_960
                if sharp_select and not video_path and best_live is not None and (time.monotonic() - best_live[2]) <= 0.4:
                    scan_frame = best_live[1]
                    best_live = None
                else:
                    scan_frame = frame.copy()
                scan_start = time.monotonic()
                future = pool.submit(analyze_frame, scan_frame, enhanced, force_960, datetime.now().astimezone().isoformat(), force_panorama, reset_preview, frame_bridge, sharp_select, rot90_mode, shelf_ocr_mode)
                reset_preview = False
            if not args.headless:
                aligned, tracking = overlay.draw(frame)
                live = cv2.resize(aligned, (960, 540))
                reviewed = cv2.resize(snapshot, (480, 270)) if snapshot is not None else np.zeros((270, 480, 3), np.uint8)
                panel = np.zeros((1010, 1440, 3), np.uint8)
                panel[:540, :960] = live
                panel[:270, 960:] = reviewed
                panel[660:900,:960] = pano_preview
                labels = [(20, 570, 'LIVE | motion-aligned boxes' if tracking else 'LIVE | waiting for fresh, aligned detection'),
                          (980, 300, 'LAST ANALYZED FRAME'),
                          (980, 335, f'{len(detections)} detected / {len(results)} read'),
                          (980, 370, f'Decode: {scan_ms:.0f} ms'),
                          (980, 405, scanner.device_label),
                          (20, 655, pano_status),
                          (20, 605, 'Last: ' + last_text[:105]),
                          (20, 637, f'Q/ESC Quit | 9 960x960: {"ON" if force_960 else "OFF"} | E Enhance Perf: {"ON" if enhanced else "OFF"} | S Photo | P Map')]
                source = 'VIDEO complete' if finished else ('VIDEO' if video_path else ('Camera' if cap.isOpened() else 'Camera unavailable'))
                labels.append((980, 445, source + ' | V: play video'))
                if panorama:
                    labels.append((980, 565, 'C: check books against XLSX'))
                    labels.append((980, 525, 'F: Force panorama ' + ('ON' if force_panorama else 'OFF')))
                labels.append((980, 605, 'T: Stop recording [REC]' if writer is not None else 'T: Record camera'))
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
                cv2.rectangle(panel,(978,664),(1198,702),(35,125,135) if force_960 else (70,70,70),-1)
                cv2.putText(panel,'9 960: '+('ON' if force_960 else 'OFF'),
                            (988,690),cv2.FONT_HERSHEY_SIMPLEX,.62,(255,255,255),1,cv2.LINE_AA)
                cv2.rectangle(panel,(1204,664),(1425,702),(65,110,40) if rot90_mode else (70,70,70),-1)
                cv2.putText(panel,'O Rot90: '+('ON' if rot90_mode else 'OFF'),
                            (1214,690),cv2.FONT_HERSHEY_SIMPLEX,.62,(255,255,255),1,cv2.LINE_AA)
                cv2.rectangle(panel,(978,708),(1425,746),(65,110,40) if enhanced else (70,70,70),-1)
                cv2.putText(panel,'E  Enhance perf (skip read): '+('ON' if enhanced else 'OFF'),
                            (988,734),cv2.FONT_HERSHEY_SIMPLEX,.64,(255,255,255),1,cv2.LINE_AA)
                cv2.rectangle(panel,(978,752),(1198,790),(35,125,135) if sharp_select else (70,70,70),-1)
                cv2.putText(panel,'B BestFrm: '+('ON' if sharp_select else 'OFF'),
                            (988,778),cv2.FONT_HERSHEY_SIMPLEX,.60,(255,255,255),1,cv2.LINE_AA)
                cv2.rectangle(panel,(1204,752),(1425,790),(65,110,40) if shelf_ocr_mode else (70,70,70),-1)
                cv2.putText(panel,'H ShelfOCR: '+('ON' if shelf_ocr_mode else 'OFF'),
                            (1214,778),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1,cv2.LINE_AA)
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
                if key in (ord('h'), ord('H')):
                    shelf_ocr_mode = not shelf_ocr_mode
                if key in (ord('o'), ord('O')):
                    rot90_mode = not rot90_mode
                if key in (ord('b'), ord('B')):
                    sharp_select = not sharp_select
                    best_live = None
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
                if key in (ord('v'),ord('V')):
                    files = sorted(p for p in (ROOT/'video').glob('*') if p.is_file() and p.suffix.lower() in {'.mov','.mp4','.avi','.mkv','.m4v','.webm'})
                    if not files:
                        message = 'No files in video folder'
                        continue
                    path = files[video_index % len(files)]
                    video_index += 1
                    new_cap = cv2.VideoCapture(str(path))
                    if not new_cap.isOpened():
                        message = 'Cannot open video'
                        new_cap.release()
                        continue
                    new_route()
                    if writer is not None:
                        writer.release()
                        writer = None
                    cap.release()
                    cap = new_cap
                    video_path = path
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    stride = max(1,round(fps/5)) if np.isfinite(fps) else 1
                    finished = False
                    message = ''
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    shown_frame = 0
                    pending_seek = None
                    print(f'Video: {path}',flush=True)
                    continue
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
                if key in (ord('t'),ord('T')):
                    if writer is not None:
                        writer.release()
                        writer = None
                        message = 'Saved in video folder'
                    elif video_path or not ok:
                        message = 'T requires a live camera'
                    else:
                        folder = ROOT/'video'
                        folder.mkdir(exist_ok=True)
                        path = folder / datetime.now().strftime('camera-%Y%m%d-%H%M%S-%f.avi')
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        candidate = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'),
                                                    fps if 1 <= fps <= 120 else 30, frame.shape[1::-1])
                        if candidate.isOpened():
                            writer = candidate
                            writer.write(frame)
                            message = 'Recording camera'
                        else:
                            candidate.release()
                            message = 'Cannot create recording'
                if key == ord('9'):
                    force_960 = not force_960
                if key in (ord('e'), ord('E')):
                    enhanced = not enhanced
                    if not enhanced:
                        scanner.reset_tracks()
                if key == ord('s'):
                    target = args.output / (datetime.now().strftime('%Y%m%d-%H%M%S-%f') + '.png')
                    if not cv2.imwrite(str(target), frame):
                        raise RuntimeError(f'Cannot save {target}')
                    print(f'Saved: {target}', flush=True)
            if args.frames and count >= args.frames:
                break
        if future is not None:
            recorder.record(future.result()['results'])
            processed += 1
        print(json.dumps({'camera_frames': count, 'decoded_frames': processed,
                          'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                          'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}), flush=True)
    finally:
        if writer is not None:
            writer.release()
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
