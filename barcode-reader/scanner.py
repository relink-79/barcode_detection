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
import zxingcpp
from catalog_check import check_catalog, merge_inventories
from mapping import LiveOverlay, Panorama, annotate

ROOT = Path(__file__).resolve().parent


class BarcodeScanner:
    def __init__(self, model, device='0', confidence=0.20, imgsz=960):
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(4)
        if not Path(model).is_file():
            raise RuntimeError(f'Barcode detection model missing: {model}')
        if device != 'cpu' and not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU is unavailable. Check the GPU installation or explicitly use --device cpu.')
        self.model = YOLO(str(model))
        self.device, self.confidence, self.imgsz = device, confidence, imgsz
        self.half = device != 'cpu'
        self.device_label = 'CPU' if device == 'cpu' else 'CUDA GPU: ' + torch.cuda.get_device_name(int(device))
        print(f'YOLO ready: {self.model.names}; device={device}; imgsz={imgsz}', flush=True)

    def decode(self, frame, enhance=True):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame
        h, w = gray.shape
        found = []

        def scan(img, label, ox=0, oy=0, scale=1):
            decoded = []
            for item in zxingcpp.read_barcodes(img):
                if not item.valid:
                    continue
                p = item.position
                pts = [[round(v.x / scale + ox), round(v.y / scale + oy)]
                       for v in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)]
                result = dict(text=item.text, format=str(item.format), points=pts, method=label)
                decoded.append(result)
                center = np.mean(pts, axis=0)
                # Preserve multiple physical copies of the same code in different places.
                if not any(r['text'] == item.text and r['format'] == str(item.format)
                           and np.linalg.norm(np.mean(r['points'], axis=0) - center) < 30 for r in found):
                    found.append(result)
            return decoded

        prediction = self.model.predict(color, imgsz=self.imgsz, conf=self.confidence,
                                        device=self.device, quantize=16 if self.half else 32, verbose=False)[0]
        regions = []
        for box in prediction.boxes.cpu():
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            # Include quiet zones around all edges, including vertically oriented codes.
            pad = max(12, int(max(x2-x1, y2-y1) * 0.15))
            left, top = max(0, int(x1)-pad), max(0, int(y1)-pad)
            right, bottom = min(w, int(x2)+pad), min(h, int(y2)+pad)
            if right <= left or bottom <= top:
                continue
            roi = gray[top:bottom, left:right]
            matches = scan(roi, 'YOLO ROI', left, top)
            if enhance and not matches:
                scale = min(3.0, max(1.0, 1000 / max(roi.shape)))
                enlarged = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                matches = scan(enlarged, 'YOLO ROI enlarged', left, top, scale)
                if not matches:
                    contrast = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(enlarged)
                    matches = scan(contrast, 'YOLO ROI CLAHE', left, top, scale)
                    if not matches:
                        sharp = cv2.addWeighted(contrast, 1.7, cv2.GaussianBlur(contrast, (0, 0), 1.2), -0.7, 0)
                        matches = scan(sharp, 'YOLO ROI unsharp', left, top, scale)
                    if not matches:
                        _, binary = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                        matches = scan(binary, 'YOLO ROI Otsu', left, top, scale)
            regions.append(dict(box=[int(x1), int(y1), int(x2), int(y2)],
                                confidence=round(float(box.conf[0]), 3),
                                label=self.model.names[int(box.cls[0])], decoded=bool(matches)))
        # Whole-image fallback covers codes missed by the detector. No center restriction.
        scan(gray, 'full frame')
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
    parser.set_defaults(enhance=False)
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--model', type=Path, default=ROOT / 'models/barcode-yolov8s.pt')
    parser.add_argument('--device', default='0', help='CUDA device index (default 0); cpu for explicit CPU mode')
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--confidence', type=float, default=0.20)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    recorder = Recorder(args.output)
    scanner = BarcodeScanner(args.model, args.device, args.confidence, args.imgsz)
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
    panorama = None if args.no_panorama else Panorama(args.output)
    if panorama:
        print(f'Panorama viewer: {panorama.directory / "index.html"}', flush=True)
    overlay = LiveOverlay()
    pano_preview = np.zeros((240,960,3),np.uint8)
    pano_status = 'Panorama disabled' if panorama is None else 'Starting panorama'
    force_panorama = False
    def analyze_frame(image, enhance, captured, force, reset):
        if reset and panorama:
            panorama.reset_preview()
        result = scanner.decode(image, enhance)
        if panorama:
            result['panorama'],result['panorama_status'] = panorama.update(image,result['results'],captured,force)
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
    window = 'Barcode Reader - AR0234'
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

    completed_inventories = []
    latest_report = panorama.directory / "catalog-latest.html" if panorama else None
    check_number = 0

    def new_route():
        nonlocal future, panorama, overlay, snapshot, results, detections, last_text, reset_preview, pano_status
        if future is not None:
            recorder.record(future.result()['results'])
            future = None
        if panorama:
            panorama.save()
            completed_inventories.append(json.loads((panorama.directory/'shelf-inventory.json').read_text()))
            panorama = Panorama(args.output)
            panorama.save()
        overlay = LiveOverlay()
        snapshot = None
        results, detections = [], []
        last_text = ''
        recorder.seen.clear()
        reset_preview = False
        pano_preview.fill(0)
        pano_status = 'Starting new panorama' if panorama else 'Panorama disabled'

    try:
        if not args.headless:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 1200, 760)
        while True:
            if pending_seek is not None:
                if cap.set(cv2.CAP_PROP_POS_FRAMES, pending_seek):
                    new_route()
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
                    for _ in range(stride-1):
                        if not cap.grab():
                            break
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
            if future is None and ok:
                scan_frame = frame.copy()
                scan_start = time.monotonic()
                future = pool.submit(analyze_frame, scan_frame, enhanced, datetime.now().astimezone().isoformat(), force_panorama, reset_preview)
                reset_preview = False
            if not args.headless:
                aligned, tracking = overlay.draw(frame)
                live = cv2.resize(aligned, (960, 540))
                reviewed = cv2.resize(snapshot, (480, 270)) if snapshot is not None else np.zeros((270, 480, 3), np.uint8)
                panel = np.zeros((910, 1440, 3), np.uint8)
                panel[:540, :960] = live
                panel[:270, 960:] = reviewed
                panel[660:900,:960] = pano_preview
                labels = [(20, 570, 'LIVE | motion-aligned boxes' if tracking else 'LIVE | waiting for fresh, aligned detection'),
                          (980, 300, 'LAST ANALYZED FRAME'),
                          (980, 335, f'{len(detections)} detected / {len(results)} read'),
                          (980, 370, f'Decode: {scan_ms:.0f} ms'),
                          (980, 405, scanner.device_label),
                          (980, 710, 'PANORAMA: image coordinates'),
                          (980, 745, 'P: open saved barcode map'),
                          (20, 655, pano_status),
                          (20, 605, 'Last: ' + last_text[:105]),
                          (20, 637, f'Q/ESC Quit | E Enhance: {"ON" if enhanced else "OFF"} | S Photo | P Panorama map | Auto-save')]
                source = 'VIDEO complete' if finished else ('VIDEO' if video_path else ('Camera' if cap.isOpened() else 'Camera unavailable'))
                labels.append((980, 445, source + ' | V: play video'))
                if panorama:
                    labels.append((980, 565, 'C: check books against XLSX'))
                    labels.append((980, 525, 'F: Force panorama ' + ('ON' if force_panorama else 'OFF')))
                labels.append((980, 605, 'T: Stop recording [REC]' if writer is not None else 'T: Record camera'))
                if panorama:
                    labels.append((980, 645, 'R: Reset preview | N: New map'))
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
                cv2.imshow(window, panel)
                key = cv2.waitKey(30 if not ok else 1) & 0xff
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
                        combined = merge_inventories([*completed_inventories, recorded])
                        check_catalog(ROOT/'csv', combined, report)
                        check_number += 1
                        updated = datetime.now().strftime('%H:%M:%S')
                        page = report.read_text(encoding='utf-8')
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
                if key == ord('e'):
                    enhanced = not enhanced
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
