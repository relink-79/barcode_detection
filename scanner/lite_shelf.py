"""Ultra-light (<0.5ms) 1D barcode-order + 1D column-profile shelf tracker.

Avoids 2D image stitching, canvas copying, and large JPEG writes entirely.
"""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np

from inventory import shelf_id


class LiteShelfTracker:
    def __init__(self, directory):
        self.directory = Path(directory).resolve() / ('lite-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.tracker = None  # compatible with panorama.tracker checks
        self.camera_x = 0.0
        self.prev_codes = {}  # text -> cx (normalized 0..640)
        self.prev_profile = None
        self.shelf_order = []  # ordered unique shelf labels
        self.shelf_x = {}      # label -> 1D world x
        self.shelf_source = {} # label -> 'barcode' or 'ocr'
        self.observed_books = {}  # text -> metadata dict
        self.book_votes = defaultdict(Counter)  # text -> Counter(shelf_label)
        self.current_shelf = None
        self.frames = 0
        self.last_save = 0.0
        self.last_ms = 0.0
        self.preview = np.zeros((240, 960, 3), np.uint8)
        self.status = 'Lite shelf: waiting for first shelf label'

    def _profile_dx(self, frame):
        """Estimate horizontal shift dx (in 640px scale) from a single 1D row average (~0.2ms)."""
        h, w = frame.shape[:2]
        # Subsample every 4th row and 6th col in the middle shelf band -> ~320 floats
        band = frame[h // 5:4 * h // 5:4, ::max(1, w // 320)]
        if band.ndim == 3:
            prof = band[:, :, 1].mean(axis=0).astype(np.float32)  # green channel ~ luma
        else:
            prof = band.mean(axis=0).astype(np.float32)
        prof -= prof.mean()
        # High-pass via 1D difference to emphasize vertical book spines
        diff = np.diff(prof)
        prev = self.prev_profile
        self.prev_profile = diff
        if prev is None or len(prev) != len(diff) or len(diff) < 32:
            return 0.0
        # 1D FFT phase correlation
        f1 = np.fft.rfft(diff)
        f2 = np.fft.rfft(prev)
        cross = f1 * np.conj(f2)
        mag = np.abs(cross) + 1e-6
        corr = np.fft.irfft(cross / mag, n=len(diff))
        peak = int(np.argmax(corr))
        if corr[peak] < 0.12:
            return 0.0
        shift = peak if peak <= len(diff) // 2 else peak - len(diff)
        # Convert from profile bins back to 640px scale
        dx = float(-shift) * (640.0 / max(1, len(diff)))
        return dx if abs(dx) <= 280.0 else 0.0

    def _register_shelf(self, label, wx, is_barcode):
        if label not in self.shelf_x:
            self.shelf_x[label] = wx
            self.shelf_order.append(label)
            self.shelf_source[label] = 'barcode' if is_barcode else 'ocr'
        else:
            # Smoothly update anchor; barcode readings take priority over OCR
            if is_barcode and self.shelf_source.get(label) != 'barcode':
                self.shelf_x[label] = wx
                self.shelf_source[label] = 'barcode'
            else:
                self.shelf_x[label] = 0.7 * self.shelf_x[label] + 0.3 * wx

    def _prev_shelf_before(self, label):
        if label in self.shelf_order:
            idx = self.shelf_order.index(label)
            if idx > 0:
                return self.shelf_order[idx - 1]
        return self.current_shelf if self.current_shelf != label else None

    def reset_preview(self):
        self.preview.fill(0)

    def update(self, frame, results, captured, force=False, bridge=()):
        t0 = time.monotonic()
        self.frames += 1
        sx = 640.0 / max(1, frame.shape[1])

        # Extract unique barcode centers in 640px width
        counts = Counter(item['text'] for item in results)
        curr_codes = {}
        frame_shelves = []
        frame_books = []
        for item in results:
            txt = item['text']
            cx = float(np.mean([p[0] for p in item['points']])) * sx
            if counts[txt] == 1:
                curr_codes[txt] = cx
            lbl = shelf_id(txt)
            if lbl:
                is_barcode = item.get('format') != 'Shelf OCR'
                frame_shelves.append((cx, lbl, is_barcode))
            else:
                frame_books.append((cx, item))

        # 1. Estimate 1D camera_x shift (common barcode dx first, else 1D column profile)
        common_dxs = [self.prev_codes[t] - cx for t, cx in curr_codes.items() if t in self.prev_codes]
        if common_dxs:
            dx = float(np.median(common_dxs))
            if abs(dx) > 480.0:
                dx = 0.0
            # Keep profile in sync without paying correlation cost
            self._profile_dx(frame)
        else:
            dx = self._profile_dx(frame)
        self.camera_x += dx
        self.prev_codes = curr_codes

        # 2. Register shelf labels visible in this frame (sorted left -> right)
        frame_shelves.sort(key=lambda x: x[0])
        for cx, lbl, is_barcode in frame_shelves:
            self._register_shelf(lbl, self.camera_x + cx, is_barcode)
        if frame_shelves:
            self.current_shelf = frame_shelves[-1][1]

        # 3. Assign books: same-frame co-visibility (weight 3) > 1D x-axis / active shelf (weight 1)
        ordered_anchors = sorted((wx, lbl) for lbl, wx in self.shelf_x.items())
        for cx, item in frame_books:
            txt = item['text']
            if txt not in self.observed_books:
                self.observed_books[txt] = dict(
                    text=txt,
                    format=item['format'],
                    first_seen=captured,
                    photo='',
                )
            assigned = None
            weight = 1
            if frame_shelves:
                # Same-frame shelf to the left of this book
                left_shelves = [lbl for scx, lbl, _ in frame_shelves if scx <= cx]
                if left_shelves:
                    assigned = left_shelves[-1]
                    weight = 3
                else:
                    # Book is to the left of the leftmost shelf label in this frame -> previous shelf
                    prev_lbl = self._prev_shelf_before(frame_shelves[0][1])
                    if prev_lbl:
                        assigned = prev_lbl
                        weight = 2
            if assigned is None and ordered_anchors:
                wx = self.camera_x + cx
                for anchor_x, lbl in ordered_anchors:
                    if wx >= anchor_x:
                        assigned = lbl
                    else:
                        break
                if assigned is None and self.current_shelf:
                    assigned = self.current_shelf
            if assigned is not None:
                self.book_votes[txt][assigned] += weight

        self.last_ms = (time.monotonic() - t0) * 1000.0
        self._render_preview()
        self.status = (
            f'Lite shelf: {len(self.shelf_x)} shelves | {len(self.observed_books)} books '
            f'| {self.last_ms:.1f} ms | now: {self.current_shelf or "-"}'
        )
        if time.monotonic() - self.last_save > 5.0:
            self.save()
        return self.preview.copy(), self.status

    def build_inventory(self):
        shelves = {lbl: [] for lbl in self.shelf_order}
        unassigned = []
        for txt, item in self.observed_books.items():
            votes = self.book_votes.get(txt)
            if votes:
                label = votes.most_common(1)[0][0]
                shelves.setdefault(label, []).append(
                    dict(item, shelf=label, right_marker_seen=True, assignment='lite')
                )
            else:
                unassigned.append(dict(item, shelf=None))
        return dict(shelves=shelves, unassigned=unassigned)

    def save(self):
        self.last_save = time.monotonic()
        inv = self.build_inventory()
        target = self.directory / 'shelf-inventory.json'
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps(inv, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(target)

    def _render_preview(self):
        canvas = np.full((240, 960, 3), (22, 26, 34), np.uint8)
        cv2.putText(
            canvas,
            f'LITE SHELF TRACKER (no panorama lag) | x={self.camera_x:.0f} | {self.last_ms:.1f} ms',
            (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (140, 220, 255), 1, cv2.LINE_AA,
        )
        inv = self.build_inventory()
        items = list(inv['shelves'].items())
        if not items:
            cv2.putText(
                canvas, 'Waiting for shelf label barcode...',
                (16, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1, cv2.LINE_AA,
            )
            self.preview = canvas
            return
        # Show up to 8 most recent shelves as crisp blocks
        shown = items[-8:]
        n = len(shown)
        pad = 12
        box_w = max(80, (960 - pad * (n + 1)) // n)
        for i, (lbl, books) in enumerate(shown):
            x0 = pad + i * (box_w + pad)
            is_curr = (lbl == self.current_shelf)
            bg = (45, 110, 60) if is_curr else (45, 58, 76)
            cv2.rectangle(canvas, (x0, 56), (x0 + box_w, 196), bg, -1)
            cv2.rectangle(canvas, (x0, 56), (x0 + box_w, 196), (110, 200, 130) if is_curr else (90, 110, 135), 2)
            cv2.putText(canvas, lbl[:12], (x0 + 8, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, f'{len(books)} books', (x0 + 8, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (220, 255, 220), 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f'Total: {len(self.observed_books)} books | Unassigned: {len(inv["unassigned"])} | C: check XLSX',
            (16, 226), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 220), 1, cv2.LINE_AA,
        )
        self.preview = canvas
