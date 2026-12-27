"""Estimate camera motion via 1D/2D phase correlation + translation-only SIFT fallback."""
import cv2
import numpy as np


def _translation_matrix(dx, dy):
    return np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float64)


def _ncc_verify(prev_band, curr_band, dx, dy):
    h, w = prev_band.shape
    ix, iy = int(round(dx)), int(round(dy))
    if abs(ix) > int(w * 0.65) or abs(iy) > int(h * 0.35):
        return -1.0
    x0_c, x1_c = max(0, -ix), min(w, w - ix)
    y0_c, y1_c = max(0, -iy), min(h, h - iy)
    if (x1_c - x0_c) < w * 0.25 or (y1_c - y0_c) < h * 0.5:
        return -1.0
    c_patch = curr_band[y0_c:y1_c, x0_c:x1_c].astype(np.float32)
    p_patch = prev_band[y0_c + iy:y1_c + iy, x0_c + ix:x1_c + ix].astype(np.float32)
    c_patch -= c_patch.mean()
    p_patch -= p_patch.mean()
    denom = float(np.linalg.norm(c_patch) * np.linalg.norm(p_patch))
    return float(np.sum(c_patch * p_patch) / denom) if denom > 1e-6 else -1.0


def _fit_translation(src, dst, minimum, fraction, tol=4.0):
    if len(src) < minimum:
        return None
    diffs = np.asarray(dst, dtype=np.float64) - np.asarray(src, dtype=np.float64)
    # 1D/2D RANSAC-like consensus around median / best candidate translation
    best_mask = None
    best_count = 0
    step = max(1, len(diffs) // 32)
    for cand in diffs[::step]:
        dist = np.hypot(diffs[:, 0] - cand[0], diffs[:, 1] - cand[1])
        mask = dist <= tol
        cnt = int(mask.sum())
        if cnt > best_count:
            best_count = cnt
            best_mask = mask
    if best_mask is None or best_count < minimum or (best_count / len(diffs)) < fraction:
        return None
    dx, dy = np.median(diffs[best_mask], axis=0)
    return _translation_matrix(dx, dy)


class ShelfTracker:
    """Fast drift-free translation tracker: Sobel-X phase correlation + SIFT fallback."""

    def __init__(self):
        self._sift = None
        self.previous = None
        self._win = None
        self._win_shape = None

    def _get_sift(self):
        if self._sift is None:
            self._sift = cv2.SIFT_create(nfeatures=480)
        return self._sift

    def _sift_fallback(self, old_gray, curr_gray):
        h, w = curr_gray.shape
        mask = np.zeros_like(curr_gray)
        mask[h // 6:7 * h // 8] = 255
        sift = self._get_sift()
        pts_c, desc_c = sift.detectAndCompute(curr_gray, mask)
        pts_p, desc_p = sift.detectAndCompute(old_gray, mask)
        if desc_c is None or desc_p is None or len(desc_p) < 2:
            return None
        pairs = cv2.BFMatcher().knnMatch(desc_c, desc_p, k=2)
        good = [a for pair in pairs if len(pair) == 2 for a, b in [pair] if a.distance < 0.72 * b.distance]
        mat = _fit_translation(
            [pts_c[m.queryIdx].pt for m in good],
            [pts_p[m.trainIdx].pt for m in good],
            10, 0.40,
        )
        if mat is not None:
            dx, dy = mat[0, 2], mat[1, 2]
            if abs(dx) <= w * 0.75 and abs(dy) <= h * 0.35:
                return mat
        return None

    def advance(self, gray):
        h, w = gray.shape
        band = gray[h // 6:7 * h // 8, :]
        # Horizontal gradient highlights vertical book spines & barcode bars.
        gx = cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)
        bh, bw = gx.shape
        if self._win is None or self._win_shape != (bw, bh):
            self._win = cv2.createHanningWindow((bw, bh), cv2.CV_32F)
            self._win_shape = (bw, bh)

        previous = self.previous
        self.previous = (gray, band, gx)
        if previous is None:
            return None
        old_gray, old_band, old_gx = previous
        if old_gray.shape != gray.shape:
            return None

        # 1. Fast FFT phase correlation (~5-7ms, pure translation, zero rotation drift)
        (dx, dy), resp = cv2.phaseCorrelate(gx, old_gx, self._win)
        if resp >= 0.08:
            ncc = _ncc_verify(old_band, band, dx, dy)
            if ncc >= 0.45:
                return _translation_matrix(dx, dy)

        # 2. Fallback to translation-only SIFT only on the rare frames where phase corr fails
        return self._sift_fallback(old_gray, gray)


def bridge_frames(cap, stride, track, fps):
    frames = []
    every = max(1, round(fps / 10)) if np.isfinite(fps) else 1
    for step in range(1, stride):
        if not cap.grab():
            break
        if track and step % every == 0:
            ok, frame = cap.retrieve()
            if ok:
                h, w = frame.shape[:2]
                frames.append(cv2.resize(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                    (640, max(1, round(h * 640 / w))),
                    interpolation=cv2.INTER_AREA,
                ))
    return frames
