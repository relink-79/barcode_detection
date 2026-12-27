"""Realistic library shelf camera degradation & augmentation pipeline for 1D barcodes.

Simulates real-world failure modes of ZXing/ZBar on library shelves:
- Defocus blur (Gaussian & disk/bokeh PSF)
- Motion blur (robot/handheld camera movement)
- Low-resolution downsampling + upsampling
- Perspective warp & slight tilt/rotation (plus optional 180-deg flip)
- Imperfect YOLO bounding-box crops (padding / tight crop jitter)
- Uneven lighting, shadows, and glossy book-spine glare
- Contrast/brightness/gamma shifts, sensor noise, and JPEG compression artifacts
"""

from __future__ import annotations

import cv2
import numpy as np


def _disk_kernel(radius: int) -> np.ndarray:
    size = 2 * radius + 1
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    mask = (x * x + y * y) <= radius * radius
    kernel = mask.astype(np.float32)
    kernel /= kernel.sum()
    return kernel


def _motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0
    center = (length / 2.0 - 0.5, length / 2.0 - 0.5)
    rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (length, length))
    s = kernel.sum()
    if s > 0:
        kernel /= s
    return kernel


def apply_barcode_augmentations(
    gray_barcode: np.ndarray,
    rng: np.random.Generator,
    out_height: int,
    out_width: int,
    allow_180_flip: bool = False,
    severity: float = 1.0,
) -> np.ndarray:
    """Apply realistic camera degradations and resize to (out_height, out_width, 3) uint8 RGB."""
    # 1. Convert clean grayscale barcode to slightly tinted paper/label RGB
    bg_tint = rng.integers(210, 256, size=3, dtype=np.int32)
    ink_tint = rng.integers(0, 55, size=3, dtype=np.int32)
    alpha = gray_barcode.astype(np.float32) / 255.0
    img = (alpha[..., None] * bg_tint + (1.0 - alpha[..., None]) * ink_tint).astype(np.uint8)

    h, w = img.shape[:2]

    # 2. Simulate imperfect YOLO crop (random margin padding or slight edge trim)
    if rng.random() < 0.7:
        pad_l = int(rng.integers(0, max(2, int(w * 0.08))))
        pad_r = int(rng.integers(0, max(2, int(w * 0.08))))
        pad_t = int(rng.integers(0, max(2, int(h * 0.25))))
        pad_b = int(rng.integers(0, max(2, int(h * 0.25))))
        border_color = [int(x) for x in rng.integers(30, 230, size=3)]
        img = cv2.copyMakeBorder(
            img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=border_color
        )
        h, w = img.shape[:2]

    # 3. Slight rotation + perspective distortion (camera viewing angle on book spine)
    if rng.random() < 0.85:
        angle = float(rng.uniform(-10.0, 10.0) * severity)
        if allow_180_flip and rng.random() < 0.5:
            angle += 180.0
        center = (w / 2.0, h / 2.0)
        rot_m = cv2.getRotationMatrix2D(center, angle, float(rng.uniform(0.92, 1.06)))
        border_val = [int(x) for x in bg_tint]
        img = cv2.warpAffine(
            img, rot_m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    if rng.random() < 0.65:
        dx = w * 0.04 * severity
        dy = h * 0.10 * severity
        src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        dst = src + rng.uniform(-1.0, 1.0, size=(4, 2)).astype(np.float32) * np.array([dx, dy], dtype=np.float32)
        persp_m = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(
            img, persp_m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    # 4. Resize to target network input size BEFORE optical/sensor blur so blur kernels match inference scale
    interp = int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_CUBIC]))
    img = cv2.resize(img, (out_width, out_height), interpolation=interp)

    # 5. Low-resolution / distance downsampling simulation
    if rng.random() < 0.55:
        scale = float(rng.uniform(0.32, 0.85))
        small_w = max(48, int(out_width * scale))
        small_h = max(16, int(out_height * scale))
        img = cv2.resize(img, (small_w, small_h), interpolation=cv2.INTER_AREA)
        img = cv2.resize(img, (out_width, out_height), interpolation=cv2.INTER_LINEAR)

    # 6. Defocus blur (Gaussian or Disk PSF) — primary cause of ZXing/ZBar failure
    blur_roll = rng.random()
    if blur_roll < 0.45:
        ksize = int(rng.choice([3, 5, 7, 9]))
        sigma = float(rng.uniform(0.6, 2.8) * severity)
        img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma * float(rng.uniform(0.7, 1.3)))
    elif blur_roll < 0.72:
        radius = int(rng.integers(1, max(2, int(4 * severity) + 1)))
        img = cv2.filter2D(img, -1, _disk_kernel(radius))

    # 7. Motion blur (horizontal/diagonal camera movement along bookshelf)
    if rng.random() < 0.40:
        length = int(rng.choice([3, 5, 7, 9]))
        angle_deg = float(rng.uniform(-25.0, 25.0))
        img = cv2.filter2D(img, -1, _motion_kernel(length, angle_deg))

    # 8. Uneven illumination gradient & specular glare (fluorescent library lights on glossy book spine)
    img_f = img.astype(np.float32)
    if rng.random() < 0.65:
        gx = np.linspace(float(rng.uniform(0.65, 1.15)), float(rng.uniform(0.65, 1.15)), out_width, dtype=np.float32)
        gy = np.linspace(float(rng.uniform(0.80, 1.10)), float(rng.uniform(0.80, 1.10)), out_height, dtype=np.float32)
        grad = np.outer(gy, gx)[..., None]
        img_f *= grad

    if rng.random() < 0.30:
        cx = float(rng.uniform(0.1, 0.9) * out_width)
        cy = float(rng.uniform(0.1, 0.9) * out_height)
        rx = float(rng.uniform(0.10, 0.35) * out_width)
        ry = float(rng.uniform(0.25, 0.70) * out_height)
        yy, xx = np.mgrid[0:out_height, 0:out_width].astype(np.float32)
        glare = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
        strength = float(rng.uniform(25.0, 95.0))
        img_f += glare[..., None] * strength

    # 9. Contrast / brightness / gamma jitter
    contrast = float(rng.uniform(0.55, 1.35))
    brightness = float(rng.uniform(-35.0, 35.0))
    img_f = (img_f - 127.5) * contrast + 127.5 + brightness
    img_f = np.clip(img_f, 0.0, 255.0)

    if rng.random() < 0.40:
        gamma = float(rng.uniform(0.7, 1.5))
        img_f = 255.0 * ((img_f / 255.0) ** gamma)

    # 10. Sensor noise
    if rng.random() < 0.65:
        noise_std = float(rng.uniform(2.0, 14.0) * severity)
        img_f += rng.normal(0.0, noise_std, size=img_f.shape).astype(np.float32)

    img = np.clip(img_f, 0.0, 255.0).astype(np.uint8)

    # 11. JPEG compression artifacts
    if rng.random() < 0.45:
        quality = int(rng.integers(25, 85))
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                img = dec

    return img
