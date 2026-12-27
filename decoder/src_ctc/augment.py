"""Realistic library-shelf augmentation pipeline for variable-width 1D Code128 barcodes.

Directly incorporates the 6 failure patterns observed in verified_dataset:
1. Asymmetric margins & off-center placement (barcode occupies 25~85% height, often top/bottom biased)
2. Call-number text, colored book-spine bands (yellow/blue/pink/orange), dark shelf gaps, sticker borders
3. Partial distractor barcodes peeking at top/bottom crop edges (15~25% prob)
4. Directional motion blur (3~9px main, 11~15px low prob) + defocus blur + downscale/upscale
5. Geometric tilt (±10°), subtle perspective (3~8%), horizontal scale jitter (0.7~1.3x), 180° flip
6. Tape glare bands, vertical bar clipping/occlusion (10~22%), shadows, contrast/brightness, noise, JPEG
"""

from __future__ import annotations

from typing import Optional
import cv2
import numpy as np

from .code128_codec import render_code128_image
from .config import INPUT_HEIGHT, MAX_WIDTH, MIN_WIDTH, WIDTH_DIVISOR


def _disk_kernel(radius: int) -> np.ndarray:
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


def _random_call_number(rng: np.random.Generator) -> str:
    cls_num = int(rng.integers(100, 999))
    letter = chr(int(rng.integers(65, 91)))
    num2 = int(rng.integers(10, 999))
    suffix = rng.choice(["", f" v.{int(rng.integers(1, 9))}", f" c.{int(rng.integers(1, 5))}"])
    return f"{cls_num} {letter}{num2}{suffix}"


def _draw_library_clutter(
    canvas: np.ndarray,
    bx0: int,
    by0: int,
    bx1: int,
    by1: int,
    rng: np.random.Generator,
    style: str,
) -> None:
    """Draw realistic library spine/shelf clutter in the margin regions outside (bx0, by0, bx1, by1)."""
    ch, cw = canvas.shape[:2]

    if style == "book_spine":
        # Colored book-spine tape band (yellow/blue/pink/orange) near left/right or top/bottom
        palette = [
            (40, 210, 235),   # yellow (BGR)
            (215, 140, 45),   # blue
            (160, 110, 230),  # pink
            (45, 145, 235),   # orange
            (70, 175, 95),    # green
        ]
        if rng.random() < 0.70:
            color = palette[int(rng.integers(0, len(palette)))]
            if rng.random() < 0.55 and bx0 > 8:
                cv2.rectangle(canvas, (0, 0), (max(4, bx0 - 2), ch), color, -1)
            elif cw - bx1 > 8:
                cv2.rectangle(canvas, (min(cw - 4, bx1 + 2), 0), (cw, ch), color, -1)

        # Call-number text in the larger vertical margin (above or below barcode)
        top_space = by0
        bot_space = ch - by1
        for region_y0, region_y1 in [(0, top_space), (by1, ch)]:
            avail = region_y1 - region_y0
            if avail >= 18 and rng.random() < 0.75:
                txt = _random_call_number(rng)
                font_scale = float(rng.uniform(0.38, 0.72))
                thick = int(rng.choice([1, 2]))
                tx = int(rng.integers(max(1, bx0 - 10), max(2, bx0 + 35)))
                ty = int(region_y0 + avail * rng.uniform(0.55, 0.85))
                ink = int(rng.integers(25, 110))
                cv2.putText(
                    canvas, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (ink, ink, ink), thick, cv2.LINE_AA,
                )

        # Dark vertical/horizontal book-spine seam
        if rng.random() < 0.50:
            seam_dark = int(rng.integers(20, 75))
            if top_space > 10 and rng.random() < 0.5:
                sy = int(rng.integers(2, max(3, top_space - 3)))
                cv2.line(canvas, (0, sy), (cw, sy), (seam_dark, seam_dark, seam_dark), int(rng.integers(2, 6)))
            elif bot_space > 10:
                sy = int(rng.integers(by1 + 3, max(by1 + 4, ch - 2)))
                cv2.line(canvas, (0, sy), (cw, sy), (seam_dark, seam_dark, seam_dark), int(rng.integers(2, 6)))

    elif style == "shelf_sticker":
        # Light blue rectangular sticker border + shelf text + dark shelf gap
        if rng.random() < 0.65:
            pad = int(rng.integers(2, 8))
            cv2.rectangle(canvas, (pad, pad), (cw - pad, ch - pad), (210, 175, 100), int(rng.choice([1, 2])))
        top_space = by0
        bot_space = ch - by1
        if bot_space >= 16 and rng.random() < 0.75:
            shelf_txt = f"{int(rng.integers(1,6))}F-{int(rng.integers(1,4))}-{chr(int(rng.integers(65,70)))}-{int(rng.integers(1,7))}-f"
            cv2.putText(
                canvas, shelf_txt, (max(4, bx0), min(ch - 3, by1 + int(bot_space * 0.75))),
                cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.38, 0.62)), (40, 40, 40), 1, cv2.LINE_AA,
            )
        if top_space >= 16 and rng.random() < 0.65:
            # Blue university-style header text
            cv2.putText(
                canvas, "LIBRARY SHELF", (max(4, bx0 + 8), max(12, int(top_space * 0.72))),
                cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.35, 0.55)), (195, 145, 55), 1, cv2.LINE_AA,
            )
        # Dark metal shelf gap along top or bottom
        if rng.random() < 0.55:
            gap_h = int(rng.integers(4, max(5, ch // 6)))
            dark = [int(x) for x in rng.integers(15, 65, size=3)]
            if rng.random() < 0.5 and by0 > gap_h + 2:
                canvas[0:gap_h, :] = dark
            elif ch - by1 > gap_h + 2:
                canvas[ch - gap_h : ch, :] = dark


def _paste_distractor_barcode(
    canvas: np.ndarray,
    by0: int,
    by1: int,
    rng: np.random.Generator,
) -> None:
    """Paste a partial distractor barcode along top or bottom margin (never overlapping main barcode)."""
    ch, cw = canvas.shape[:2]
    top_space = by0
    bot_space = ch - by1
    if max(top_space, bot_space) < 12:
        return

    place_top = (top_space >= bot_space) if min(top_space, bot_space) < 12 else (rng.random() < 0.5)
    avail = top_space if place_top else bot_space
    strip_h = int(rng.integers(max(8, avail // 2), max(9, avail - 2)))

    rand_digits = "".join(str(int(d)) for d in rng.integers(0, 10, size=7))
    dist_gray, _, _ = render_code128_image(
        rand_digits, mode="C_B", module_width=2, bar_height=max(20, strip_h),
        quiet_zone_modules=4, top_pad=0, bottom_pad=0,
    )
    dist_w = int(cw * rng.uniform(0.55, 1.0))
    dist_resized = cv2.resize(dist_gray, (max(32, dist_w), strip_h), interpolation=cv2.INTER_AREA)
    dist_bgr = cv2.cvtColor(dist_resized, cv2.COLOR_GRAY2BGR)

    x_off = int(rng.integers(0, max(1, cw - dist_bgr.shape[1] + 1)))
    if place_top:
        canvas[0:strip_h, x_off : x_off + dist_bgr.shape[1]] = dist_bgr
    else:
        canvas[ch - strip_h : ch, x_off : x_off + dist_bgr.shape[1]] = dist_bgr


def apply_realistic_library_augmentations(
    gray_barcode: np.ndarray,
    rng: np.random.Generator,
    target_height: int = INPUT_HEIGHT,
    min_width: int = MIN_WIDTH,
    max_width: int = MAX_WIDTH,
    width_divisor: int = WIDTH_DIVISOR,
    allow_180_flip: bool = True,
    severity: float = 1.0,
    is_shelf: bool = False,
    heavy_blur: bool = False,
) -> np.ndarray:
    """Apply realistic library shelf degradations and return variable-width (target_height, W, 3) BGR uint8."""
    # 1. Paper/label tinting (clean grayscale -> BGR), including overexposure/washout mode
    is_washed_out = rng.random() < 0.30 * severity
    if is_washed_out:
        # Blown-out bright white paper + faded gray/brownish bars (like errorcase/192055, 192010)
        bg_tint = rng.integers(228, 256, size=3, dtype=np.int32)
        base_ink = int(rng.integers(65, 155))
        ink_tint = np.clip(base_ink + rng.integers(-15, 16, size=3), 45, 175).astype(np.int32)
    else:
        bg_tint = rng.integers(205, 255, size=3, dtype=np.int32)
        ink_tint = rng.integers(0, 55, size=3, dtype=np.int32)
    alpha = gray_barcode.astype(np.float32) / 255.0
    img = (alpha[..., None] * bg_tint + (1.0 - alpha[..., None]) * ink_tint).astype(np.uint8)
    bc_img = img

    # Optional vertical clipping/occlusion of top/bottom 10~22% of the barcode itself (Priority 6)
    bh, bw = bc_img.shape[:2]
    if rng.random() < 0.25 * severity:
        clip_frac = float(rng.uniform(0.08, 0.22))
        clip_px = int(bh * clip_frac)
        if rng.random() < 0.5:
            bc_img = bc_img[clip_px:, :]
        else:
            bc_img = bc_img[: bh - clip_px, :]
        bh, bw = bc_img.shape[:2]

    # 2. Asymmetric margins & off-center placement (75%) OR ultra-tight crop (25%, like errorcase)
    if rng.random() < 0.75:
        h_fill = float(rng.uniform(0.28, 0.85))  # Barcode occupies 28~85% of crop height
        w_fill = float(rng.uniform(0.62, 0.96))  # Barcode occupies 62~96% of crop width
        ch = max(bh + 4, int(round(bh / h_fill)))
        cw = max(bw + 4, int(round(bw / w_fill)))

        # Canvas background color (off-white label, wood, or dark shelf)
        bg_roll = rng.random()
        if bg_roll < 0.65:
            canvas_bg = rng.integers(195, 248, size=3, dtype=np.uint8)
        elif bg_roll < 0.85:
            canvas_bg = np.array([rng.integers(95, 145), rng.integers(135, 185), rng.integers(165, 215)], dtype=np.uint8)  # wood
        else:
            canvas_bg = rng.integers(45, 120, size=3, dtype=np.uint8)  # dark shelf/spine

        canvas = np.full((ch, cw, 3), canvas_bg, dtype=np.uint8)

        # Strongly bias off-center vertical placement (top/bottom) 60% of the time
        max_y = max(0, ch - bh)
        max_x = max(0, cw - bw)
        if max_y > 0 and rng.random() < 0.60:
            if rng.random() < 0.55:
                by0 = int(rng.uniform(0.65, 0.96) * max_y)  # bottom-biased (book spines)
            else:
                by0 = int(rng.uniform(0.04, 0.35) * max_y)  # top-biased
        else:
            by0 = int(rng.integers(0, max_y + 1))
        bx0 = int(rng.integers(0, max_x + 1))
        by1 = by0 + bh
        bx1 = bx0 + bw

        canvas[by0:by1, bx0:bx1] = bc_img

        # 3. Realistic library background clutter (Priority 2)
        if rng.random() < 0.75:
            style = "shelf_sticker" if (is_shelf and rng.random() < 0.75) else "book_spine"
            _draw_library_clutter(canvas, bx0, by0, bx1, by1, rng, style=style)

        # 4. Partial distractor barcode along edge (Priority 3)
        if rng.random() < 0.20 * severity:
            _paste_distractor_barcode(canvas, by0, by1, rng)

        img = canvas
    else:
        img = bc_img

    h, w = img.shape[:2]

    # 5. Geometric distortion: tilt (±10°, or ±18° in heavy_blur mode), subtle perspective, scale jitter
    max_angle = 18.0 if heavy_blur else 10.0
    if rng.random() < 0.85:
        angle = float(rng.uniform(-max_angle, max_angle) * severity)
        if allow_180_flip and rng.random() < 0.5:
            angle += 180.0
        center = (w / 2.0, h / 2.0)
        rot_m = cv2.getRotationMatrix2D(center, angle, float(rng.uniform(0.94, 1.05)))
        img = cv2.warpAffine(img, rot_m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    elif allow_180_flip and rng.random() < 0.5:
        img = cv2.rotate(img, cv2.ROTATE_180)

    if rng.random() < 0.60:
        dx = w * float(rng.uniform(0.02, 0.06)) * severity
        dy = h * float(rng.uniform(0.03, 0.08)) * severity
        src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        dst = src + rng.uniform(-1.0, 1.0, size=(4, 2)).astype(np.float32) * np.array([dx, dy], dtype=np.float32)
        persp_m = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, persp_m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Aspect-ratio preserving resize to fixed target_height, variable width (with horizontal scale jitter)
    h, w = img.shape[:2]
    horiz_jitter = float(rng.uniform(0.75, 1.28))
    est_w = int(round((w / max(1, h)) * target_height * horiz_jitter))
    out_w = max(min_width, min(max_width, est_w))
    out_w = max(min_width, ((out_w + width_divisor - 1) // width_divisor) * width_divisor)
    if out_w > max_width:
        out_w = (max_width // width_divisor) * width_divisor

    interp = int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_CUBIC]))
    img = cv2.resize(img, (out_w, target_height), interpolation=interp)

    # 6. Low-resolution & ultra-low-res simulation (matching 147~165px errorcase crops)
    lr_roll = rng.random()
    if lr_roll < 0.28 * severity:
        # Ultra-low-res: 115~175px width x 16~36px height (~1.3~1.8px per module)
        sw = int(rng.integers(115, min(180, max(120, out_w))))
        sh = int(rng.integers(16, 36))
        img = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        img = cv2.resize(img, (out_w, target_height), interpolation=cv2.INTER_LINEAR)
    elif lr_roll < 0.65:
        scale = float(rng.uniform(0.38, 0.78))
        sw = max(48, int(out_w * scale))
        sh = max(16, int(target_height * scale))
        img = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        img = cv2.resize(img, (out_w, target_height), interpolation=cv2.INTER_LINEAR)

    # 7. Defocus blur & directional motion blur
    if heavy_blur:
        blur_roll = rng.random()
        if blur_roll < 0.35:
            ksize = int(rng.choice([3, 5, 7, 9]))
            sigma = float(rng.uniform(0.7, 3.0) * severity)
            img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma * float(rng.uniform(0.7, 1.3)))
        elif blur_roll < 0.55:
            radius = int(rng.integers(1, max(2, int(4 * severity) + 1)))
            img = cv2.filter2D(img, -1, _disk_kernel(radius))

        if rng.random() < 0.78:
            # Strong motion blur specialist: 55% heavy (9..21px), 45% mild/med (3..7px)
            if rng.random() < 0.55:
                length = int(rng.choice([9, 11, 13, 15, 17, 19, 21]))
            else:
                length = int(rng.choice([3, 5, 7]))
            angle_deg = float(rng.uniform(-35.0, 35.0))
            img = cv2.filter2D(img, -1, _motion_kernel(length, angle_deg))
    else:
        blur_roll = rng.random()
        if blur_roll < 0.42:
            ksize = int(rng.choice([3, 5, 7]))
            sigma = float(rng.uniform(0.5, 2.2) * severity)
            img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma * float(rng.uniform(0.7, 1.3)))
        elif blur_roll < 0.62:
            radius = int(rng.integers(1, max(2, int(3 * severity) + 1)))
            img = cv2.filter2D(img, -1, _disk_kernel(radius))

        if rng.random() < 0.50:
            # 3~9px mainly, 11~13px at ~15% probability
            if rng.random() < 0.15 * severity:
                length = int(rng.choice([11, 13]))
            else:
                length = int(rng.choice([3, 5, 7, 9]))
            angle_deg = float(rng.uniform(-30.0, 30.0))
            img = cv2.filter2D(img, -1, _motion_kernel(length, angle_deg))

    # 8. Tape glare band, overexposure washout, shadow gradient, contrast/brightness, sensor noise
    img_f = img.astype(np.float32)

    if rng.random() < 0.65:
        gx = np.linspace(float(rng.uniform(0.60, 1.18)), float(rng.uniform(0.60, 1.18)), out_w, dtype=np.float32)
        gy = np.linspace(float(rng.uniform(0.75, 1.15)), float(rng.uniform(0.75, 1.15)), target_height, dtype=np.float32)
        img_f *= np.outer(gy, gx)[..., None]

    # Specular tape glare highlight strip (stronger when washed out)
    if rng.random() < 0.40:
        cx = float(rng.uniform(0.10, 0.90) * out_w)
        cy = float(rng.uniform(0.10, 0.90) * target_height)
        rx = float(rng.uniform(0.08, 0.30) * out_w)
        ry = float(rng.uniform(0.30, 0.90) * target_height)
        yy, xx = np.mgrid[0:target_height, 0:out_w].astype(np.float32)
        glare = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
        strength = float(rng.uniform(45.0, 145.0))
        img_f += glare[..., None] * strength

    if is_washed_out:
        # Strong overexposure: low contrast + positive brightness lift + bright gamma
        contrast = float(rng.uniform(0.35, 0.80))
        brightness = float(rng.uniform(15.0, 75.0))
        img_f = (img_f - 127.5) * contrast + 127.5 + brightness
        img_f = np.clip(img_f, 0.0, 255.0)
        if rng.random() < 0.65:
            gamma = float(rng.uniform(0.40, 0.75))
            img_f = 255.0 * ((img_f / 255.0) ** gamma)
    else:
        contrast = float(rng.uniform(0.45, 1.30))
        brightness = float(rng.uniform(-45.0, 45.0))
        img_f = (img_f - 127.5) * contrast + 127.5 + brightness
        img_f = np.clip(img_f, 0.0, 255.0)
        if rng.random() < 0.35:
            gamma = float(rng.uniform(0.70, 1.50))
            img_f = 255.0 * ((img_f / 255.0) ** gamma)

    if rng.random() < 0.60:
        noise_std = float(rng.uniform(2.0, 14.0) * severity)
        img_f += rng.normal(0.0, noise_std, size=img_f.shape).astype(np.float32)

    img = np.clip(img_f, 0.0, 255.0).astype(np.uint8)

    # 9. JPEG compression artifacts
    if rng.random() < 0.45:
        quality = int(rng.integers(25, 85))
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                img = dec

    return img
