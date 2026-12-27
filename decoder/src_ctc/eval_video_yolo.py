"""Full video benchmark using YOLOv8s barcode detector + v2 Variable-Width CTC CNN decoder."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src_ctc.ctc_decoder import decode_with_rotation_check
from src_ctc.model import VariableWidthBarcodeCNN
from src_ctc.model_bigru import VariableWidthBiGRUCNN

BOOK_RE = re.compile(r"^\d{7}$")
SHELF_RE = re.compile(r"^\d[A-Z]-\d-[A-Z]-\d-[a-z]$")


def is_valid_library_barcode(text: str) -> bool:
    return bool(BOOK_RE.match(text) or SHELF_RE.match(text))


def _unsharp_mask(img: np.ndarray, sigma: float = 1.5, amount: float = 1.2) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)


def _load_ctc_predictor(ckpt_path: str, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = str(ck.get("arch", "cnn"))
    model = (VariableWidthBiGRUCNN() if arch == "bigru" else VariableWidthBarcodeCNN()).to(device).eval()
    model.load_state_dict(ck["model_state"])

    @torch.no_grad()
    def pred_fn(img_bgr: np.ndarray) -> np.ndarray:
        arr = img_bgr.astype(np.float32) / 127.5 - 1.0
        inp = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))[None, ...]).to(device)
        return model(inp)[0].float().cpu().numpy()

    return pred_fn


def main() -> None:
    p = argparse.ArgumentParser(description="Run YOLOv8s + CTC CNN on library shelf video")
    p.add_argument("--video", type=str, default="testvideo/camera-20261126-204150-617198.avi")
    p.add_argument("--yolo", type=str, default="model/YOLOV8s_Barcode_Detection.pt")
    p.add_argument("--ctc-ckpt", type=str, default="checkpoints/ctc_cnn_v2/best_real.pt")
    p.add_argument("--fallback-ckpts", type=str, default="", help="Comma-separated fallback CTC checkpoints invoked only when primary fails")
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--yolo-conf", type=float, default=0.15)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--pad-minor-ratio", type=float, default=0.0, help="Extra padding ratio along bar height axis (e.g. 0.18) to avoid vertical clipping")
    p.add_argument("--max-box-long", type=int, default=0, help="Skip giant multi-book boxes whose longer side exceeds this (0=disabled)")
    p.add_argument("--max-box-short", type=int, default=0, help="Skip giant multi-book boxes whose shorter side exceeds this (0=disabled)")
    p.add_argument("--sharpen-fallback", action="store_true", help="Retry primary decoder with unsharp mask on failed crops")
    p.add_argument("--beam-width", type=int, default=16)
    p.add_argument("--rotate-90", action="store_true", default=True, help="Rotate 90 deg CCW so vertical barcodes are horizontal for YOLOv8s")
    p.add_argument("--out-json", type=str, default="testvideo/video_yolo_ctc_result.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo = YOLO(args.yolo)
    pred_ctc = _load_ctc_predictor(args.ctc_ckpt, device)
    fallback_preds = [
        (Path(ck_p.strip()).parent.name, _load_ctc_predictor(ck_p.strip(), device))
        for ck_p in args.fallback_ckpts.split(",")
        if ck_p.strip()
    ]

    cap = cv2.VideoCapture(args.video)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    t0 = time.time()

    sampled = 0
    total_yolo_boxes = 0
    skipped_giant_boxes = 0
    ctc_decoded_boxes = 0
    ctc_valid_boxes = 0
    fallback_rescued = Counter()
    hits: Counter[str] = Counter()

    for idx in range(total_frames):
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.stride != 0:
            continue
        sampled += 1

        work = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE) if args.rotate_90 else frame
        H, W = work.shape[:2]

        yres = yolo.predict(work, conf=args.yolo_conf, imgsz=args.imgsz, verbose=False)[0]
        for b in yres.boxes:
            x0, y0, x1, y1 = map(int, b.xyxy[0].tolist())
            bw, bh = x1 - x0, y1 - y0
            if bw < 20 or bh < 14:
                continue
            long_s, short_s = max(bw, bh), min(bw, bh)
            if (args.max_box_long > 0 and long_s > args.max_box_long) or (
                args.max_box_short > 0 and short_s > args.max_box_short
            ):
                skipped_giant_boxes += 1
                continue
            total_yolo_boxes += 1

            # Generous quiet-zone pad along barcode length + optional minor-axis pad
            if bw >= bh:
                pad_x = max(16, int(bw * 0.14))
                pad_y = max(8, int(bh * args.pad_minor_ratio)) if args.pad_minor_ratio > 0 else 0
            else:
                pad_y = max(16, int(bh * 0.14))
                pad_x = max(8, int(bw * args.pad_minor_ratio)) if args.pad_minor_ratio > 0 else 0
            crop = work[max(0, y0 - pad_y) : min(H, y1 + pad_y), max(0, x0 - pad_x) : min(W, x1 + pad_x)]

            d = decode_with_rotation_check(crop, pred_ctc, beam_width=args.beam_width)
            ok_valid = d.checksum_verified and d.confidence >= 0.85 and is_valid_library_barcode(d.text)

            # Fallback cascade only on failed crops
            if not ok_valid and args.sharpen_fallback:
                d_sh = decode_with_rotation_check(_unsharp_mask(crop), pred_ctc, beam_width=args.beam_width)
                if d_sh.checksum_verified and d_sh.confidence >= 0.85 and is_valid_library_barcode(d_sh.text):
                    d = d_sh
                    ok_valid = True
                    fallback_rescued["sharpen"] += 1

            if not ok_valid and fallback_preds:
                for fb_name, fb_pred in fallback_preds:
                    d_fb = decode_with_rotation_check(crop, fb_pred, beam_width=args.beam_width)
                    if d_fb.checksum_verified and d_fb.confidence >= 0.85 and is_valid_library_barcode(d_fb.text):
                        d = d_fb
                        ok_valid = True
                        fallback_rescued[fb_name] += 1
                        break

            if d.checksum_verified and d.confidence >= 0.85:
                ctc_decoded_boxes += 1
                if is_valid_library_barcode(d.text):
                    ctc_valid_boxes += 1
                    hits[d.text] += 1

        if sampled % 200 == 0:
            rate = (ctc_valid_boxes / max(1, total_yolo_boxes)) * 100
            print(
                f"[Progress] sampled={sampled} ({idx}/{total_frames}) | yolo_boxes={total_yolo_boxes} "
                f"| valid_ok={ctc_valid_boxes} ({rate:.1f}%) | unique={len(hits)}",
                flush=True,
            )

    cap.release()
    elapsed = time.time() - t0

    books_all = sorted(k for k in hits if BOOK_RE.match(k))
    shelves_all = sorted(k for k in hits if SHELF_RE.match(k))
    books_2 = sorted(k for k in books_all if hits[k] >= 2)
    shelves_2 = sorted(k for k in shelves_all if hits[k] >= 2)
    books_2_zero = sum(1 for k in books_2 if k.startswith("0"))

    report = {
        "video": args.video,
        "yolo": args.yolo,
        "ctc_ckpt": args.ctc_ckpt,
        "fallback_ckpts": [x.strip() for x in args.fallback_ckpts.split(",") if x.strip()],
        "imgsz": args.imgsz,
        "yolo_conf": args.yolo_conf,
        "stride": args.stride,
        "pad_minor_ratio": args.pad_minor_ratio,
        "sharpen_fallback": args.sharpen_fallback,
        "sampled_frames": sampled,
        "total_yolo_boxes": total_yolo_boxes,
        "skipped_giant_boxes": skipped_giant_boxes,
        "ctc_decoded_boxes": ctc_decoded_boxes,
        "ctc_valid_boxes": ctc_valid_boxes,
        "crop_decode_rate_pct": round(ctc_valid_boxes / max(1, total_yolo_boxes) * 100, 1),
        "fallback_rescued": dict(fallback_rescued),
        "unique_total": len(hits),
        "unique_books": len(books_all),
        "unique_shelves": len(shelves_all),
        "confirmed_2plus_total": len(books_2) + len(shelves_2),
        "confirmed_2plus_books": len(books_2),
        "confirmed_2plus_books_0prefix": books_2_zero,
        "confirmed_2plus_shelves": len(shelves_2),
        "shelves_2plus": shelves_2,
        "elapsed_sec": round(elapsed, 1),
        "counts": dict(hits.most_common()),
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== YOLOv8s + CTC VIDEO RESULT ===")
    print(f"Sampled: {sampled} frames | YOLO boxes: {total_yolo_boxes} (skipped giant={skipped_giant_boxes}) | time: {elapsed:.1f}s")
    print(f"CTC valid decoded boxes: {ctc_valid_boxes}/{total_yolo_boxes} ({report['crop_decode_rate_pct']}%) | fallback={dict(fallback_rescued)}")
    print(f"Unique barcodes: {len(hits)} (books={len(books_all)}, shelves={len(shelves_all)})")
    print(f"2+ frames confirmed: {len(books_2)+len(shelves_2)} (books={len(books_2)} [0xxx={books_2_zero}], shelves={len(shelves_2)})")
    print(f"Shelves (2+): {shelves_2}")


if __name__ == "__main__":
    main()
