"""End-to-end video benchmark without external YOLO: OpenCV vertical barcode ROI + Old ResNet vs New CTC."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

from src.model import DualCode128Decoder
from src.smart_inference import decode_with_rotation_check as resnet_decode
from src_ctc.ctc_decoder import decode_with_rotation_check as ctc_decode
from src_ctc.model import VariableWidthBarcodeCNN

BOOK_RE = re.compile(r"^\d{7}$")
SHELF_RE = re.compile(r"^\d[A-Z]-\d-[A-Z]-\d-[a-z]$")


def classify_valid_label(text: str) -> str | None:
    if BOOK_RE.match(text):
        return "book"
    if SHELF_RE.match(text):
        return "shelf"
    return None


def detect_vertical_barcodes(frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Fast OpenCV gradient-based vertical 1D barcode ROI detector (no YOLO needed)."""
    H, W = frame.shape[:2]
    small = cv2.resize(frame, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # Vertical barcodes have strong Y-gradient (horizontal bars) and weak X-gradient
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    diff = np.clip(np.abs(gy) - np.abs(gx) * 0.85, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(diff, (3, 9), 0)
    _, thresh = cv2.threshold(blurred, 35, 255, cv2.THRESH_BINARY)

    # Connect vertically without merging neighboring book spines horizontally
    k_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 19))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k_vert)
    closed = cv2.erode(closed, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)), iterations=1)
    closed = cv2.dilate(closed, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7)), iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        x, y, w, h = x * 2, y * 2, w * 2, h * 2
        if h < 110 or w < 14 or w > 220:
            continue
        aspect = h / max(1, w)
        if aspect < 1.5 or aspect > 16.0:
            continue
        # Generous vertical Quiet Zone padding so STOP + Checksum bars are never clipped
        pad_y = max(28, int(h * 0.18))
        pad_x = max(10, int(w * 0.25))
        boxes.append((
            max(0, x - pad_x),
            max(0, y - pad_y),
            min(W, x + w + pad_x),
            min(H, y + h + pad_y),
        ))
    return boxes


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark Old ResNet vs New CTC on a library shelf video")
    p.add_argument("--video", type=str, default="testvideo/camera-20261126-204150-617198.avi")
    p.add_argument("--stride", type=int, default=5, help="Sample every N frames (default 5 -> ~6fps)")
    p.add_argument("--ctc-ckpt", type=str, default="checkpoints/ctc_cnn_v2/best_real.pt")
    p.add_argument("--resnet-ckpt", type=str, default="model/teacher_resnet50/resnet50_best.pt")
    p.add_argument("--skip-resnet", action="store_true", help="Run CTC model only (faster)")
    p.add_argument("--out-json", type=str, default="testvideo/video_benchmark_v2.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load New 1.66M CTC model
    ctc_ckpt = torch.load(args.ctc_ckpt, map_location=device, weights_only=False)
    ctc_model = VariableWidthBarcodeCNN().to(device).eval()
    ctc_model.load_state_dict(ctc_ckpt["model_state"])

    @torch.no_grad()
    def pred_ctc(img_bgr: np.ndarray) -> np.ndarray:
        arr = img_bgr.astype(np.float32) / 127.5 - 1.0
        inp = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))[None, ...]).to(device)
        return ctc_model(inp)[0].float().cpu().numpy()

    # Optionally load Old 25M ResNet50 model
    pred_resnet = None
    if not args.skip_resnet:
        res_ckpt = torch.load(args.resnet_ckpt, map_location=device, weights_only=False)
        res_h = int(res_ckpt["img_height"])
        res_w = int(res_ckpt["img_width"])
        res_model = DualCode128Decoder(backbone=res_ckpt["backbone"]).to(device).eval()
        res_model.load_state_dict(res_ckpt["model_state"])

        @torch.no_grad()
        def _pred_resnet(img_bgr: np.ndarray):
            resized = cv2.resize(img_bgr, (res_w, res_h), interpolation=cv2.INTER_LINEAR)
            arr = resized.astype(np.float32) / 127.5 - 1.0
            inp = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))[None, ...]).to(device)
            out = res_model(inp)
            return (
                out["type_logits"][0].float().cpu().numpy(),
                out["book_logits"][0].float().cpu().numpy(),
                [s[0].float().cpu().numpy() for s in out["shelf_logits"]],
                out["checksum_logits"][0].float().cpu().numpy(),
            )
        pred_resnet = _pred_resnet

    cap = cv2.VideoCapture(args.video)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    t0 = time.time()

    sampled = 0
    total_rois = 0
    ctc_hits: Counter[str] = Counter()
    res_hits: Counter[str] = Counter()
    ctc_crop_ok = 0
    res_crop_ok = 0

    for idx in range(total_frames):
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.stride != 0:
            continue
        sampled += 1
        boxes = detect_vertical_barcodes(frame)
        for (x0, y0, x1, y1) in boxes:
            crop = frame[y0:y1, x0:x1]
            total_rois += 1

            # New CTC decode (requires Mod 103 checksum + valid format + conf >= 0.85)
            c_res = ctc_decode(crop, predict_logits_fn=pred_ctc, beam_width=16)
            if c_res.checksum_verified and c_res.confidence >= 0.85 and classify_valid_label(c_res.text):
                ctc_hits[c_res.text] += 1
                ctc_crop_ok += 1

            # Old ResNet decode (optional)
            if pred_resnet is not None:
                rot_crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE) if crop.shape[0] > crop.shape[1] else crop
                r_res = resnet_decode(rot_crop, predict_logits_fn=pred_resnet)
                if r_res.checksum_verified and r_res.confidence >= 0.50 and classify_valid_label(r_res.text):
                    res_hits[r_res.text] += 1
                    res_crop_ok += 1

        if sampled % 200 == 0:
            print(
                f"[Progress] sampled={sampled} ({idx}/{total_frames}) | rois={total_rois} "
                f"| CTC_ok={ctc_crop_ok} (uniq={len(ctc_hits)}) | ResNet_ok={res_crop_ok} (uniq={len(res_hits)})",
                flush=True,
            )

    cap.release()
    elapsed = time.time() - t0

    def _summarize(counter: Counter[str]) -> Dict[str, object]:
        books_all = sorted(k for k in counter if BOOK_RE.match(k))
        shelves_all = sorted(k for k in counter if SHELF_RE.match(k))
        books_2plus = sorted(k for k in books_all if counter[k] >= 2)
        shelves_2plus = sorted(k for k in shelves_all if counter[k] >= 2)
        return {
            "unique_total": len(counter),
            "unique_books": len(books_all),
            "unique_shelves": len(shelves_all),
            "confirmed_2plus_total": len(books_2plus) + len(shelves_2plus),
            "confirmed_2plus_books": len(books_2plus),
            "confirmed_2plus_shelves": len(shelves_2plus),
            "books_2plus_list": books_2plus,
            "shelves_2plus_list": shelves_2plus,
            "counts": dict(counter.most_common()),
        }

    report = {
        "video": args.video,
        "sampled_frames": sampled,
        "total_rois": total_rois,
        "elapsed_sec": round(elapsed, 1),
        "ctc_crop_ok": ctc_crop_ok,
        "resnet_crop_ok": res_crop_ok,
        "ctc": _summarize(ctc_hits),
        "resnet": _summarize(res_hits),
    }

    out_p = Path(args.out_json)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== FULL VIDEO BENCHMARK SUMMARY ===")
    print(f"Video: {args.video} | sampled={sampled} frames | ROIs={total_rois} | time={elapsed:.1f}s")
    print(f"  Old ResNet50 (25M) : crops_ok={res_crop_ok:4d} | unique={report['resnet']['unique_total']:3d} "
          f"(2+ frames confirmed: {report['resnet']['confirmed_2plus_total']} [book={report['resnet']['confirmed_2plus_books']}, shelf={report['resnet']['confirmed_2plus_shelves']}])")
    print(f"  New CTC CNN (1.66M): crops_ok={ctc_crop_ok:4d} | unique={report['ctc']['unique_total']:3d} "
          f"(2+ frames confirmed: {report['ctc']['confirmed_2plus_total']} [book={report['ctc']['confirmed_2plus_books']}, shelf={report['ctc']['confirmed_2plus_shelves']}])")
    print(f"Saved report to {out_p}")


if __name__ == "__main__":
    main()
