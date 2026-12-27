"""CLI inference script for decoding cropped blurry Code128 barcode images (PyTorch or ONNX)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Set, Tuple

import cv2
import numpy as np
import torch

from .config import INPUT_HEIGHT, INPUT_WIDTH, SHELF_NUM_SLOTS, TYPE_BOOK, TYPE_SHELF
from .model import DualCode128Decoder
from .smart_inference import decode_with_rotation_check


def _load_db(path: str) -> Optional[Set[str]]:
    if not path:
        return None
    p = Path(path)
    return {line.strip() for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()}


def _preprocess(img_bgr: np.ndarray, h: int, w: int) -> np.ndarray:
    resized = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 127.5 - 1.0
    return np.ascontiguousarray(arr.transpose(2, 0, 1))[None, ...]  # (1, 3, H, W)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Decode blurry Code128 barcode crops with Smart Inference")
    p.add_argument("--ckpt", type=str, required=True, help="Path to .pt checkpoint or .onnx model")
    p.add_argument("--input", type=str, required=True, help="Image file or folder of cropped barcode images")
    p.add_argument("--force-type", type=str, default="auto", choices=["auto", "book", "shelf"])
    p.add_argument("--book-db", type=str, default="", help="Optional newline-delimited book barcode DB")
    p.add_argument("--shelf-db", type=str, default="", help="Optional newline-delimited shelf barcode DB")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    book_db = _load_db(args.book_db)
    shelf_db = _load_db(args.shelf_db)
    force_type = None if args.force_type == "auto" else (TYPE_BOOK if args.force_type == "book" else TYPE_SHELF)

    if ckpt_path.suffix.lower() == ".onnx":
        import onnxruntime as ort

        sess = ort.InferenceSession(str(ckpt_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        in_shape = sess.get_inputs()[0].shape
        img_h = int(in_shape[2]) if isinstance(in_shape[2], int) else INPUT_HEIGHT
        img_w = int(in_shape[3]) if isinstance(in_shape[3], int) else INPUT_WIDTH

        def predict_fn(img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]:
            inp = _preprocess(img_bgr, img_h, img_w)
            outs = sess.run(None, {"image": inp})
            t_out = outs[0][0]
            b_out = outs[1][0]
            s_outs = [outs[2 + i][0] for i in range(SHELF_NUM_SLOTS)]
            c_out = outs[2 + SHELF_NUM_SLOTS][0]
            return t_out, b_out, s_outs, c_out

    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        img_h = int(ckpt["img_height"])
        img_w = int(ckpt["img_width"])
        model = DualCode128Decoder(backbone=ckpt["backbone"]).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        @torch.no_grad()
        def predict_fn(img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]:
            inp = torch.from_numpy(_preprocess(img_bgr, img_h, img_w)).to(device)
            out = model(inp)
            t_out = out["type_logits"][0].float().cpu().numpy()
            b_out = out["book_logits"][0].float().cpu().numpy()
            s_outs = [s[0].float().cpu().numpy() for s in out["shelf_logits"]]
            c_out = out["checksum_logits"][0].float().cpu().numpy()
            return t_out, b_out, s_outs, c_out

    in_path = Path(args.input)
    if in_path.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = sorted(p for p in in_path.iterdir() if p.suffix.lower() in exts)
    else:
        files = [in_path]

    for img_file in files:
        img = cv2.imread(str(img_file), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[SKIP] Could not read {img_file}")
            continue
        res = decode_with_rotation_check(
            img,
            predict_logits_fn=predict_fn,
            force_type=force_type,
            book_db=book_db,
            shelf_db=shelf_db,
        )
        print(
            f"{img_file.name:28s} | type={res.barcode_type:5s} ({res.type_confidence*100:5.1f}%) "
            f"| pred={res.text:10s} (raw={res.raw_top1_text:10s}) "
            f"| conf={res.confidence*100:5.1f}% | cs_ok={res.checksum_verified} | db_ok={res.db_verified}"
            f"{' | rot180' if res.rotated_180 else ''}"
        )


if __name__ == "__main__":
    main()
