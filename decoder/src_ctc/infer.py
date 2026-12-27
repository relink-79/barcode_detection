"""Inference CLI for Variable-Width 2D+1D CNN + CTC Code128 Decoder (PyTorch or ONNX)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Set

import cv2
import numpy as np
import torch

from .ctc_decoder import decode_with_rotation_check
from .model import VariableWidthBarcodeCNN


def _load_db(path: str) -> Optional[Set[str]]:
    if not path:
        return None
    p = Path(path)
    return {line.strip() for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()}


def _to_input_tensor(img_bgr: np.ndarray) -> np.ndarray:
    arr = img_bgr.astype(np.float32) / 127.5 - 1.0
    return np.ascontiguousarray(arr.transpose(2, 0, 1))[None, ...]  # (1, 3, H, W)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Decode variable-width blurry Code128 barcodes with CTC + Mod 103")
    p.add_argument("--ckpt", type=str, required=True, help="Path to .pt checkpoint or .onnx model")
    p.add_argument("--input", type=str, required=True, help="Image file or folder of cropped barcode images")
    p.add_argument("--beam-width", type=int, default=24)
    p.add_argument("--db", type=str, default="", help="Optional newline-delimited barcode whitelist DB")
    p.add_argument("--no-auto-rotate", action="store_true", help="Disable automatic h>w vertical->horizontal rotation")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    whitelist_db = _load_db(args.db)

    if ckpt_path.suffix.lower() == ".onnx":
        import onnxruntime as ort

        sess = ort.InferenceSession(str(ckpt_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

        def predict_fn(img_bgr: np.ndarray) -> np.ndarray:
            inp = _to_input_tensor(img_bgr)
            out = sess.run(None, {"image": inp})[0]  # (1, T, 108)
            return out[0]
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = VariableWidthBarcodeCNN().to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        @torch.no_grad()
        def predict_fn(img_bgr: np.ndarray) -> np.ndarray:
            inp = torch.from_numpy(_to_input_tensor(img_bgr)).to(device)
            out = model(inp)  # (1, T, 108)
            return out[0].float().cpu().numpy()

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
            beam_width=args.beam_width,
            whitelist_db=whitelist_db,
            auto_rotate_vertical=(not args.no_auto_rotate),
        )
        print(
            f"{img_file.name:36s} | pred={res.text:14s} (greedy={res.raw_greedy_text:14s}) "
            f"| conf={res.confidence*100:5.1f}% | cs_ok={str(res.checksum_verified):5s} "
            f"| db_ok={str(res.db_verified):5s}{' | rot180' if res.rotated_180 else ''}"
        )


if __name__ == "__main__":
    main()
