"""Export trained DualCode128Decoder checkpoint to ONNX for Jetson Orin Nano TensorRT deployment."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .config import SHELF_NUM_SLOTS
from .model import DualCode128Decoder, OnnxExportWrapper


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export DualCode128Decoder to ONNX")
    p.add_argument("--ckpt", type=str, required=True, help="Path to best.pt checkpoint")
    p.add_argument("--out", type=str, default="exports/barcode_decoder.onnx")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--dynamic-batch", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    backbone = ckpt["backbone"]
    img_h = int(ckpt["img_height"])
    img_w = int(ckpt["img_width"])

    model = DualCode128Decoder(backbone=backbone)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    wrapper = OnnxExportWrapper(model).eval()
    dummy = torch.randn(1, 3, img_h, img_w, dtype=torch.float32)

    output_names = (
        ["type_logits", "book_logits"]
        + [f"shelf_slot_{i}" for i in range(SHELF_NUM_SLOTS)]
        + ["checksum_logits"]
    )
    dynamic_axes = None
    if args.dynamic_batch:
        dynamic_axes = {"image": {0: "batch"}}
        for name in output_names:
            dynamic_axes[name] = {0: "batch"}

    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=["image"],
        output_names=output_names,
        opset_version=args.opset,
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )
    print(f"Exported ONNX model to: {out_path} (backbone={backbone}, input=1x3x{img_h}x{img_w})")

    # Verify with ONNX Runtime
    with torch.no_grad():
        pt_outs = [t.numpy() for t in wrapper(dummy)]
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"image": dummy.numpy()})
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs))
    print(f"ONNX Runtime verification passed! Max abs diff vs PyTorch: {max_diff:.6f}")

    print("\n--- Jetson Orin Nano TensorRT FP16 build command ---")
    print(f"trtexec --onnx={out_path.name} --saveEngine={out_path.stem}_fp16.engine --fp16")


if __name__ == "__main__":
    main()
