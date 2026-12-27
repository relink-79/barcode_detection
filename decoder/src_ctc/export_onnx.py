"""Export VariableWidthBarcodeCNN to dynamic-width ONNX for Jetson Orin Nano TensorRT FP16."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .config import INPUT_HEIGHT
from .model import VariableWidthBarcodeCNN
from .model_bigru import VariableWidthBiGRUCNN


def export_to_onnx(
    ckpt_path: str | Path | None,
    out_path: str | Path,
    opset: int = 17,
    arch: str = "auto",
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = None
    if ckpt_path is not None and str(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if arch == "auto":
            arch = str(ckpt.get("arch", "cnn"))
    elif arch == "auto":
        arch = "cnn"

    model = (VariableWidthBiGRUCNN() if arch == "bigru" else VariableWidthBarcodeCNN()).eval()
    if ckpt is not None:
        model.load_state_dict(ckpt["model_state"])

    dummy = torch.randn(1, 3, INPUT_HEIGHT, 320, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={
            "image": {0: "batch", 3: "width"},
            "logits": {0: "batch", 1: "time"},
        },
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[ONNX] Exported dynamic-width model to {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB)")

    # Verify with ONNX Runtime across multiple variable widths (128, 256, 384, 512)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    for w in (128, 256, 384, 512):
        x = torch.randn(2, 3, INPUT_HEIGHT, w, dtype=torch.float32)
        with torch.no_grad():
            pt_out = model(x).numpy()
        ort_out = sess.run(None, {"image": x.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        assert ort_out.shape == (2, w // 4, model.num_classes), f"Unexpected shape: {ort_out.shape}"
        assert max_diff < 1e-4, f"ONNX mismatch at width={w}: max_diff={max_diff}"
        print(f"  [Verified] width={w:3d} -> logits={ort_out.shape} | max_diff={max_diff:.2e}")

    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export VariableWidthBarcodeCNN to dynamic-width ONNX")
    p.add_argument("--ckpt", type=str, required=True, help="Path to trained .pt checkpoint")
    p.add_argument("--out", type=str, default="exports/ctc_barcode_decoder.onnx")
    p.add_argument("--opset", type=int, default=17)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    export_to_onnx(args.ckpt, args.out, opset=args.opset)


if __name__ == "__main__":
    main()
