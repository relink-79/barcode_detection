"""End-to-end smoke test for Code128 encoder, augmentations, GPU model, Smart Inference, and ONNX export."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
import torch

from src.augment import apply_barcode_augmentations
from src.code128 import (
    CODE128_PATTERNS,
    encode_code128_symbols,
    render_code128_image,
    valid_code128_checksums,
)
from src.config import INPUT_HEIGHT, INPUT_WIDTH, TYPE_BOOK, TYPE_SHELF
from src.dataset import SyntheticDualCode128Dataset
from src.model import DualCode128Decoder, OnnxExportWrapper
from src.smart_inference import smart_decode_single
from src.train import compute_multitask_loss


def test_code128_spec() -> None:
    assert len(CODE128_PATTERNS) == 107
    for idx in range(106):
        pat = CODE128_PATTERNS[idx]
        assert len(pat) == 6, f"Pattern {idx} length != 6"
        assert sum(int(c) for c in pat) == 11, f"Pattern {idx} module sum != 11"
    assert len(CODE128_PATTERNS[106]) == 7
    assert sum(int(c) for c in CODE128_PATTERNS[106]) == 13

    for text in ("0395116", "0643217", "4F-1-A-5-f"):
        syms, cs = encode_code128_symbols(text, mode="B")
        assert 0 <= cs <= 102
        assert cs in valid_code128_checksums(text)
    print("[OK] ISO/IEC 15417 Code128 patterns & Mod 103 checksums verified.")


def save_visual_samples() -> None:
    out_dir = Path("samples")
    out_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(123)
    examples = [
        ("book_0395116_B", "0395116", "B"),
        ("book_0643217_CB", "0643217", "C_B"),
        ("shelf_4F-1-A-5-f", "4F-1-A-5-f", "B"),
    ]
    for name, text, mode in examples:
        clean, _ = render_code128_image(text, mode=mode)  # type: ignore[arg-type]
        aug = apply_barcode_augmentations(clean, rng, INPUT_HEIGHT, INPUT_WIDTH, severity=1.0)
        cv2.imwrite(str(out_dir / f"{name}_clean.png"), clean)
        cv2.imwrite(str(out_dir / f"{name}_aug.png"), aug)
    print(f"[OK] Saved visual sample barcodes to {out_dir.resolve()}")


def test_gpu_and_smart_inference() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    if device.type == "cuda":
        print(f"[INFO] PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, BF16: {torch.cuda.is_bf16_supported()}")

    ds = SyntheticDualCode128Dataset(num_samples=16, fixed_seed=42)
    batch_items = [ds[i] for i in range(8)]
    batch = {
        "image": torch.stack([b["image"] for b in batch_items]).to(device),
        "barcode_type": torch.stack([b["barcode_type"] for b in batch_items]).to(device),
        "book_targets": torch.stack([b["book_targets"] for b in batch_items]).to(device),
        "shelf_targets": torch.stack([b["shelf_targets"] for b in batch_items]).to(device),
        "checksum": torch.stack([b["checksum"] for b in batch_items]).to(device),
        "has_checksum": torch.stack([b["has_checksum"] for b in batch_items]).to(device),
    }

    for backbone in ("resnet50", "mobilenet_v2"):
        model = DualCode128Decoder(backbone=backbone).to(device)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        t0 = time.time()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(batch["image"])
            loss, metrics = compute_multitask_loss(out, batch)
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.time() - t0) * 1000
        print(f"[OK] {backbone:12s} | params={n_params:.2f}M | loss={metrics['total']:.3f} | fwd+bwd={dt:.1f}ms")

        # Smart inference sanity check
        res = smart_decode_single(
            out["type_logits"][0].detach().float().cpu().numpy(),
            out["book_logits"][0].detach().float().cpu().numpy(),
            [s[0].detach().float().cpu().numpy() for s in out["shelf_logits"]],
            out["checksum_logits"][0].detach().float().cpu().numpy(),
        )
        assert res.barcode_type in ("book", "shelf")
        assert len(res.text) in (7, 10)

    # Test ONNX export with MobileNetV2
    import onnxruntime as ort

    export_dir = Path("exports")
    export_dir.mkdir(exist_ok=True)
    onnx_path = export_dir / "smoke_mobilenetv2.onnx"
    m_cpu = DualCode128Decoder(backbone="mobilenet_v2").eval()
    wrapper = OnnxExportWrapper(m_cpu).eval()
    dummy = torch.randn(1, 3, INPUT_HEIGHT, INPUT_WIDTH)
    torch.onnx.export(wrapper, dummy, str(onnx_path), opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {sess.get_inputs()[0].name: dummy.numpy()})
    with torch.no_grad():
        pt_outs = [t.numpy() for t in wrapper(dummy)]
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs))
    assert max_diff < 1e-4, f"ONNX mismatch too large: {max_diff}"
    onnx_path.unlink(missing_ok=True)
    print(f"[OK] ONNX export + ONNX Runtime check passed (max_diff={max_diff:.2e}).")


if __name__ == "__main__":
    test_code128_spec()
    save_visual_samples()
    test_gpu_and_smart_inference()
    print("\nALL SMOKE TESTS PASSED!")
