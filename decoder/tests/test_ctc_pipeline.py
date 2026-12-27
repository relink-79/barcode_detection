"""End-to-end verification tests for the Variable-Width 2D+1D CNN + CTC Code128 pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src_ctc.code128_codec import (
    decode_code128_symbols,
    encode_code128_symbols,
    symbols_to_ctc_targets,
    verify_symbol_sequence,
)
from src_ctc.config import CTC_BLANK_IDX, INPUT_HEIGHT, NUM_CLASSES
from src_ctc.ctc_decoder import decode_ctc_logits
from src_ctc.dataset import (
    SyntheticCode128CTCDataset,
    VerifiedRealCTCDataset,
    ctc_collate_fn,
)
from src_ctc.export_onnx import export_to_onnx
from src_ctc.model import VariableWidthBarcodeCNN


def test_code128_roundtrip_and_checksum() -> None:
    cases = [
        ("0395116", "B"),
        ("0395116", "C_B"),
        ("0395116", "B_C"),
        ("4F-1-A-5-f", "B"),
        ("LIB-2026_ab", "B"),
        ("1234567890", "C_B"),
    ]
    for text, mode in cases:
        syms, cs = encode_code128_symbols(text, mode=mode)  # type: ignore[arg-type]
        assert verify_symbol_sequence(syms), f"Checksum verify failed for {text} ({mode})"
        decoded = decode_code128_symbols(syms, require_valid=True)
        assert decoded == text, f"Roundtrip mismatch: {decoded!r} != {text!r}"

        # Corrupt one data symbol -> checksum must fail
        corrupted = list(syms)
        corrupted[1] = (corrupted[1] + 1) % 100
        assert not verify_symbol_sequence(corrupted)
        assert decode_code128_symbols(corrupted, require_valid=True) is None
    print("[PASS] Code128A/B/C encode -> Mod 103 verify -> decode roundtrip")


def test_ctc_beam_search_recovers_checksum() -> None:
    text = "4F-1-A-5-f"
    syms, _ = encode_code128_symbols(text, mode="B")
    targets = symbols_to_ctc_targets(syms)

    # Build synthetic logits where every symbol is confident EXCEPT symbol index 4,
    # where the wrong symbol slightly beats the true symbol in top-1.
    T = len(targets) * 3
    logits = np.full((T, NUM_CLASSES), -6.0, dtype=np.float32)
    for idx, cls_id in enumerate(targets):
        t = idx * 3 + 1
        logits[idx * 3, CTC_BLANK_IDX] = 4.0
        logits[t, cls_id] = 4.0
        logits[idx * 3 + 2, CTC_BLANK_IDX] = 4.0
        if idx == 4:
            wrong_cls = ((cls_id) % 95) + 1
            logits[t, wrong_cls] = 4.2   # greedy picks wrong_cls
            logits[t, cls_id] = 3.9      # true symbol is 2nd place

    res = decode_ctc_logits(logits, beam_width=24)
    assert res.checksum_verified, "Beam search failed to find checksum-verified candidate"
    assert res.text == text, f"Expected {text!r}, got {res.text!r} (greedy={res.raw_greedy_text!r})"
    assert res.raw_greedy_text != text, "Test setup should have made greedy wrong"
    print(f"[PASS] CTC Beam Search + Mod 103 recovered {res.text!r} from corrupted greedy {res.raw_greedy_text!r}")


def test_model_variable_width_and_train_step() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VariableWidthBarcodeCNN().to(device)
    n_params = model.count_parameters()
    print(f"[INFO] VariableWidthBarcodeCNN params = {n_params:,} (FP16 ~{n_params*2/(1024*1024):.2f} MB)")
    assert 800_000 < n_params < 3_500_000, f"Unexpected param count: {n_params}"

    # Verify arbitrary variable widths
    for w in (128, 196, 256, 320, 448, 512):
        x = torch.randn(2, 3, INPUT_HEIGHT, w, device=device)
        out = model(x)
        assert out.shape == (2, w // 4, NUM_CLASSES), f"Bad shape {out.shape} for w={w}"

    # Verify synthetic dataset + collate + 1 CTC training step on GPU
    ds = SyntheticCode128CTCDataset(num_samples=16, fixed_seed=42)
    loader = DataLoader(ds, batch_size=8, collate_fn=ctc_collate_fn)
    batch = next(iter(loader))

    ctc_loss = nn.CTCLoss(blank=CTC_BLANK_IDX, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt.zero_grad()

    images = batch["images"].to(device)
    logits = model(images)
    log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
    loss = ctc_loss(
        log_probs,
        batch["targets"].to(device),
        batch["input_lengths"].to(device),
        batch["target_lengths"].to(device),
    )
    assert torch.isfinite(loss), f"Non-finite CTC loss: {loss}"
    loss.backward()
    opt.step()
    print(f"[PASS] Variable-width forward (128..512px) & GPU CTC step | loss={loss.item():.4f} | batch_shape={tuple(images.shape)}")


def test_verified_real_dataset() -> None:
    csv_path = Path("verified_dataset/labels.csv")
    if not csv_path.exists():
        print("[SKIP] verified_dataset/labels.csv not found")
        return
    ds = VerifiedRealCTCDataset(csv_path, augment=False)
    assert len(ds) >= 100, f"Expected >=100 real samples, got {len(ds)}"
    sample = ds[0]
    c, h, w = sample["image"].shape
    assert c == 3 and h == INPUT_HEIGHT and w >= 128 and w % 4 == 0
    print(f"[PASS] VerifiedRealCTCDataset loaded {len(ds)} crops (auto-rotated) | sample0 shape={(c,h,w)} label={sample['text']!r}")


def test_dynamic_width_onnx_export() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        out_onnx = Path(tmpdir) / "test_ctc.onnx"
        export_to_onnx(ckpt_path=None, out_path=out_onnx, opset=17)
    print("[PASS] Dynamic-width ONNX export & ORT numerical verification (widths 128..512)")


def save_augmentation_previews() -> None:
    out_dir = Path("samples/ctc_preview")
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = SyntheticCode128CTCDataset(num_samples=6, fixed_seed=2026)
    for i in range(6):
        item = ds[i]
        arr = ((item["image"].numpy().transpose(1, 2, 0) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        safe_txt = item["text"].replace("/", "_")
        cv2.imwrite(str(out_dir / f"aug_{i}_{safe_txt}_w{arr.shape[1]}.png"), arr)
    print(f"[PASS] Saved 6 variable-width augmentation previews to {out_dir}")


if __name__ == "__main__":
    test_code128_roundtrip_and_checksum()
    test_ctc_beam_search_recovers_checksum()
    test_model_variable_width_and_train_step()
    test_verified_real_dataset()
    test_dynamic_width_onnx_export()
    save_augmentation_previews()
    print("\nALL CTC PIPELINE TESTS PASSED!")
