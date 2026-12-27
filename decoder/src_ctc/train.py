"""Training script for the Variable-Width 2D+1D CNN + CTC Code128 Decoder (RTX 5060 Ti 16GB)."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import CTC_BLANK_IDX, CTCTrainConfig
from .ctc_decoder import decode_ctc_logits, decode_with_rotation_check, greedy_ctc_decode
from .code128_codec import decode_code128_symbols, verify_symbol_sequence
from .dataset import (
    MixedCTCDataset,
    SyntheticCode128CTCDataset,
    VerifiedRealCTCDataset,
    ctc_collate_fn,
)
from .model import VariableWidthBarcodeCNN
from .model_bigru import VariableWidthBiGRUCNN


def _build_model(arch: str) -> nn.Module:
    if arch == "bigru":
        return VariableWidthBiGRUCNN()
    return VariableWidthBarcodeCNN()


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    ctc_loss_fn: nn.CTCLoss,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    use_beam_eval: bool = False,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    exact_match = 0
    cs_verified_correct = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            input_lengths = batch["input_lengths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)
            texts = batch["texts"]

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(images)  # (B, T, C)

            # CTCLoss requires float32 log_probs of shape (T, B, C)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            loss = ctc_loss_fn(log_probs.transpose(0, 1), targets, input_lengths, target_lengths)

            bsz = images.size(0)
            total_loss += float(loss.item()) * bsz
            total_samples += bsz

            lp_np = log_probs.cpu().numpy()
            in_lens = batch["input_lengths"].tolist()
            for i, gt_text in enumerate(texts):
                seq_lp = lp_np[i, : in_lens[i]]
                if use_beam_eval:
                    res = decode_ctc_logits(seq_lp, beam_width=16)
                    pred_text = res.text
                    cs_ok = res.checksum_verified
                else:
                    syms, _ = greedy_ctc_decode(seq_lp)
                    cs_ok = verify_symbol_sequence(syms)
                    pred_text = decode_code128_symbols(syms, require_valid=False) or ""

                if pred_text == gt_text:
                    exact_match += 1
                    if cs_ok:
                        cs_verified_correct += 1

    return {
        "loss": total_loss / max(1, total_samples),
        "exact_acc": exact_match / max(1, total_samples),
        "cs_exact_acc": cs_verified_correct / max(1, total_samples),
    }


def _eval_real_csv(
    model: nn.Module,
    csv_path: str | Path,
    device: torch.device,
    use_tight: bool = False,
    beam_width: int = 16,
) -> Dict[str, float]:
    """Evaluate on held-out real barcode crops with 0°/180° rotation check + CTC Beam + Mod 103."""
    model.eval()
    p = Path(csv_path)
    base_dir = p.parent
    rows: List[Tuple[Path, str]] = []
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            col = "tight_filename" if (use_tight and "tight_filename" in row) else (
                "filename" if "filename" in row else "image_path"
            )
            img_p = Path(row[col])
            if not img_p.is_absolute():
                img_p = base_dir / img_p
            if img_p.exists() and row.get("label"):
                rows.append((img_p, row["label"].strip()))

    @torch.no_grad()
    def predict_fn(img_bgr: np.ndarray) -> np.ndarray:
        arr = img_bgr.astype(np.float32) / 127.5 - 1.0
        inp = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))[None, ...]).to(device)
        out = model(inp)
        return out[0].float().cpu().numpy()

    exact = 0
    cs_exact = 0
    for img_p, gt in rows:
        img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        res = decode_with_rotation_check(img, predict_logits_fn=predict_fn, beam_width=beam_width)
        if res.text == gt:
            exact += 1
            if res.checksum_verified:
                cs_exact += 1

    total = max(1, len(rows))
    return {
        "real_total": float(len(rows)),
        "real_exact_acc": exact / total,
        "real_cs_exact_acc": cs_exact / total,
    }


def parse_args() -> argparse.Namespace:
    cfg = CTCTrainConfig()
    p = argparse.ArgumentParser(description="Train Variable-Width 2D+1D CNN / BiGRU + CTC Code128 Decoder")
    p.add_argument("--arch", type=str, default="cnn", choices=["cnn", "bigru"], help="Model architecture")
    p.add_argument("--epochs", type=int, default=cfg.epochs)
    p.add_argument("--batch-size", type=int, default=cfg.batch_size)
    p.add_argument("--samples-per-epoch", type=int, default=cfg.samples_per_epoch)
    p.add_argument("--val-samples", type=int, default=cfg.val_samples)
    p.add_argument("--lr", type=float, default=cfg.lr)
    p.add_argument("--weight-decay", type=float, default=cfg.weight_decay)
    p.add_argument("--num-workers", type=int, default=cfg.num_workers)
    p.add_argument("--amp-dtype", type=str, default=cfg.amp_dtype, choices=["bfloat16", "float16", "float32"])
    p.add_argument("--output-dir", type=str, default=cfg.output_dir)
    p.add_argument("--resume", type=str, default="", help="Optional checkpoint .pt to resume/fine-tune from")
    p.add_argument("--real-csv", type=str, default=cfg.real_csv, help="Comma-separated real CSV paths (e.g. verified_dataset/train_aligned.csv,mined_dataset/mined_train.csv)")
    p.add_argument("--val-real-csv", type=str, default="", help="Optional held-out verified_dataset/test_labels.csv")
    p.add_argument("--real-mix-ratio", type=float, default=cfg.real_mix_ratio)
    p.add_argument("--use-tight", action="store_true", help="Use tight/ crops from verified_dataset")
    p.add_argument("--severity", type=float, default=1.0, help="Augmentation severity multiplier")
    p.add_argument("--heavy-blur", action="store_true", help="Enable heavy motion blur (9..21px) + ±18 deg tilt specialist mode")
    p.add_argument("--seed", type=int, default=cfg.seed)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_amp = device.type == "cuda" and args.amp_dtype != "float32"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    model = _build_model(args.arch).to(device)
    print(
        f"[Model] {model.__class__.__name__} (arch={args.arch}) | params={model.count_parameters():,} "
        f"(FP16 ~{model.count_parameters() * 2 / (1024 * 1024):.2f} MB) | device={device}"
    )

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"[Resume] Loaded weights from {args.resume}")

    # CTC training uses upright 0° barcodes; 180° orientation is handled cleanly at inference time
    train_synth = SyntheticCode128CTCDataset(
        num_samples=args.samples_per_epoch,
        severity=args.severity,
        allow_180_flip=False,
        heavy_blur=args.heavy_blur,
    )
    if args.real_csv:
        csv_paths = [p.strip() for p in args.real_csv.split(",") if p.strip()]
        real_datasets = [
            VerifiedRealCTCDataset(csv_path=cp, use_tight=args.use_tight, augment=True)
            for cp in csv_paths
        ]
        real_ds = torch.utils.data.ConcatDataset(real_datasets) if len(real_datasets) > 1 else real_datasets[0]
        print(f"[Real Data] Loaded {len(real_ds)} verified/mined crops from {csv_paths} (mix={args.real_mix_ratio})")
        train_ds = MixedCTCDataset(train_synth, real_ds, real_ratio=args.real_mix_ratio)  # type: ignore[arg-type]
    else:
        train_ds = train_synth

    val_ds = SyntheticCode128CTCDataset(
        num_samples=args.val_samples,
        severity=args.severity,
        allow_180_flip=False,
        heavy_blur=args.heavy_blur,
        fixed_seed=args.seed + 100_000,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        collate_fn=ctc_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2),
        pin_memory=(device.type == "cuda"),
        collate_fn=ctc_collate_fn,
    )

    ctc_loss_fn = nn.CTCLoss(blank=CTC_BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
    )

    best_acc = -1.0
    best_real_acc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_seen = 0

        for step, batch in enumerate(train_loader, start=1):
            images = batch["images"].to(device, non_blocking=True)
            input_lengths = batch["input_lengths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(images)

            log_probs = F.log_softmax(logits.float(), dim=-1)
            loss = ctc_loss_fn(log_probs.transpose(0, 1), targets, input_lengths, target_lengths)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            scheduler.step()
            bsz = images.size(0)
            running_loss += float(loss.item()) * bsz
            n_seen += bsz

            if step % 100 == 0 or step == len(train_loader):
                print(
                    f"Epoch {epoch:02d}/{args.epochs} | step {step:4d}/{len(train_loader)} "
                    f"| train_loss={running_loss / max(1, n_seen):.4f} "
                    f"| lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )

        val_metrics = _eval_epoch(
            model, val_loader, ctc_loss_fn, device, use_amp, amp_dtype,
            use_beam_eval=(epoch == args.epochs),
        )
        real_metrics: Dict[str, float] = {}
        if args.val_real_csv:
            real_metrics = _eval_real_csv(model, args.val_real_csv, device, use_tight=args.use_tight)

        elapsed = time.time() - t0
        row = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, n_seen),
            **{f"val_{k}": v for k, v in val_metrics.items()},
            **real_metrics,
            "elapsed_sec": round(elapsed, 1),
        }
        history.append(row)
        real_str = (
            f" | REAL_TEST exact={real_metrics['real_exact_acc']*100:.1f}% "
            f"cs={real_metrics['real_cs_exact_acc']*100:.1f}% (n={int(real_metrics['real_total'])})"
            if real_metrics
            else ""
        )
        print(
            f"[Epoch {epoch:02d} Done in {elapsed:.1f}s] "
            f"train_loss={row['train_loss']:.4f} | val_loss={val_metrics['loss']:.4f} "
            f"| exact_acc={val_metrics['exact_acc']*100:.2f}% "
            f"| cs_verified_acc={val_metrics['cs_exact_acc']*100:.2f}%{real_str}",
            flush=True,
        )

        ckpt_payload = {
            "arch": args.arch,
            "model_state": model.state_dict(),
            "epoch": epoch,
            "val_exact_acc": val_metrics["exact_acc"],
            "val_cs_exact_acc": val_metrics["cs_exact_acc"],
            "real_exact_acc": real_metrics.get("real_exact_acc", -1.0),
            "img_height": CTCTrainConfig.img_height,
            "min_width": CTCTrainConfig.min_width,
            "max_width": CTCTrainConfig.max_width,
            "num_classes": model.num_classes,
        }
        torch.save(ckpt_payload, out_dir / "last.pt")
        if val_metrics["exact_acc"] > best_acc:
            best_acc = val_metrics["exact_acc"]
            torch.save(ckpt_payload, out_dir / "best.pt")
        if real_metrics and real_metrics["real_exact_acc"] >= best_real_acc:
            best_real_acc = real_metrics["real_exact_acc"]
            torch.save(ckpt_payload, out_dir / "best_real.pt")

        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
