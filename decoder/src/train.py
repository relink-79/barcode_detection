"""Training & Knowledge Distillation script optimized for RTX 5060 Ti 16GB (BF16 AMP).

Examples:
  # 1. Train Teacher (ResNet50) on synthetic blurry Code128 barcodes (book + shelf)
  python -m src.train --backbone resnet50 --epochs 30 --batch-size 128 --output-dir checkpoints/teacher_resnet50

  # 2. Distill Student (MobileNetV2) for Jetson Orin Nano
  python -m src.train --backbone mobilenet_v2 --epochs 30 --batch-size 192 ^
      --teacher-ckpt checkpoints/teacher_resnet50/best.pt --output-dir checkpoints/student_mobilenetv2

  # 3. Fine-tune with real YOLO-cropped shelf barcodes
  python -m src.train --backbone mobilenet_v2 --resume checkpoints/student_mobilenetv2/best.pt ^
      --real-csv data/real_crops.csv --real-mix-ratio 0.3 --lr 2e-4 --epochs 10 ^
      --output-dir checkpoints/student_finetuned
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import (
    BOOK_NUM_SLOTS,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    SHELF_NUM_SLOTS,
    TYPE_BOOK,
    TYPE_SHELF,
)
from .dataset import MixedBarcodeDataset, RealBarcodeCSVDataset, SyntheticDualCode128Dataset
from .model import DualCode128Decoder
from .smart_inference import smart_decode_single


def _kl_distill(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temp: float) -> torch.Tensor:
    log_p = F.log_softmax(student_logits / temp, dim=-1)
    q = F.softmax(teacher_logits / temp, dim=-1)
    return F.kl_div(log_p, q, reduction="batchmean") * (temp * temp)


def compute_multitask_loss(
    out: Dict[str, torch.Tensor | List[torch.Tensor]],
    batch: Dict[str, torch.Tensor],
    type_weight: float = 1.0,
    checksum_weight: float = 0.5,
    teacher_out: Optional[Dict[str, torch.Tensor | List[torch.Tensor]]] = None,
    kd_alpha: float = 0.5,
    kd_temp: float = 3.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    btype = batch["barcode_type"]
    book_targets = batch["book_targets"]
    shelf_targets = batch["shelf_targets"]
    checksum = batch["checksum"]
    has_checksum = batch["has_checksum"]

    type_logits: torch.Tensor = out["type_logits"]  # type: ignore[assignment]
    book_logits: torch.Tensor = out["book_logits"]  # type: ignore[assignment]
    shelf_logits: List[torch.Tensor] = out["shelf_logits"]  # type: ignore[assignment]
    checksum_logits: torch.Tensor = out["checksum_logits"]  # type: ignore[assignment]

    loss_type = F.cross_entropy(type_logits, btype)

    book_mask = btype == TYPE_BOOK
    if book_mask.any():
        b_logits = book_logits[book_mask]   # (Nb, 7, 10)
        b_tgt = book_targets[book_mask]     # (Nb, 7)
        loss_book = F.cross_entropy(b_logits.reshape(-1, b_logits.shape[-1]), b_tgt.reshape(-1))
    else:
        loss_book = torch.zeros((), device=type_logits.device)

    shelf_mask = btype == TYPE_SHELF
    if shelf_mask.any():
        s_losses = [
            F.cross_entropy(shelf_logits[i][shelf_mask], shelf_targets[shelf_mask, i])
            for i in range(SHELF_NUM_SLOTS)
        ]
        loss_shelf = sum(s_losses) / SHELF_NUM_SLOTS
    else:
        loss_shelf = torch.zeros((), device=type_logits.device)

    if has_checksum.any():
        loss_cs = F.cross_entropy(checksum_logits[has_checksum], checksum[has_checksum])
    else:
        loss_cs = torch.zeros((), device=type_logits.device)

    hard_loss = type_weight * loss_type + loss_book + loss_shelf + checksum_weight * loss_cs

    if teacher_out is None:
        return hard_loss, {
            "total": float(hard_loss.detach()),
            "type": float(loss_type.detach()),
            "book": float(loss_book.detach()),
            "shelf": float(loss_shelf.detach()),
            "cs": float(loss_cs.detach()),
        }

    # Knowledge distillation loss on matching heads
    t_type: torch.Tensor = teacher_out["type_logits"]  # type: ignore[assignment]
    t_book: torch.Tensor = teacher_out["book_logits"]  # type: ignore[assignment]
    t_shelf: List[torch.Tensor] = teacher_out["shelf_logits"]  # type: ignore[assignment]
    t_cs: torch.Tensor = teacher_out["checksum_logits"]  # type: ignore[assignment]

    kd_loss = _kl_distill(type_logits, t_type, kd_temp)
    if book_mask.any():
        kd_book = sum(
            _kl_distill(book_logits[book_mask, i], t_book[book_mask, i], kd_temp)
            for i in range(BOOK_NUM_SLOTS)
        ) / BOOK_NUM_SLOTS
        kd_loss = kd_loss + kd_book
    if shelf_mask.any():
        kd_shelf = sum(
            _kl_distill(shelf_logits[i][shelf_mask], t_shelf[i][shelf_mask], kd_temp)
            for i in range(SHELF_NUM_SLOTS)
        ) / SHELF_NUM_SLOTS
        kd_loss = kd_loss + kd_shelf
    kd_loss = kd_loss + checksum_weight * _kl_distill(checksum_logits, t_cs, kd_temp)

    total = (1.0 - kd_alpha) * hard_loss + kd_alpha * kd_loss
    return total, {
        "total": float(total.detach()),
        "type": float(loss_type.detach()),
        "book": float(loss_book.detach()),
        "shelf": float(loss_shelf.detach()),
        "cs": float(loss_cs.detach()),
        "kd": float(kd_loss.detach()),
    }


@torch.no_grad()
def evaluate(
    model: DualCode128Decoder,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    run_smart_inference: bool = True,
) -> Dict[str, float]:
    model.eval()
    type_correct = 0
    total = 0

    book_total = 0
    book_raw_exact = 0
    book_si_exact = 0

    shelf_total = 0
    shelf_raw_exact = 0
    shelf_si_exact = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        btypes = batch["barcode_type"].numpy()
        texts = batch["text"]

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(images)

        t_np = out["type_logits"].float().cpu().numpy()
        b_np = out["book_logits"].float().cpu().numpy()
        s_np = [s.float().cpu().numpy() for s in out["shelf_logits"]]
        c_np = out["checksum_logits"].float().cpu().numpy()

        bs = images.shape[0]
        for i in range(bs):
            gt_type = int(btypes[i])
            gt_text = texts[i]
            pred_type = int(np.argmax(t_np[i]))
            if pred_type == gt_type:
                type_correct += 1
            total += 1

            s_i = [s[i] for s in s_np]
            if run_smart_inference:
                res = smart_decode_single(t_np[i], b_np[i], s_i, c_np[i], max_candidates=64)
                raw_text = res.raw_top1_text
                si_text = res.text
            else:
                res = smart_decode_single(t_np[i], b_np[i], s_i, c_np[i], top_k_per_slot=1, max_candidates=1)
                raw_text = res.raw_top1_text
                si_text = raw_text

            if gt_type == TYPE_BOOK:
                book_total += 1
                if pred_type == TYPE_BOOK and raw_text == gt_text:
                    book_raw_exact += 1
                if pred_type == TYPE_BOOK and si_text == gt_text:
                    book_si_exact += 1
            else:
                shelf_total += 1
                if pred_type == TYPE_SHELF and raw_text == gt_text:
                    shelf_raw_exact += 1
                if pred_type == TYPE_SHELF and si_text == gt_text:
                    shelf_si_exact += 1

    book_raw_acc = book_raw_exact / max(1, book_total)
    book_si_acc = book_si_exact / max(1, book_total)
    shelf_raw_acc = shelf_raw_exact / max(1, shelf_total)
    shelf_si_acc = shelf_si_exact / max(1, shelf_total)
    overall_si_acc = (book_si_exact + shelf_si_exact) / max(1, total)

    return {
        "type_acc": type_correct / max(1, total),
        "book_raw_acc": book_raw_acc,
        "book_si_acc": book_si_acc,
        "shelf_raw_acc": shelf_raw_acc,
        "shelf_si_acc": shelf_si_acc,
        "overall_si_acc": overall_si_acc,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Dual Code128 Blurry Barcode AI Decoder")
    p.add_argument("--backbone", type=str, default="resnet50", choices=["resnet50", "mobilenet_v2", "resnet18"])
    p.add_argument("--img-height", type=int, default=INPUT_HEIGHT)
    p.add_argument("--img-width", type=int, default=INPUT_WIDTH)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--samples-per-epoch", type=int, default=100_000)
    p.add_argument("--val-samples", type=int, default=2_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--book-ratio", type=float, default=0.7)
    p.add_argument("--severity", type=float, default=1.0)
    p.add_argument("--allow-180-flip", action="store_true")
    p.add_argument("--output-dir", type=str, default="checkpoints/resnet50")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--teacher-ckpt", type=str, default="")
    p.add_argument("--kd-alpha", type=float, default=0.5)
    p.add_argument("--kd-temp", type=float, default=3.0)
    p.add_argument("--real-csv", type=str, default="")
    p.add_argument("--real-mix-ratio", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        print(f"Using GPU: {torch.cuda.get_device_name(0)} | AMP dtype: {amp_dtype}")
    else:
        print("WARNING: CUDA not available, training on CPU.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Datasets
    synth_train = SyntheticDualCode128Dataset(
        num_samples=args.samples_per_epoch,
        img_height=args.img_height,
        img_width=args.img_width,
        book_ratio=args.book_ratio,
        severity=args.severity,
        allow_180_flip=args.allow_180_flip,
    )
    if args.real_csv:
        real_ds = RealBarcodeCSVDataset(args.real_csv, args.img_height, args.img_width, augment=True)
        train_ds = MixedBarcodeDataset(synth_train, real_ds, real_ratio=args.real_mix_ratio)
        print(f"Mixed training enabled: {len(real_ds)} real crops (mix ratio={args.real_mix_ratio})")
    else:
        train_ds = synth_train

    val_ds = SyntheticDualCode128Dataset(
        num_samples=args.val_samples,
        img_height=args.img_height,
        img_width=args.img_width,
        book_ratio=args.book_ratio,
        severity=args.severity,
        allow_180_flip=args.allow_180_flip,
        fixed_seed=999_999,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(0, min(2, args.num_workers)),
        pin_memory=(device.type == "cuda"),
    )

    # Model
    model = DualCode128Decoder(backbone=args.backbone).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"Resumed weights from {args.resume}")

    # Optional Teacher for Knowledge Distillation (ResNet50 -> MobileNetV2)
    teacher: Optional[DualCode128Decoder] = None
    if args.teacher_ckpt:
        t_ckpt = torch.load(args.teacher_ckpt, map_location=device, weights_only=False)
        teacher = DualCode128Decoder(backbone=t_ckpt["backbone"]).to(device)
        teacher.load_state_dict(t_ckpt["model_state"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"Loaded Teacher ({t_ckpt['backbone']}) from {args.teacher_ckpt} for Knowledge Distillation")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for batch in pbar:
            images = batch["image"].to(device, non_blocking=True)
            gpu_batch = {
                "barcode_type": batch["barcode_type"].to(device, non_blocking=True),
                "book_targets": batch["book_targets"].to(device, non_blocking=True),
                "shelf_targets": batch["shelf_targets"].to(device, non_blocking=True),
                "checksum": batch["checksum"].to(device, non_blocking=True),
                "has_checksum": batch["has_checksum"].to(device, non_blocking=True),
            }

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(images)
                teacher_out = None
                if teacher is not None:
                    with torch.no_grad():
                        teacher_out = teacher(images)
                loss, metrics = compute_multitask_loss(
                    out,
                    gpu_batch,
                    teacher_out=teacher_out,
                    kd_alpha=args.kd_alpha,
                    kd_temp=args.kd_temp,
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            running_loss += metrics["total"]
            steps += 1
            if steps % 20 == 0 or steps == 1:
                pbar.set_postfix(loss=f"{running_loss / steps:.3f}", lr=f"{optimizer.param_groups[0]['lr']:.1e}")

        scheduler.step()
        val_metrics = evaluate(model, val_loader, device, use_amp, amp_dtype, run_smart_inference=True)
        elapsed = time.time() - t0

        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] "
            f"loss={running_loss / max(1, steps):.4f} | "
            f"type={val_metrics['type_acc']*100:.2f}% | "
            f"book(raw/SI)={val_metrics['book_raw_acc']*100:.2f}%/{val_metrics['book_si_acc']*100:.2f}% | "
            f"shelf(raw/SI)={val_metrics['shelf_raw_acc']*100:.2f}%/{val_metrics['shelf_si_acc']*100:.2f}% | "
            f"overall_SI={val_metrics['overall_si_acc']*100:.2f}% | {elapsed:.1f}s"
        )

        ckpt_payload = {
            "epoch": epoch,
            "backbone": args.backbone,
            "img_height": args.img_height,
            "img_width": args.img_width,
            "model_state": model.state_dict(),
            "val_metrics": val_metrics,
        }
        torch.save(ckpt_payload, out_dir / "last.pt")
        if val_metrics["overall_si_acc"] > best_acc:
            best_acc = val_metrics["overall_si_acc"]
            torch.save(ckpt_payload, out_dir / "best.pt")

    print(f"Training complete. Best overall Smart Inference accuracy: {best_acc * 100:.2f}%")
    print(f"Best checkpoint saved to: {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
