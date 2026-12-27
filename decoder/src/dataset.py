"""PyTorch datasets for infinite synthetic Code128 generation and optional real shelf fine-tuning."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import apply_barcode_augmentations
from .code128 import EncodingMode, encode_code128_symbols, render_code128_image
from .config import (
    BOOK_NUM_SLOTS,
    BOOK_VOCAB,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    SHELF_NUM_SLOTS,
    SHELF_SLOT_VOCABS,
    TYPE_BOOK,
    TYPE_SHELF,
    encode_book_label,
    encode_shelf_label,
    format_shelf_slots,
)


def _image_to_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """Convert HxWx3 uint8 image to normalized float32 tensor (3, H, W) in [-1, 1]."""
    arr = img_uint8.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


class SyntheticDualCode128Dataset(Dataset):
    """On-the-fly synthetic Code128 dataset generating both 7-digit book & 10-char shelf barcodes."""

    def __init__(
        self,
        num_samples: int = 100_000,
        img_height: int = INPUT_HEIGHT,
        img_width: int = INPUT_WIDTH,
        book_ratio: float = 0.7,
        severity: float = 1.0,
        allow_180_flip: bool = False,
        fixed_seed: Optional[int] = None,
    ) -> None:
        self.num_samples = num_samples
        self.img_height = img_height
        self.img_width = img_width
        self.book_ratio = book_ratio
        self.severity = severity
        self.allow_180_flip = allow_180_flip
        self.fixed_seed = fixed_seed

    def __len__(self) -> int:
        return self.num_samples

    def _get_rng(self, idx: int) -> np.random.Generator:
        if self.fixed_seed is not None:
            return np.random.default_rng(self.fixed_seed + idx)
        # Entropy-seeded per-sample RNG safe across Windows multiprocessing workers
        return np.random.default_rng()

    def _sample_book_text(self, rng: np.random.Generator) -> Tuple[str, List[int]]:
        # Library book registration numbers often start with '0' (e.g. 0395116, 0643217)
        # Mix realistic leading-zero bias (35%) with uniform random 7-digit numbers (65%)
        if rng.random() < 0.35:
            digits = [0] + rng.integers(0, 10, size=BOOK_NUM_SLOTS - 1).tolist()
        else:
            digits = rng.integers(0, 10, size=BOOK_NUM_SLOTS).tolist()
        text = "".join(BOOK_VOCAB[d] for d in digits)
        return text, digits

    def _sample_shelf_text(self, rng: np.random.Generator) -> Tuple[str, List[int]]:
        indices: List[int] = []
        chars: List[str] = []
        for slot_idx, vocab in enumerate(SHELF_SLOT_VOCABS):
            if slot_idx == 1 and rng.random() < 0.75:
                # Bias slot 1 toward 'F' (floor) while still training all A-Z
                idx = vocab.index("F")
            else:
                idx = int(rng.integers(0, len(vocab)))
            indices.append(idx)
            chars.append(vocab[idx])
        return format_shelf_slots(chars), indices

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = self._get_rng(idx)
        is_book = rng.random() < self.book_ratio

        if is_book:
            barcode_type = TYPE_BOOK
            text, book_targets = self._sample_book_text(rng)
            shelf_targets = [0] * SHELF_NUM_SLOTS
            # Train on both Code128B and Code128C+B encodings so printer subset doesn't matter
            mode: EncodingMode = str(rng.choice(["B", "C_B", "B_C"], p=[0.45, 0.45, 0.10]))  # type: ignore[assignment]
        else:
            barcode_type = TYPE_SHELF
            text, shelf_targets = self._sample_shelf_text(rng)
            book_targets = [0] * BOOK_NUM_SLOTS
            mode = "B"

        module_width = int(rng.integers(2, 5))
        bar_height = int(rng.integers(55, 115))
        quiet_zone = int(rng.integers(4, 14))
        top_pad = int(rng.integers(2, 16))
        bottom_pad = int(rng.integers(2, 16))

        clean_gray, checksum = render_code128_image(
            text=text,
            mode=mode,
            module_width=module_width,
            bar_height=bar_height,
            quiet_zone_modules=quiet_zone,
            top_pad=top_pad,
            bottom_pad=bottom_pad,
        )

        aug_img = apply_barcode_augmentations(
            clean_gray,
            rng=rng,
            out_height=self.img_height,
            out_width=self.img_width,
            allow_180_flip=self.allow_180_flip,
            severity=self.severity,
        )

        return {
            "image": _image_to_tensor(aug_img),
            "barcode_type": torch.tensor(barcode_type, dtype=torch.long),
            "book_targets": torch.tensor(book_targets, dtype=torch.long),
            "shelf_targets": torch.tensor(shelf_targets, dtype=torch.long),
            "checksum": torch.tensor(checksum, dtype=torch.long),
            "has_checksum": torch.tensor(1, dtype=torch.bool),
            "text": text,
        }


class RealBarcodeCSVDataset(Dataset):
    """Dataset for fine-tuning on real YOLO-cropped library barcode images.

    Expected CSV header:
        image_path,barcode_type,label[,encoding_mode]
    Example rows:
        crops/img001.jpg,book,0395116,B
        crops/img002.jpg,shelf,4F-1-A-5-f,B
    If encoding_mode is omitted or 'unknown', checksum loss is masked out for that real sample.
    """

    def __init__(
        self,
        csv_path: str | Path,
        img_height: int = INPUT_HEIGHT,
        img_width: int = INPUT_WIDTH,
        augment: bool = True,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.img_height = img_height
        self.img_width = img_width
        self.augment = augment
        self.rows: List[Tuple[Path, int, str, str]] = []

        base_dir = self.csv_path.parent
        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_p = Path(row["image_path"])
                if not img_p.is_absolute():
                    img_p = base_dir / img_p
                btype_str = row["barcode_type"].strip().lower()
                btype = TYPE_BOOK if btype_str == "book" else TYPE_SHELF
                label = row["label"].strip()
                mode = (row.get("encoding_mode") or "unknown").strip()
                self.rows.append((img_p, btype, label, mode))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, btype, label, mode = self.rows[idx]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read barcode crop: {img_path}")
        img = cv2.resize(img, (self.img_width, self.img_height), interpolation=cv2.INTER_LINEAR)

        if self.augment:
            rng = np.random.default_rng()
            # Mild photometric & blur jitter for real crops
            contrast = float(rng.uniform(0.85, 1.15))
            brightness = float(rng.uniform(-15.0, 15.0))
            img = np.clip((img.astype(np.float32) - 127.5) * contrast + 127.5 + brightness, 0, 255).astype(np.uint8)
            if rng.random() < 0.3:
                img = cv2.GaussianBlur(img, (3, 3), sigmaX=float(rng.uniform(0.3, 1.0)))

        if btype == TYPE_BOOK:
            book_targets = encode_book_label(label)
            shelf_targets = [0] * SHELF_NUM_SLOTS
        else:
            book_targets = [0] * BOOK_NUM_SLOTS
            shelf_targets = encode_shelf_label(label)

        has_checksum = mode in ("B", "C_B", "B_C", "auto")
        if has_checksum:
            _, checksum = encode_code128_symbols(label, mode=mode)  # type: ignore[arg-type]
        else:
            checksum = 0

        return {
            "image": _image_to_tensor(img),
            "barcode_type": torch.tensor(btype, dtype=torch.long),
            "book_targets": torch.tensor(book_targets, dtype=torch.long),
            "shelf_targets": torch.tensor(shelf_targets, dtype=torch.long),
            "checksum": torch.tensor(checksum, dtype=torch.long),
            "has_checksum": torch.tensor(has_checksum, dtype=torch.bool),
            "text": label,
        }


class MixedBarcodeDataset(Dataset):
    """Mixes synthetic Code128 data with real cropped library data (KAIST Stage-2 style)."""

    def __init__(
        self,
        synthetic_ds: SyntheticDualCode128Dataset,
        real_ds: RealBarcodeCSVDataset,
        real_ratio: float = 0.25,
    ) -> None:
        self.synthetic_ds = synthetic_ds
        self.real_ds = real_ds
        self.real_ratio = real_ratio

    def __len__(self) -> int:
        return len(self.synthetic_ds)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = np.random.default_rng()
        if len(self.real_ds) > 0 and rng.random() < self.real_ratio:
            r_idx = int(rng.integers(0, len(self.real_ds)))
            return self.real_ds[r_idx]
        return self.synthetic_ds[idx]
