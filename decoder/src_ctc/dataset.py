"""Variable-width PyTorch Datasets and CTC Collate function for Code128 decoding."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import apply_realistic_library_augmentations
from .code128_codec import (
    EncodingMode,
    encode_code128_symbols,
    render_code128_image,
    symbols_to_ctc_targets,
)
from .config import (
    INPUT_HEIGHT,
    MAX_WIDTH,
    MIN_WIDTH,
    SHELF_SLOT_VOCABS,
    WIDTH_DIVISOR,
)
from .ctc_decoder import prepare_barcode_crop

# Known multi-barcode label-mismatch sample IDs in verified_dataset/labels.csv
# (e.g. #16 has a shelf sticker in the center while a tiny corner book barcode was read by ZXing)
DEFAULT_EXCLUDED_VERIFIED_IDS: Set[int] = {16}

_GENERAL_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_./"


def _image_to_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """Convert HxWx3 uint8 BGR image to normalized float32 tensor (3, H, W) in [-1, 1]."""
    arr = img_uint8.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


class SyntheticCode128CTCDataset(Dataset):
    """On-the-fly synthetic variable-width Code128 CTC dataset.

    Generates:
      - book_ratio: 7-digit library book barcodes (Code128B, C_B, B_C)
      - shelf_ratio: 10-char shelf location barcodes like '4F-1-A-5-f' (Code128B)
      - remaining: general variable-length Code128 (4..14 chars) so all 107 symbols are learned
    """

    def __init__(
        self,
        num_samples: int = 120_000,
        img_height: int = INPUT_HEIGHT,
        min_width: int = MIN_WIDTH,
        max_width: int = MAX_WIDTH,
        book_ratio: float = 0.50,
        shelf_ratio: float = 0.35,
        severity: float = 1.0,
        allow_180_flip: bool = False,
        heavy_blur: bool = False,
        fixed_seed: Optional[int] = None,
    ) -> None:
        self.num_samples = num_samples
        self.img_height = img_height
        self.min_width = min_width
        self.max_width = max_width
        self.book_ratio = book_ratio
        self.shelf_ratio = shelf_ratio
        self.severity = severity
        self.allow_180_flip = allow_180_flip
        self.heavy_blur = heavy_blur
        self.fixed_seed = fixed_seed

    def __len__(self) -> int:
        return self.num_samples

    def _get_rng(self, idx: int) -> np.random.Generator:
        if self.fixed_seed is not None:
            return np.random.default_rng(self.fixed_seed + idx)
        return np.random.default_rng()

    def _sample_text_and_mode(self, rng: np.random.Generator) -> Tuple[str, EncodingMode, bool]:
        roll = rng.random()
        if roll < self.book_ratio:
            if rng.random() < 0.40:
                digits = [0] + rng.integers(0, 10, size=6).tolist()
            else:
                digits = rng.integers(0, 10, size=7).tolist()
            text = "".join(str(d) for d in digits)
            mode: EncodingMode = str(rng.choice(["C_B", "B", "B_C"], p=[0.50, 0.40, 0.10]))  # type: ignore[assignment]
            return text, mode, False

        if roll < self.book_ratio + self.shelf_ratio:
            chars: List[str] = []
            for slot_idx, vocab in enumerate(SHELF_SLOT_VOCABS):
                if slot_idx == 1 and rng.random() < 0.75:
                    chars.append("F")
                elif slot_idx == 5 and rng.random() < 0.65:
                    chars.append("f")
                else:
                    chars.append(vocab[int(rng.integers(0, len(vocab)))])
            text = f"{chars[0]}{chars[1]}-{chars[2]}-{chars[3]}-{chars[4]}-{chars[5]}"
            return text, "B", True

        # General variable-length Code128 (numeric or alphanumeric)
        length = int(rng.integers(4, 15))
        if rng.random() < 0.45:
            text = "".join(str(int(d)) for d in rng.integers(0, 10, size=length))
            mode = str(rng.choice(["C_B", "B"], p=[0.6, 0.4]))  # type: ignore[assignment]
        else:
            idx = rng.integers(0, len(_GENERAL_CHARS), size=length)
            text = "".join(_GENERAL_CHARS[int(i)] for i in idx)
            mode = "B"
        return text, mode, False

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = self._get_rng(idx)
        text, mode, is_shelf = self._sample_text_and_mode(rng)

        module_width = int(rng.integers(2, 5))
        bar_height = int(rng.integers(45, 100))
        # 30% tight/near-zero quiet zone (like errorcase/191924, 192033, 192055)
        if rng.random() < 0.30:
            quiet_zone = int(rng.integers(0, 4))
        else:
            quiet_zone = int(rng.integers(4, 12))

        clean_gray, symbols, _ = render_code128_image(
            text=text,
            mode=mode,
            module_width=module_width,
            bar_height=bar_height,
            quiet_zone_modules=quiet_zone,
            top_pad=int(rng.integers(2, 10)),
            bottom_pad=int(rng.integers(2, 10)),
        )

        aug_img = apply_realistic_library_augmentations(
            clean_gray,
            rng=rng,
            target_height=self.img_height,
            min_width=self.min_width,
            max_width=self.max_width,
            width_divisor=WIDTH_DIVISOR,
            allow_180_flip=self.allow_180_flip,
            severity=self.severity,
            is_shelf=is_shelf,
            heavy_blur=self.heavy_blur,
        )

        targets = symbols_to_ctc_targets(symbols)
        return {
            "image": _image_to_tensor(aug_img),
            "targets": torch.tensor(targets, dtype=torch.long),
            "width": aug_img.shape[1],
            "text": text,
        }


class VerifiedRealCTCDataset(Dataset):
    """Loads verified_dataset CSV with automatic vertical->horizontal rotation & rot180 alignment."""

    def __init__(
        self,
        csv_path: str | Path,
        img_height: int = INPUT_HEIGHT,
        min_width: int = MIN_WIDTH,
        max_width: int = MAX_WIDTH,
        use_tight: bool = False,
        augment: bool = True,
        book_encoding_mode: EncodingMode = "auto",
        exclude_ids: Optional[Set[int]] = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.img_height = img_height
        self.min_width = min_width
        self.max_width = max_width
        self.use_tight = use_tight
        self.augment = augment
        self.book_encoding_mode = book_encoding_mode
        excluded = DEFAULT_EXCLUDED_VERIFIED_IDS if exclude_ids is None else exclude_ids

        # Each entry: (raw_path, tight_path_or_none, label, ltype, rot180, mode)
        self.rows: List[Tuple[Path, Optional[Path], str, str, bool, EncodingMode]] = []
        base_dir = self.csv_path.parent
        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row_id = int(row["id"]) if "id" in row and row["id"].isdigit() else -1
                if row_id in excluded:
                    continue
                raw_col = "filename" if "filename" in row else "image_path"
                raw_p = Path(row[raw_col])
                if not raw_p.is_absolute():
                    raw_p = base_dir / raw_p
                tight_p: Optional[Path] = None
                if "tight_filename" in row and row["tight_filename"]:
                    tp = Path(row["tight_filename"])
                    tight_p = tp if tp.is_absolute() else (base_dir / tp)
                    if not tight_p.exists():
                        tight_p = None

                label = row["label"].strip()
                ltype = (row.get("label_type") or row.get("barcode_type") or "").strip().lower()
                if "rot180" in row and row["rot180"].strip() != "":
                    rot180 = bool(int(row["rot180"]))
                else:
                    rot180 = (ltype == "shelf")
                mode_str = (row.get("encoding_mode") or "").strip()
                if mode_str in ("B", "C_B", "B_C", "auto"):
                    mode: EncodingMode = mode_str  # type: ignore[assignment]
                else:
                    mode = self.book_encoding_mode if (ltype == "book" or label.isdigit()) else "B"

                if raw_p.exists() and label:
                    self.rows.append((raw_p, tight_p, label, ltype, rot180, mode))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        raw_p, tight_p, label, ltype, rot180, mode = self.rows[idx]
        rng = np.random.default_rng()

        # When augmenting, mix 70% wide raw YOLO crops + 30% tight crops for strong generalization
        if self.use_tight and tight_p is not None:
            img_path = tight_p
        elif self.augment and tight_p is not None and rng.random() < 0.30:
            img_path = tight_p
        else:
            img_path = raw_p

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")

        # Auto-rotate vertical crops (h > w) and align upright orientation for CTC
        if img.shape[0] > img.shape[1]:
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if rot180:
            img = cv2.rotate(img, cv2.ROTATE_180)

        if self.augment:
            h, w = img.shape[:2]
            # Random tilt (mostly ±6°, occasionally ±14° for slanted shelf barcodes)
            if rng.random() < 0.70:
                max_ang = 14.0 if rng.random() < 0.30 else 6.0
                angle = float(rng.uniform(-max_ang, max_ang))
                rot_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, float(rng.uniform(0.94, 1.06)))
                img = cv2.warpAffine(img, rot_m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            # Occasional vertical edge clipping (simulating tight YOLO boxes)
            if h >= 28 and rng.random() < 0.20:
                clip = int(h * float(rng.uniform(0.05, 0.14)))
                img = img[clip:, :] if rng.random() < 0.5 else img[: h - clip, :]
                h, w = img.shape[:2]
            # Mild horizontal scale jitter
            if rng.random() < 0.65:
                new_w = max(32, int(round(w * float(rng.uniform(0.85, 1.18)))))
                img = cv2.resize(img, (new_w, h), interpolation=cv2.INTER_LINEAR)

        img = prepare_barcode_crop(
            img,
            target_height=self.img_height,
            min_width=self.min_width,
            max_width=self.max_width,
            width_divisor=WIDTH_DIVISOR,
            auto_rotate_vertical=False,
        )

        if self.augment:
            contrast = float(rng.uniform(0.65, 1.25))
            brightness = float(rng.uniform(-28.0, 28.0))
            img_f = np.clip((img.astype(np.float32) - 127.5) * contrast + 127.5 + brightness, 0, 255)
            if rng.random() < 0.40:
                img_f += rng.normal(0.0, float(rng.uniform(1.5, 8.0)), size=img_f.shape).astype(np.float32)
            img = np.clip(img_f, 0, 255).astype(np.uint8)
            # Defocus / motion blur on real crops so CNN learns real-texture blur recovery
            blur_p = rng.random()
            if blur_p < 0.35:
                k = int(rng.choice([3, 5, 7]))
                sigma = float(rng.uniform(0.4, 2.0))
                img = cv2.GaussianBlur(img, (k, k), sigmaX=sigma)
            elif blur_p < 0.55:
                length = int(rng.choice([3, 5, 7, 9]))
                ang = float(rng.uniform(-25.0, 25.0))
                kern = np.zeros((length, length), dtype=np.float32)
                kern[length // 2, :] = 1.0
                rm = cv2.getRotationMatrix2D((length / 2.0 - 0.5, length / 2.0 - 0.5), ang, 1.0)
                kern = cv2.warpAffine(kern, rm, (length, length))
                s = kern.sum()
                if s > 0:
                    kern /= s
                img = cv2.filter2D(img, -1, kern)

        symbols, _ = encode_code128_symbols(label, mode=mode)
        targets = symbols_to_ctc_targets(symbols)

        return {
            "image": _image_to_tensor(img),
            "targets": torch.tensor(targets, dtype=torch.long),
            "width": img.shape[1],
            "text": label,
        }


class MixedCTCDataset(Dataset):
    """Mixes infinite synthetic Code128 data with oversampled verified real crops."""

    def __init__(
        self,
        synthetic_ds: SyntheticCode128CTCDataset,
        real_ds: VerifiedRealCTCDataset,
        real_ratio: float = 0.15,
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


def ctc_collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pad variable-width images in a batch to max_w (multiple of WIDTH_DIVISOR) for CTCLoss."""
    max_w = max(int(item["width"]) for item in batch)
    max_w = ((max_w + WIDTH_DIVISOR - 1) // WIDTH_DIVISOR) * WIDTH_DIVISOR
    c, h = batch[0]["image"].shape[0], batch[0]["image"].shape[1]

    images = torch.zeros((len(batch), c, h, max_w), dtype=torch.float32)
    input_lengths = torch.empty((len(batch),), dtype=torch.long)
    target_chunks: List[torch.Tensor] = []
    target_lengths = torch.empty((len(batch),), dtype=torch.long)
    texts: List[str] = []

    for i, item in enumerate(batch):
        img = item["image"]
        w = img.shape[2]
        images[i, :, :, :w] = img
        # Pad remaining right side with neutral edge value to avoid sharp artificial black bar
        if w < max_w:
            images[i, :, :, w:] = img[:, :, w - 1 : w]
        input_lengths[i] = w // WIDTH_DIVISOR
        t = item["targets"]
        target_chunks.append(t)
        target_lengths[i] = len(t)
        texts.append(item["text"])

    return {
        "images": images,
        "input_lengths": input_lengths,
        "targets": torch.cat(target_chunks, dim=0),
        "target_lengths": target_lengths,
        "texts": texts,
    }
