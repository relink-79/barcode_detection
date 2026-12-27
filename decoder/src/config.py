"""Central configuration for the Dual Code128 Blurry Barcode AI Decoder."""

from dataclasses import dataclass, field
from typing import Tuple


# Input image dimensions (W x H).
# Rectangular aspect ratio preserves horizontal bar resolution for 1D Code128
# while using ~3x fewer pixels than KAIST's 285x285 square input.
INPUT_HEIGHT: int = 96
INPUT_WIDTH: int = 320

# Barcode type IDs
TYPE_BOOK: int = 0
TYPE_SHELF: int = 1
TYPE_NAMES: Tuple[str, str] = ("book", "shelf")

# Book barcode: fixed 7-digit numeric Code128 (e.g., "0395116")
BOOK_NUM_SLOTS: int = 7
BOOK_VOCAB: str = "0123456789"
BOOK_NUM_CLASSES: int = len(BOOK_VOCAB)

# Shelf location barcode: fixed 10-char format "{0}{1}-{2}-{3}-{4}-{5}"
# Example: "4F-1-A-5-f" -> 6 predicted character slots + 4 fixed hyphens.
SHELF_SLOT_VOCABS: Tuple[str, ...] = (
    "0123456789",                  # Slot 0: floor digit (e.g. '4')
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",  # Slot 1: floor suffix (e.g. 'F')
    "0123456789",                  # Slot 2: section/rack digit (e.g. '1')
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",  # Slot 3: zone uppercase (e.g. 'A')
    "0123456789",                  # Slot 4: tier/row digit (e.g. '5')
    "abcdefghijklmnopqrstuvwxyz",  # Slot 5: sub-section lowercase (e.g. 'f')
)
SHELF_NUM_SLOTS: int = len(SHELF_SLOT_VOCABS)
SHELF_SLOT_SIZES: Tuple[int, ...] = tuple(len(v) for v in SHELF_SLOT_VOCABS)

# Code128 Mod 103 checksum classes (0..102)
CODE128_CHECKSUM_CLASSES: int = 103


def format_shelf_slots(chars: Tuple[str, ...] | list[str]) -> str:
    """Reconstruct full 10-char shelf barcode string from 6 slot characters."""
    if len(chars) != SHELF_NUM_SLOTS:
        raise ValueError(f"Expected {SHELF_NUM_SLOTS} shelf slot chars, got {len(chars)}")
    return f"{chars[0]}{chars[1]}-{chars[2]}-{chars[3]}-{chars[4]}-{chars[5]}"


def parse_shelf_string(text: str) -> Tuple[str, ...]:
    """Parse a 10-char shelf barcode string like '4F-1-A-5-f' into 6 slot chars."""
    if len(text) != 10 or text[2] != "-" or text[4] != "-" or text[6] != "-" or text[8] != "-":
        raise ValueError(
            f"Shelf barcode '{text}' does not match fixed format 'XX-X-X-X-X' (e.g. '4F-1-A-5-f')"
        )
    slots = (text[0], text[1], text[3], text[5], text[7], text[9])
    for idx, (ch, vocab) in enumerate(zip(slots, SHELF_SLOT_VOCABS)):
        if ch not in vocab:
            raise ValueError(f"Character '{ch}' at shelf slot {idx} not in vocab '{vocab}'")
    return slots


def encode_book_label(text: str) -> list[int]:
    if len(text) != BOOK_NUM_SLOTS or not text.isdigit():
        raise ValueError(f"Book barcode '{text}' must be {BOOK_NUM_SLOTS} digits")
    return [BOOK_VOCAB.index(ch) for ch in text]


def encode_shelf_label(text: str) -> list[int]:
    slots = parse_shelf_string(text)
    return [vocab.index(ch) for ch, vocab in zip(slots, SHELF_SLOT_VOCABS)]


@dataclass
class TrainConfig:
    backbone: str = "resnet50"
    img_height: int = INPUT_HEIGHT
    img_width: int = INPUT_WIDTH
    batch_size: int = 128
    epochs: int = 30
    samples_per_epoch: int = 100_000
    val_samples: int = 4_000
    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 6
    book_ratio: float = 0.7  # 70% book barcodes, 30% shelf barcodes
    checksum_loss_weight: float = 0.5
    type_loss_weight: float = 1.0
    amp_dtype: str = "bfloat16"
    seed: int = 42
    output_dir: str = "checkpoints"
    # Knowledge distillation settings
    teacher_ckpt: str = ""
    kd_alpha: float = 0.5
    kd_temperature: float = 3.0
    # Optional real cropped dataset CSV for fine-tuning
    real_csv: str = ""
    real_mix_ratio: float = 0.25
