"""Configuration for the Variable-Width 2D+1D CNN + CTC Code128 Decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

# Fixed vertical height; horizontal width is variable (aspect-ratio preserving)
INPUT_HEIGHT: int = 64
MIN_WIDTH: int = 128
MAX_WIDTH: int = 512
WIDTH_DIVISOR: int = 4  # Total horizontal stride of the 2D CNN backbone

# CTC vocabulary:
#   0      -> CTC Blank
#   1..107 -> ISO/IEC 15417 Code128 symbols 0..106 (103=StartA, 104=StartB, 105=StartC, 106=STOP)
CTC_BLANK_IDX: int = 0
NUM_CODE128_SYMBOLS: int = 107
NUM_CLASSES: int = 1 + NUM_CODE128_SYMBOLS  # 108

# Known library shelf slot vocabularies (used for synthetic data generation bias)
SHELF_SLOT_VOCABS: Tuple[str, ...] = (
    "0123456789",                  # floor digit (e.g. '4')
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",  # floor suffix (e.g. 'F')
    "0123456789",                  # section digit (e.g. '1')
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",  # zone uppercase (e.g. 'A')
    "0123456789",                  # tier digit (e.g. '5')
    "abcdefghijklmnopqrstuvwxyz",  # sub-section lowercase (e.g. 'f')
)


@dataclass
class CTCTrainConfig:
    img_height: int = INPUT_HEIGHT
    min_width: int = MIN_WIDTH
    max_width: int = MAX_WIDTH
    batch_size: int = 128
    epochs: int = 40
    samples_per_epoch: int = 120_000
    val_samples: int = 3_000
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    num_workers: int = 6
    amp_dtype: str = "bfloat16"  # RTX 5060 Ti 16GB native BF16
    seed: int = 42
    output_dir: str = "checkpoints/ctc_cnn"
    # Synthetic mixture ratios: book (7-digit), shelf (4F-1-A-5-f), general Code128
    book_ratio: float = 0.50
    shelf_ratio: float = 0.35
    # Remaining 15% = variable-length general Code128 (4..14 chars) for full 107-symbol coverage
    # Optional real verified_dataset fine-tuning
    real_csv: str = ""
    real_mix_ratio: float = 0.15
    use_tight: bool = False
