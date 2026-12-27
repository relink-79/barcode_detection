"""Variable-Width 2D CNN + Vertical Attention + 1D Dilated CNN + 2-Layer BiGRU for Blurry Code128 CTC.

Architecture (~3.9M params, ~7.5 MB FP16 TensorRT):
  - Stronger 2D CNN (~0.6M): handles tilt, glare, off-center crops, and distractor barcodes.
  - Vertical Attention Pooling (2D -> 1D): focuses on the barcode strip vertically.
  - 1D Multi-Scale Dilated Residual CNN (~1.0M): wide local receptive field for blurred bars.
  - 2-Layer Bidirectional GRU (~2.3M): global left-to-right & right-to-left sequence context
    for deconvolving heavy motion blur across adjacent Code128 symbols.
  - Outputs (B, T=W/4, 108) for 107 Code128 symbols + CTC Blank.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import NUM_CLASSES, WIDTH_DIVISOR
from .model import Conv2dBNAct, ResBlock1d, ResBlock2d, VerticalAttentionPool


class VariableWidthBiGRUCNN(nn.Module):
    """Variable-width 2D+1D CNN + 2-Layer BiGRU for heavy-blur Code128 CTC decoding."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        gru_hidden: int = 192,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.horizontal_stride = WIDTH_DIVISOR

        # Stage 1: 2D CNN (vertical stride 16, horizontal stride 4)
        self.stage2d = nn.Sequential(
            Conv2dBNAct(3, 32, kernel_size=3, stride=(2, 2), padding=1),     # H/2,  W/2
            Conv2dBNAct(32, 64, kernel_size=3, stride=(2, 2), padding=1),    # H/4,  W/4
            ResBlock2d(64),
            Conv2dBNAct(64, 128, kernel_size=3, stride=(2, 1), padding=1),   # H/8,  W/4
            ResBlock2d(128),
            Conv2dBNAct(128, 192, kernel_size=3, stride=(2, 1), padding=1),  # H/16, W/4
        )

        # Stage 2: Vertical Attention Collapse (2D -> 1D)
        self.vpool = VerticalAttentionPool(192)

        # Stage 3: 1D Residual + Multi-Scale Dilated CNN
        self.stage1d = nn.Sequential(
            ResBlock1d(192, 224, kernel_size=5, dilation=1, dropout=dropout * 0.5),
            ResBlock1d(224, 256, kernel_size=3, dilation=2, dropout=dropout),
            ResBlock1d(256, 256, kernel_size=3, dilation=4, dropout=dropout),
        )

        # Stage 4: 2-Layer Bidirectional GRU for full-barcode sequence context
        self.rnn = nn.GRU(
            input_size=256,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(gru_hidden * 2)

        # Stage 5: Symbol classifier head (107 Code128 symbols + CTC Blank)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(gru_hidden * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, 3, H, W) float tensor in [-1, 1], W variable (multiple of 4).
        Returns:
            logits: (B, T, num_classes) where T = W // 4.
        """
        feat2d = self.stage2d(x)         # (B, 192, H', W/4)
        feat1d = self.vpool(feat2d)      # (B, 192, W/4)
        seq = self.stage1d(feat1d)       # (B, 256, W/4)
        seq_t = seq.transpose(1, 2)      # (B, T, 256)
        rnn_out, _ = self.rnn(seq_t)     # (B, T, 2*gru_hidden)
        rnn_out = self.norm(rnn_out)
        return self.head(rnn_out)        # (B, T, 108)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
