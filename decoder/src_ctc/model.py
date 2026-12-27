"""Lightweight Variable-Width 2D+1D CNN + Vertical Attention Pooling for Code128 CTC Decoding.

Architecture (~1.6M params, ~3.2MB FP16, Jetson Orin Nano TensorRT friendly):
  Input: (B, 3, H=64, W=variable, multiple of 4)
  1. Compact 2D CNN (~0.26M):
     Handles tilt, perspective, glare, call-number text, and distractor barcodes.
     Vertical downsampling = 16x (64 -> 4), Horizontal downsampling = 4x (W -> W/4).
  2. Vertical Attention Pooling (2D -> 1D):
     Learns per-column softmax weights over the remaining vertical axis so off-center
     barcodes (25~35% height) are isolated from surrounding text/shelf/distractors.
  3. 1D Residual CNN + Multi-Scale Dilated 1D CNN (~1.3M):
     Dilations (1, 2, 4, 8) give >160px horizontal receptive field in input space,
     spanning full 11-module Code128 symbols and neighboring context under heavy blur.
  4. Symbol Classifier Head (~0.02M):
     Outputs (B, T=W/4, 108) logits for 107 Code128 symbols + CTC Blank.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NUM_CLASSES, WIDTH_DIVISOR


class Conv2dBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResBlock2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + x)


class VerticalAttentionPool(nn.Module):
    """Collapses vertical axis (H') using learned per-column attention weights (ONNX/TRT native)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels // 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 4, 1, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H', W')
        weights = F.softmax(self.attn(x), dim=2)  # (B, 1, H', W')
        return (x * weights).sum(dim=2)           # (B, C, W')


class ResBlock1d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, padding=pad, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class VariableWidthBarcodeCNN(nn.Module):
    """Fully-convolutional variable-width 2D+1D CNN for Code128 CTC symbol prediction."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.horizontal_stride = WIDTH_DIVISOR

        # Stage 1: Compact 2D CNN (vertical stride 16, horizontal stride 4)
        self.stage2d = nn.Sequential(
            Conv2dBNAct(3, 32, kernel_size=3, stride=(2, 2), padding=1),    # H/2,  W/2
            Conv2dBNAct(32, 64, kernel_size=3, stride=(2, 2), padding=1),   # H/4,  W/4
            ResBlock2d(64),
            Conv2dBNAct(64, 96, kernel_size=3, stride=(2, 1), padding=1),   # H/8,  W/4
            Conv2dBNAct(96, 128, kernel_size=3, stride=(2, 1), padding=1),  # H/16, W/4
        )

        # Stage 2: Vertical Attention Collapse (2D -> 1D)
        self.vpool = VerticalAttentionPool(128)

        # Stage 3: 1D Residual + Multi-Scale Dilated CNN
        self.stage1d = nn.Sequential(
            ResBlock1d(128, 160, kernel_size=5, dilation=1, dropout=dropout * 0.5),
            ResBlock1d(160, 192, kernel_size=3, dilation=1, dropout=dropout * 0.5),
            ResBlock1d(192, 192, kernel_size=3, dilation=1, dropout=dropout),
            ResBlock1d(192, 192, kernel_size=3, dilation=2, dropout=dropout),
            ResBlock1d(192, 192, kernel_size=3, dilation=4, dropout=dropout),
            ResBlock1d(192, 192, kernel_size=3, dilation=8, dropout=dropout),
        )

        # Stage 4: Per-timestep Code128 symbol classifier (107 symbols + CTC Blank)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Conv1d(192, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, 3, H, W) float tensor in [-1, 1], W variable (multiple of 4).
        Returns:
            logits: (B, T, num_classes) where T = W // 4.
        """
        feat2d = self.stage2d(x)       # (B, 128, H', W/4)
        feat1d = self.vpool(feat2d)    # (B, 128, W/4)
        seq = self.stage1d(feat1d)     # (B, 192, W/4)
        logits = self.head(seq)        # (B, 108, W/4)
        return logits.transpose(1, 2)  # (B, T, 108)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
