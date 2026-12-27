"""Shared-backbone Multi-Head CNN Decoder for 7-digit Book & Fixed-format Shelf Code128 Barcodes.

Architecture (adapted from KAIST 'Smart Inference for Multidigit CNN-based Barcode Decoding'):
- Shared CNN backbone: ResNet50 (Teacher), MobileNetV2 (Student for Jetson), or ResNet18.
- Horizontal Strip Pooling (1 x 8) instead of 1 x 1 global avg pool, preserving left-to-right
  spatial bar positions for 1D Code128 decoding.
- Output heads:
    * type_head: 2 classes (0 = book, 1 = shelf)
    * book_heads: 7 fixed heads x 10 digit classes ('0'..'9')
    * shelf_heads: 6 fixed heads matching 'XX-X-X-X-X' (e.g. '4F-1-A-5-f')
    * checksum_head: 103 classes (Code128 Mod 103 checksum symbol for Smart Inference)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2, resnet18, resnet50

from .config import (
    BOOK_NUM_CLASSES,
    BOOK_NUM_SLOTS,
    CODE128_CHECKSUM_CLASSES,
    SHELF_SLOT_SIZES,
)


def _build_backbone(name: str, pretrained: bool = False) -> Tuple[nn.Module, int]:
    """Return (feature_extractor_module, out_channels) before global pooling."""
    name = name.lower()
    if name == "resnet50":
        m = resnet50(weights="DEFAULT" if pretrained else None)
        features = nn.Sequential(
            m.conv1, m.bn1, m.relu, m.maxpool,
            m.layer1, m.layer2, m.layer3, m.layer4,
        )
        return features, 2048
    if name == "resnet18":
        m = resnet18(weights="DEFAULT" if pretrained else None)
        features = nn.Sequential(
            m.conv1, m.bn1, m.relu, m.maxpool,
            m.layer1, m.layer2, m.layer3, m.layer4,
        )
        return features, 512
    if name == "mobilenet_v2":
        m = mobilenet_v2(weights="DEFAULT" if pretrained else None)
        return m.features, 1280
    raise ValueError(f"Unsupported backbone '{name}'. Choose from: resnet50, resnet18, mobilenet_v2")


class HorizontalStripPool(nn.Module):
    """ONNX & TensorRT-friendly horizontal strip pooling (works for any input H x W)."""

    def __init__(self, strip_bins: int = 8) -> None:
        super().__init__()
        self.strip_bins = strip_bins

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Collapse vertical axis (1D barcode bars are vertically redundant)
        x = x.mean(dim=2, keepdim=True)
        # Resample horizontal axis to fixed strip_bins using ONNX/TRT-native bilinear resize
        x = F.interpolate(x, size=(1, self.strip_bins), mode="bilinear", align_corners=False)
        return x


class DualCode128Decoder(nn.Module):
    """Shared-backbone multi-head decoder for both 7-digit book & 10-char shelf Code128 barcodes."""

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = False,
        strip_bins: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.lower()
        self.strip_bins = strip_bins

        self.features, in_channels = _build_backbone(self.backbone_name, pretrained=pretrained)

        # Compact projection + horizontal strip pooling to preserve left-to-right bar order
        if self.backbone_name == "mobilenet_v2":
            proj_channels = 256
            embed_dim = 512
        elif self.backbone_name == "resnet18":
            proj_channels = 256
            embed_dim = 512
        else:
            proj_channels = 512
            embed_dim = 1024

        self.neck = nn.Sequential(
            nn.Conv2d(in_channels, proj_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(proj_channels),
            nn.ReLU(inplace=True),
            HorizontalStripPool(strip_bins=strip_bins),
            nn.Flatten(start_dim=1),
            nn.Linear(proj_channels * strip_bins, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )

        # Shared type classifier: 0 = book, 1 = shelf
        self.type_head = nn.Linear(embed_dim, 2)

        # Book barcode: 7 fixed digit heads (0..9)
        self.book_heads = nn.ModuleList([
            nn.Linear(embed_dim, BOOK_NUM_CLASSES) for _ in range(BOOK_NUM_SLOTS)
        ])

        # Shelf barcode: 6 fixed heads for "{0}{1}-{2}-{3}-{4}-{5}" (e.g. "4F-1-A-5-f")
        self.shelf_heads = nn.ModuleList([
            nn.Linear(embed_dim, num_cls) for num_cls in SHELF_SLOT_SIZES
        ])

        # Code128 Mod 103 checksum head (0..102) for Smart Inference verification
        self.checksum_head = nn.Linear(embed_dim, CODE128_CHECKSUM_CLASSES)

    def forward_dict(self, x: torch.Tensor) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        feat = self.features(x)
        emb = self.neck(feat)

        type_logits = self.type_head(emb)                                        # (B, 2)
        book_logits = torch.stack([h(emb) for h in self.book_heads], dim=1)      # (B, 7, 10)
        shelf_logits = [h(emb) for h in self.shelf_heads]                        # list of 6 x (B, V_i)
        checksum_logits = self.checksum_head(emb)                                # (B, 103)

        return {
            "type_logits": type_logits,
            "book_logits": book_logits,
            "shelf_logits": shelf_logits,
            "checksum_logits": checksum_logits,
        }

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        return self.forward_dict(x)


class OnnxExportWrapper(nn.Module):
    """Flat-tuple output wrapper for clean ONNX & TensorRT export on Jetson Orin Nano."""

    def __init__(self, model: DualCode128Decoder) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        out = self.model.forward_dict(x)
        shelf_logits: List[torch.Tensor] = out["shelf_logits"]  # type: ignore[assignment]
        return (
            out["type_logits"],      # type: ignore[return-value]
            out["book_logits"],
            *shelf_logits,
            out["checksum_logits"],
        )
