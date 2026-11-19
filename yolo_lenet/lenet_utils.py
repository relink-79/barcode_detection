"""LENet loading, crop restoration, and matched linear-barcode decoding."""

from __future__ import annotations

import ast
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import zxingcpp

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "vendor/ADNet"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f"Image encoding failed: {path}")
    path.write_bytes(data.tobytes())


def load_model(weights, device):
    # Load the exact upstream classes without importing unrelated BasicSR training dependencies.
    # LayerNormFunction and LayerNorm2d are executed unchanged from the archived source.
    scope = {"torch": torch, "nn": torch.nn, "__name__": "official_lenet_experiment"}
    util_path = UPSTREAM / "basicsr/archs/arch_util.py"
    if not util_path.is_file():
        raise FileNotFoundError(
            f"LENet architecture source missing: {util_path}. "
            "Follow yolo_lenet/README.md to prepare the pinned ADNet source."
        )
    tree = ast.parse(util_path.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)
             and n.name in {"LayerNormFunction", "LayerNorm2d"}]
    assert len(nodes) == 2
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(util_path), "exec"), scope)
    arch_path = UPSTREAM / "basicsr/archs/LENet_arch.py"
    tree = ast.parse(arch_path.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(arch_path), "exec"), scope)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    state = checkpoint["params"]
    in_ch, base_ch = int(state["intro.weight"].shape[1]), int(state["intro.weight"].shape[0])
    model = scope["LENet"](in_ch=in_ch, base_ch=base_ch)
    model.load_state_dict(state, strict=True)
    model = model.eval().to(device)
    assert sum(p.numel() for p in model.parameters()) == 285675
    return model


@torch.inference_mode()
def restore(model, bgr, device):
    started = time.perf_counter()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().unsqueeze(0)
    tensor = tensor.to(device) / 255.0
    h, w = tensor.shape[-2:]
    pad_h, pad_w = (-h) % 8, (-w) % 8
    # Reflection padding requires each padding size to be smaller than its dimension.
    mode = "reflect" if h > pad_h and w > pad_w else "replicate"
    tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)
    if device.type == "cuda":
        torch.cuda.synchronize()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        output = model(tensor)
        end.record()
        torch.cuda.synchronize()
        forward_ms = float(begin.elapsed_time(end))
    else:
        tick = time.perf_counter()
        output = model(tensor)
        forward_ms = (time.perf_counter() - tick) * 1000
    assert torch.isfinite(output).all().item(), "Non-finite LENet output"
    output = output[:, :, :h, :w].clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    output = np.rint(output * 255).astype(np.uint8)
    output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    assert output.shape == bgr.shape
    return output, {"forward_ms": forward_ms, "restore_end_to_end_ms": (time.perf_counter() - started) * 1000}


def decode(image, native_shape):
    # Identical decoder variants/options for baseline and restored images. Enlargement is
    # relative to the native crop, not compounded when LENet itself receives an upscaled input.
    started = time.perf_counter()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    target = cv2.resize(gray, (native_shape[1] * 4, native_shape[0] * 4), interpolation=cv2.INTER_CUBIC)
    variants = [
        ("color", image, zxingcpp.Binarizer.LocalAverage),
        ("gray", gray, zxingcpp.Binarizer.LocalAverage),
        ("gray_4x", target, zxingcpp.Binarizer.LocalAverage),
        ("gray_4x_global", target, zxingcpp.Binarizer.GlobalHistogram),
        ("clahe_4x", cv2.createCLAHE(2.0, (8, 8)).apply(target), zxingcpp.Binarizer.LocalAverage),
        ("otsu_4x", cv2.threshold(target, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1], zxingcpp.Binarizer.LocalAverage),
        ("unsharp_4x", cv2.addWeighted(target, 1.6, cv2.GaussianBlur(target, (0, 0), 1), -0.6, 0), zxingcpp.Binarizer.LocalAverage),
    ]
    found = {}
    for name, candidate, binarizer in variants:
        codes = zxingcpp.read_barcodes(np.ascontiguousarray(candidate),
                                      formats=zxingcpp.BarcodeFormat.LinearCodes,
                                      try_rotate=True, try_downscale=True, try_invert=True,
                                      binarizer=binarizer, return_errors=False)
        for code in codes:
            if not code.valid or not code.text:
                continue
            key = (str(code.format), code.text)
            entry = found.setdefault(key, {"format": str(code.format), "text": code.text, "variants": []})
            entry["variants"].append(name)
    return list(found.values()), (time.perf_counter() - started) * 1000, len(variants)
