#!/usr/bin/env python3
"""E15 15b G1 ROI gradient/threshold microbench on the planned 500 frames."""
import concurrent.futures
import json
import resource
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEO = "/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi"
OUT = ROOT / "results/e15/micro/G1.json"
N = 500
SEED = 20261801
PERIOD = 1 / 30
_TLS = threading.local()


def masks_base(g):
    gx = cv2.Sobel(g, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_16S, 0, 1, ksize=3)
    ax, ay = cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy)
    m0 = cv2.blur(cv2.subtract(ax, ay), (9, 9))
    m1 = cv2.blur(cv2.subtract(ay, ax), (9, 9))
    return [cv2.threshold(m, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1] for m in (m0, m1)]


def masks_opt(g):
    gx, gy = cv2.spatialGradient(g, ksize=3)
    ax, ay = cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy)
    both = cv2.blur(cv2.merge((cv2.subtract(ax, ay), cv2.subtract(ay, ax))), (9, 9))
    return [cv2.threshold(m, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1] for m in cv2.split(both)]


def masks_torch(g):
    import torch
    import torch.nn.functional as F

    if not hasattr(_TLS, "stream"):
        _TLS.stream = torch.cuda.Stream()
    with torch.cuda.stream(_TLS.stream):
        x = torch.from_numpy(g).to(device="cuda", dtype=torch.float32)[None, None]
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device="cuda", dtype=torch.float32)[None, None]
        ky = kx.transpose(2, 3)
        p = F.pad(x, (1, 1, 1, 1), mode="reflect")
        ax = F.conv2d(p, kx).abs().round().clamp_(0, 255)
        ay = F.conv2d(p, ky).abs().round().clamp_(0, 255)
        m0, m1 = (ax - ay).clamp_min_(0), (ay - ax).clamp_min_(0)
        z = torch.cat((m0, m1), dim=1)
        z = F.pad(z, (4, 4, 4, 4), mode="reflect")
        z = F.avg_pool2d(z, 9, stride=1).round().clamp_(0, 255).to(torch.uint8)[0]
        host = z.cpu().numpy()
    return [cv2.threshold(m, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1] for m in host]


def inputs():
    cap = cv2.VideoCapture(VIDEO)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ix = sorted(np.random.default_rng(SEED).choice(total, N, replace=False).tolist())
    want = set(ix)
    out = []
    for i in range(total):
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            out.append(cv2.resize(g, (960, 540), interpolation=cv2.INTER_AREA))
    cap.release()
    assert len(out) == N, f"expected {N} sample frames, got {len(out)}"
    return out


def cpu_seconds():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def run_one(name, fn, frames, workers=1, blank_cpu_ms=0.0):
    warm = min(5, len(frames))
    for g in frames[:warm]:
        fn(g)
    if name == "torch_cuda":
        import torch
        torch.cuda.synchronize()
    lat = [0.0] * len(frames)
    start_cpu = cpu_seconds()
    t0 = time.perf_counter() + 0.25

    def one(i):
        due = t0 + i * PERIOD
        wait = due - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        s = time.perf_counter()
        fn(frames[i])
        lat[i] = (time.perf_counter() - s) * 1000

    if workers == 1:
        for i in range(len(frames)):
            one(i)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(one, i) for i in range(len(frames))]
            for f in futures:
                f.result()
    if name == "torch_cuda":
        import torch
        torch.cuda.synchronize()
    elapsed_cpu = cpu_seconds() - start_cpu
    elapsed_wall = time.perf_counter() - t0
    net_cpu = max(0.0, elapsed_cpu - blank_cpu_ms * len(lat) / 1000)
    return dict(n=len(lat), workers=workers, cpu_s=elapsed_cpu, blank_cpu_ms_per_frame=blank_cpu_ms,
                net_cpu_ms_per_frame=net_cpu / len(lat) * 1000,
                p95_ms=float(np.percentile(lat, 95)), p99_ms=float(np.percentile(lat, 99)), wall_s=elapsed_wall)


def main():
    cv2.setNumThreads(2)
    frames = inputs()
    base = [masks_base(g) for g in frames]
    opt0 = [masks_opt(g) for g in frames]
    equal_opt = all(np.array_equal(a, b) for x, y in zip(base, opt0) for a, b in zip(x, y))
    result = {"frames": N, "seed": SEED, "shape": list(frames[0].shape), "opencv_threads": 2,
              "cpu_base": {}, "cpu_opt": {}, "torch_cuda": {}}
    blanks = {str(n): run_one("blank", lambda _g: None, frames, workers=n) for n in (1, 3)}
    result["blank_loop"] = blanks
    result["cpu_base"]["mask_equal_500"] = True
    result["cpu_base"]["1"] = run_one("cpu_base", masks_base, frames, blank_cpu_ms=blanks["1"]["net_cpu_ms_per_frame"])
    result["cpu_base"]["3"] = run_one("cpu_base", masks_base, frames, workers=3, blank_cpu_ms=blanks["3"]["net_cpu_ms_per_frame"])
    result["cpu_opt"]["mask_equal_500"] = equal_opt
    if equal_opt:
        result["cpu_opt"]["1"] = run_one("cpu_opt", masks_opt, frames, blank_cpu_ms=blanks["1"]["net_cpu_ms_per_frame"])
        result["cpu_opt"]["3"] = run_one("cpu_opt", masks_opt, frames, workers=3, blank_cpu_ms=blanks["3"]["net_cpu_ms_per_frame"])
    try:
        import torch
        assert torch.cuda.is_available()
        masks_torch(frames[0])
        torch.cuda.synchronize()
        gpu_masks = [masks_torch(g) for g in frames]
        gpu_equal = all(np.array_equal(a, b) for x, y in zip(base, gpu_masks) for a, b in zip(x, y))
        result["torch_cuda"]["mask_equal_500"] = gpu_equal
        if gpu_equal:
            result["torch_cuda"]["1"] = run_one("torch_cuda", masks_torch, frames, blank_cpu_ms=blanks["1"]["net_cpu_ms_per_frame"])
            result["torch_cuda"]["3"] = run_one("torch_cuda", masks_torch, frames, workers=3, blank_cpu_ms=blanks["3"]["net_cpu_ms_per_frame"])
    except Exception as e:
        result["torch_cuda"]["error"] = f"{type(e).__name__}: {e}"
    if equal_opt:
        result["cpu_opt"]["passes_perf_gate"] = all(result["cpu_opt"][n]["net_cpu_ms_per_frame"] <= result["cpu_base"][n]["net_cpu_ms_per_frame"] / 2 and result["cpu_opt"][n]["p95_ms"] <= result["cpu_base"][n]["p95_ms"] for n in ("1", "3"))
    if result["torch_cuda"].get("mask_equal_500"):
        result["torch_cuda"]["passes_perf_gate"] = all(result["torch_cuda"][n]["net_cpu_ms_per_frame"] <= result["cpu_base"][n]["net_cpu_ms_per_frame"] / 2 and result["torch_cuda"][n]["p95_ms"] <= result["cpu_base"][n]["p95_ms"] for n in ("1", "3"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
