#!/usr/bin/env python3
"""E15 G3: 4,337-frame CPU vs torch FFT phase-correlation microbench."""
import argparse
import json
import resource
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEO = "/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi"
N = 4337
PERIOD = 1 / 30
WIN = cv2.createHanningWindow((480, 270), cv2.CV_32F)
OUT = ROOT / "results/e15/micro"


def gray_cpu(frame):
    return cv2.cvtColor(cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)


def phase_cpu(prev, curr):
    (dx, dy), resp = cv2.phaseCorrelate(prev, curr, WIN)
    return float(dx), float(dy), float(resp)


class Gpu:
    def __init__(self):
        import torch
        import torch.nn.functional as F
        self.torch, self.F = torch, F
        self.win = torch.from_numpy(WIN).cuda()
        self.local = __import__("threading").local()

    def gray(self, frame):
        t, F = self.torch, self.F
        if not hasattr(self.local, "stream"):
            self.local.stream = t.cuda.Stream()
        with t.cuda.stream(self.local.stream):
            bgr = t.from_numpy(frame).to(device="cuda", dtype=t.float32).permute(2, 0, 1)[None]
            small = F.interpolate(bgr, size=(270, 480), mode="area").round().clamp_(0, 255)
            g = (small[:, 0] * 0.114 + small[:, 1] * 0.587 + small[:, 2] * 0.299).round().clamp_(0, 255)[0]
        return g

    def phase(self, prev, curr):
        t = self.torch
        if not hasattr(self.local, "stream"):
            self.local.stream = t.cuda.Stream()
        stream = self.local.stream
        with t.cuda.stream(stream):
            a = t.fft.fft2(prev * self.win)
            b = t.fft.fft2(curr * self.win)
            cross = b * a.conj()
            mag = cross.abs()
            cross = t.where(mag > 1e-12, cross / mag.clamp_min(1e-12), 0)
            corr = t.fft.ifft2(cross).real
            corr = t.roll(corr, shifts=(135, 240), dims=(0, 1))
            peak = int(t.argmax(corr).item())
            py, px = divmod(peak, 480)
            ys = (t.arange(py - 2, py + 3, device="cuda") % 270).long()
            xs = (t.arange(px - 2, px + 3, device="cuda") % 480).long()
            w = corr[ys[:, None], xs[None, :]]
            denom = w.sum()
            cx = (w.sum(0) * t.arange(px - 2, px + 3, device="cuda")).sum() / denom
            cy = (w.sum(1) * t.arange(py - 2, py + 3, device="cuda")).sum() / denom
            dx, dy = cx - 240.0, cy - 135.0
            resp = denom
            out = t.stack((dx, dy, resp)).cpu().numpy()
        return tuple(float(x) for x in out)


def proc_cpu_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def run(mode):
    cv2.setNumThreads(2)
    gpu = Gpu() if mode == "gpu" else None
    cap = cv2.VideoCapture(VIDEO)
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == N
    path = OUT / f"G3_{mode}.json"
    moves = np.zeros((N, 3), np.float64)
    cpu_ms = np.zeros(N, np.float64)
    wall_ms = np.zeros(N, np.float64)
    prev = None
    t0 = time.perf_counter() + 0.5
    for k in range(N):
        due = t0 + k * PERIOD
        wait = due - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        ok, frame = cap.read()
        assert ok, f"frame {k} missing"
        c0, w0 = proc_cpu_s(), time.perf_counter()
        curr = gray_cpu(frame) if mode == "cpu" else gpu.gray(frame)
        if prev is None:
            moves[k] = (0, 0, 1)
        else:
            moves[k] = phase_cpu(prev, curr) if mode == "cpu" else gpu.phase(prev, curr)
        prev = curr
        cpu_ms[k] = (proc_cpu_s() - c0) * 1000
        wall_ms[k] = (time.perf_counter() - w0) * 1000
        if k and k % 1000 == 0:
            print(f"{mode}: {k}/{N}", flush=True)
    cap.release()
    cum = np.cumsum(moves[:, :2], axis=0)
    result = dict(mode=mode, frames=N, moves=moves.tolist(), cum=cum.tolist(),
                  cpu_ms_per_frame=float(cpu_ms.mean()), wall_p95_ms=float(np.percentile(wall_ms, 95)),
                  wall_p99_ms=float(np.percentile(wall_ms, 99)), elapsed_s=float(time.perf_counter() - t0))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result), encoding="utf-8")
    print(f"saved {path}: CPU {result['cpu_ms_per_frame']:.3f} ms/frame, P95 {result['wall_p95_ms']:.3f} ms")


def compare():
    c = json.loads((OUT / "G3_cpu.json").read_text())
    g = json.loads((OUT / "G3_gpu.json").read_text())
    cm, gm = np.asarray(c["moves"]), np.asarray(g["moves"])
    cc, gc = np.asarray(c["cum"]), np.asarray(g["cum"])
    err = np.abs(cm[:, :2] - gm[:, :2])
    cerr = np.linalg.norm(cc - gc, axis=1)
    out = dict(frames=N, dx_p99=float(np.percentile(err[:, 0], 99)), dy_p99=float(np.percentile(err[:, 1], 99)),
               dx_max=float(err[:, 0].max()), dy_max=float(err[:, 1].max()), cum_max_px=float(cerr.max()),
               cpu_cpu_ms=c["cpu_ms_per_frame"], gpu_cpu_ms=g["cpu_ms_per_frame"],
               cpu_p95_ms=c["wall_p95_ms"], gpu_p95_ms=g["wall_p95_ms"])
    out["numeric_pass"] = out["dx_p99"] <= 0.05 and out["dy_p99"] <= 0.05 and out["dx_max"] <= 0.2 and out["dy_max"] <= 0.2 and out["cum_max_px"] <= 2
    out["perf_pass"] = out["gpu_cpu_ms"] <= out["cpu_cpu_ms"] / 2 and out["gpu_p95_ms"] <= out["cpu_p95_ms"]
    (OUT / "G3_compare.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "compare"))
    a = ap.parse_args()
    compare() if a.mode == "compare" else run(a.mode)
