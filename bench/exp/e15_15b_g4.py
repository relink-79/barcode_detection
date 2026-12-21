#!/usr/bin/env python3
"""E15 G4: raw MJPEG packet CPU vs torchvision/nvJPEG decode."""
import argparse
import hashlib
import json
import resource
import time
import importlib.util
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEO = "/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi"
N = 4337
PERIOD = 1 / 30
OUT = ROOT / "results/e15/micro"


def packet_capture():
    cap = cv2.VideoCapture(VIDEO)
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == N
    ok = cap.set(cv2.CAP_PROP_FORMAT, -1)
    assert ok, "FFmpeg backend did not enable raw packet mode"
    return cap


class NvJpeg:
    def __init__(self):
        import torch
        from torchvision.io import ImageReadMode, decode_jpeg
        self.torch, self.decode, self.mode = torch, decode_jpeg, ImageReadMode.RGB
        self.local = __import__("threading").local()

    def __call__(self, packet):
        t = self.torch
        if not hasattr(self.local, "stream"):
            self.local.stream = t.cuda.Stream()
        with t.cuda.stream(self.local.stream):
            raw = t.from_numpy(packet.reshape(-1))
            rgb = self.decode(raw, mode=self.mode, device="cuda")
            bgr = rgb.flip(0).permute(1, 2, 0).contiguous()
            self.local.stream.synchronize()
            return bgr.cpu().numpy()


def cpu_time():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def run(mode):
    cv2.setNumThreads(2)
    cap = packet_capture()
    decoder = NvJpeg() if mode == "gpu" else None
    hashes, packet_sizes, latency = [], [], np.zeros(N, np.float64)
    cpu_ms = np.zeros(N, np.float64)
    t0 = time.perf_counter() + 0.5
    for k in range(N):
        due = t0 + k * PERIOD
        wait = due - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        c0, w0 = cpu_time(), time.perf_counter()
        ok, raw = cap.read()
        assert ok and raw is not None and raw.ndim == 2, f"raw packet {k} missing or not encoded"
        packet = raw.reshape(-1)
        packet_sizes.append(int(packet.size))
        if mode == "cpu":
            frame = cv2.imdecode(packet, cv2.IMREAD_COLOR)
        else:
            frame = decoder(packet)
        assert frame is not None and frame.shape == (1080, 1920, 3), f"decoded frame {k} has wrong shape"
        latency[k] = (time.perf_counter() - w0) * 1000
        cpu_ms[k] = (cpu_time() - c0) * 1000
        hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
        if k and k % 1000 == 0:
            print(f"{mode}: {k}/{N}", flush=True)
    cap.release()
    result = dict(mode=mode, frames=N, raw_format=True, packet_bytes_mean=float(np.mean(packet_sizes)),
                  pixel_hashes=hashes, cpu_ms_per_frame=float(cpu_ms.mean()), wall_p95_ms=float(np.percentile(latency, 95)),
                  wall_p99_ms=float(np.percentile(latency, 99)), elapsed_s=float(time.perf_counter() - t0))
    path = OUT / f"G4_{mode}.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    print(f"saved {path}: CPU {result['cpu_ms_per_frame']:.3f} ms/frame, P95 {result['wall_p95_ms']:.3f} ms")


def compare():
    c = json.loads((OUT / "G4_cpu.json").read_text())
    g = json.loads((OUT / "G4_gpu.json").read_text())
    same = [i for i, (a, b) in enumerate(zip(c["pixel_hashes"], g["pixel_hashes"])) if a == b]
    result = dict(frames=N, pixel_equal=len(same), pixel_different=N - len(same), cpu_cpu_ms=c["cpu_ms_per_frame"],
                  gpu_cpu_ms=g["cpu_ms_per_frame"], cpu_p95_ms=c["wall_p95_ms"], gpu_p95_ms=g["wall_p95_ms"])
    result["perf_pass"] = result["gpu_cpu_ms"] <= result["cpu_cpu_ms"] / 2 and result["gpu_p95_ms"] <= result["cpu_p95_ms"]
    (OUT / "G4_compare.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def downstream():
    decoder = NvJpeg()
    e15_path = Path(__file__).with_name("e15_check.py")
    spec = importlib.util.spec_from_file_location("e15_check_g4", e15_path)
    e15 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e15)
    E = e15.E
    pixel_sum, pixel_n, pixel_max = 0, 0, 0

    def gpu_frames():
        nonlocal pixel_sum, pixel_n, pixel_max
        cap = packet_capture()
        try:
            for k in range(N):
                ok, raw = cap.read()
                assert ok and raw is not None
                packet = raw.reshape(-1)
                cpu = cv2.imdecode(packet, cv2.IMREAD_COLOR)
                gpu = decoder(packet)
                diff = np.abs(cpu.astype(np.int16) - gpu.astype(np.int16))
                pixel_sum += int(diff.sum())
                pixel_n += diff.size
                pixel_max = max(pixel_max, int(diff.max()))
                yield k, gpu
        finally:
            cap.release()

    E.frames = gpu_frames
    outdir = OUT / "G4_downstream"
    args = type("Args", (), dict(name="zr2c_g4_gpu", spec=e15.SPECS["zr2c"], prof=False, old=False,
                                   max_frames=0, out=str(outdir), csv=""))()
    e15.cmd_run(args)
    candidate = json.loads((outdir / "zr2c_g4_gpu.json").read_text())
    reference = json.loads((ROOT / "results/e15/check/zr2c_off.json").read_text())
    fields = ("frames", "sel", "obs", "stats")
    equal = {field: candidate.get(field) == reference.get(field) for field in fields}
    result = dict(frames=N, pixel_max_abs=pixel_max, pixel_mean_abs=pixel_sum / max(pixel_n, 1),
                  downstream_equal=equal, downstream_pass=all(equal.values()),
                  candidate=str(outdir / "zr2c_g4_gpu.json"), reference="results/e15/check/zr2c_off.json")
    (OUT / "G4_downstream.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "compare", "downstream"))
    a = ap.parse_args()
    compare() if a.mode == "compare" else downstream() if a.mode == "downstream" else run(a.mode)
