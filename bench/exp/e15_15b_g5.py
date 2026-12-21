#!/usr/bin/env python3
"""E15 G5: selected Zr ROI crop x4+CLAHE CPU/GPU microbench."""
import argparse
import concurrent.futures
import hashlib
import json
import pickle
import resource
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEO = "/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi"
N = 4337
PERIOD = 1 / 30
OUT = ROOT / "results/e15/micro"
CACHE = OUT / "G5_inputs.pkl"
BLANK_CPU_MS = 0.215602  # measured 3-thread, 30fps blank loop in G1


def prepare():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from nd import NDPipeline
    from gallo import Gallo

    arms = {2: json.loads((ROOT / "results/e14/offline/Zrrandf_2.json").read_text())["sel_log"],
            4: json.loads((ROOT / "results/e14/offline/Zrrandf_4.json").read_text())["sel_log"]}
    by_frame = {a: [[] for _ in range(N)] for a in arms}
    for arm, rows in arms.items():
        for k, x1, y1, x2, y2 in rows:
            by_frame[arm][k].append((x1, y1, x2, y2))
    cap = cv2.VideoCapture(VIDEO)
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == N
    data = {a: [[] for _ in range(N)] for a in arms}
    for k in range(N):
        ok, frame = cap.read()
        assert ok, f"frame {k} missing"
        if not any(by_frame[a][k] for a in arms):
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for arm in arms:
            for box in by_frame[arm][k]:
                x1, y1, x2, y2 = box
                orient = NDPipeline._orient(gray[y1:y2, x1:x2])
                crop, info = Gallo.prep_roi(gray, box, orient)
                angle = Gallo.tilt_deg(crop)
                matrix = None
                if 0.3 <= abs(angle) <= 25:
                    crop, matrix = Gallo.rotate(crop, angle)
                data[arm][k].append(dict(k=k, roi=box, crop=crop, info=info, matrix=matrix))
        if k and k % 1000 == 0:
            print(f"prepared {k}/{N}", flush=True)
    cap.release()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"saved {CACHE}; requests k2={sum(map(len,data[2]))}, k4={sum(map(len,data[4]))}")


class GpuUpscale:
    def __init__(self):
        import torch
        import torch.nn.functional as F
        self.torch, self.F = torch, F
        self.local = __import__("threading").local()

    def __call__(self, crop):
        t, F = self.torch, self.F
        if not hasattr(self.local, "stream"):
            self.local.stream = t.cuda.Stream()
        with t.cuda.stream(self.local.stream):
            h, w = crop.shape
            x = t.from_numpy(crop).to(device="cuda", dtype=t.float32)[None, None]
            y = F.interpolate(x, size=(4 * h, 4 * w), mode="bicubic", align_corners=False)
            host = y.round().clamp_(0, 255).to(t.uint8)[0, 0].cpu().numpy()
        return cv2.createCLAHE(2.0, (8, 8)).apply(host)


def cpu_upscale(crop):
    img = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    return cv2.createCLAHE(2.0, (8, 8)).apply(img)


def proc_cpu_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def run(mode, arm):
    cv2.setNumThreads(2)
    with CACHE.open("rb") as f:
        requests = pickle.load(f)[arm]
    fn = GpuUpscale() if mode == "gpu" else cpu_upscale
    hashes = [[] for _ in range(N)]
    lat = np.zeros(N, np.float64)
    submitted = np.zeros(N, np.float64)
    t0 = time.perf_counter() + 0.5
    c0 = proc_cpu_s()

    def batch(k, tsub):
        start = time.perf_counter()
        out = [hashlib.sha256(fn(r["crop"]).tobytes()).hexdigest() for r in requests[k]]
        done = time.perf_counter()
        return out, start, done, tsub

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        fs = []
        for k in range(N):
            due = t0 + k * PERIOD
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            submitted[k] = time.perf_counter()
            fs.append(pool.submit(batch, k, submitted[k]))
            if k and k % 1000 == 0:
                print(f"{mode} k{arm}: {k}/{N}", flush=True)
        for k, future in enumerate(fs):
            h, start, done, sub = future.result()
            hashes[k] = h
            lat[k] = (done - sub) * 1000  # includes queue delay at 30fps input
    raw_cpu = proc_cpu_s() - c0
    result = dict(mode=mode, arm=arm, frames=N, requests=sum(map(len, requests)), blank_cpu_ms_per_frame=BLANK_CPU_MS,
                  cpu_ms_per_frame=max(0, raw_cpu / N * 1000 - BLANK_CPU_MS), p95_ms=float(np.percentile(lat, 95)),
                  p99_ms=float(np.percentile(lat, 99)), pixel_hashes=hashes, elapsed_s=float(time.perf_counter() - t0))
    (OUT / f"G5_{mode}_k{arm}.json").write_text(json.dumps(result), encoding="utf-8")
    print(f"{mode} k{arm}: CPU {result['cpu_ms_per_frame']:.3f} ms/frame, P95 {result['p95_ms']:.3f} ms")


def compare(arm):
    c = json.loads((OUT / f"G5_cpu_k{arm}.json").read_text())
    g = json.loads((OUT / f"G5_gpu_k{arm}.json").read_text())
    same = sum(a == b for x, y in zip(c["pixel_hashes"], g["pixel_hashes"]) for a, b in zip(x, y))
    total = c["requests"]
    result = dict(arm=arm, frames=N, requests=total, pixel_equal=same, pixel_different=total - same,
                  cpu_cpu_ms=c["cpu_ms_per_frame"], gpu_cpu_ms=g["cpu_ms_per_frame"], cpu_p95_ms=c["p95_ms"], gpu_p95_ms=g["p95_ms"])
    result["perf_pass"] = result["gpu_cpu_ms"] <= result["cpu_cpu_ms"] / 2 and result["gpu_p95_ms"] <= result["cpu_p95_ms"]
    (OUT / f"G5_compare_k{arm}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def verify():
    import sys, importlib.util
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from nd import NDPipeline
    from gallo import Gallo
    with CACHE.open("rb") as f:
        requests = pickle.load(f)[2]
    spec = importlib.util.spec_from_file_location("e15_check_g5", Path(__file__).with_name("e15_check.py"))
    e15 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e15)
    nd = NDPipeline(e15.SPECS["zr2c"], 1920, 1080)
    fn = GpuUpscale()
    observed = []
    for k, row in enumerate(requests):
        for r in row:
            up = fn(r["crop"])
            for (fmt, text), center in nd._decode_one(up, None).items():
                if center is None:
                    c = None
                else:
                    pt = Gallo.to_frame(r["info"], r["matrix"], (center[0] / 4.0, center[1] / 4.0))
                    c = [round(float(pt[0]), 1), round(float(pt[1]), 1)]
                observed.append([r["k"], [int(v) for v in r["roi"]], text, c])
        if k and k % 1000 == 0:
            print(f"decode-check {k}/{N}", flush=True)
    ref = json.loads((ROOT / "results/e15/check/zr2c_off.json").read_text())
    ref_obs = sorted([[d[0], d[1], d[2], d[3]] for d in ref["obs"]])
    got = sorted(observed)
    ref_by_key = {}
    got_by_key = {}
    for row in ref_obs:
        ref_by_key.setdefault((row[0], tuple(row[1]), row[2]), []).append(row[3])
    for row in got:
        got_by_key.setdefault((row[0], tuple(row[1]), row[2]), []).append(row[3])
    diffs = []
    position_count = 0
    max_delta = 0.0
    for key in sorted(set(ref_by_key) | set(got_by_key)):
        a, b = ref_by_key.get(key, []), got_by_key.get(key, [])
        if len(a) != len(b):
            diffs.append(dict(k=key[0], roi=key[1], text=key[2], ref=a, gpu=b))
            continue
        for ca, cb in zip(a, b):
            if ca != cb:
                position_count += 1
                if ca is not None and cb is not None:
                    max_delta = max(max_delta, float(np.linalg.norm(np.asarray(ca) - np.asarray(cb))))
                if len(diffs) < 10:
                    diffs.append(dict(k=key[0], roi=key[1], text=key[2], ref=ca, gpu=cb))
    ref_books = sorted({r[2] for r in ref_obs})
    got_books = sorted({r[2] for r in got})
    result = dict(frames=N, requests=sum(map(len, requests)), fallback_outputs_equal=got == ref_obs,
                  candidate_outputs=len(got), reference_outputs=len(ref_obs),
                  texts_equal=got_books == ref_books, positions_different=position_count,
                  max_center_delta_px=max_delta, first_position_differences=diffs[:5],
                  candidate_books=got_books, reference_fallback_books=ref_books)
    result["fallback_output_count_equal"] = len(got) == len(ref_obs)
    (OUT / "G5_downstream_observed.json").write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
    (OUT / "G5_downstream_k2.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("prepare", "cpu", "gpu", "compare", "verify"))
    ap.add_argument("--arm", type=int, choices=(2, 4), default=2)
    a = ap.parse_args()
    if a.mode == "prepare":
        prepare()
    elif a.mode == "compare":
        compare(a.arm)
    elif a.mode == "verify":
        verify()
    else:
        run(a.mode, a.arm)
