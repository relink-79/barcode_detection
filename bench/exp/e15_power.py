#!/usr/bin/env python3
"""E15 15b paired 60 s VDD_IN power measurements; resume from saved arm files."""
import argparse
import csv
import importlib.util
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "exp"
OUT = ROOT / "results/e15/power"
VIDEO = "/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi"
PERIOD = 1 / 30
SECONDS = 60
CALLS = round(SECONDS / PERIOD)
CASES = {
    **{f"g1-{alt}-{n}": ("G1", alt, n) for alt in ("opt", "torch", "trt") for n in (1, 3)},
    "g3": ("G3", "gpu", 1), "g4": ("G4", "gpu", 1),
    "g5-k2": ("G5-k2", "gpu", 3), "g5-k4": ("G5-k4", "gpu", 3),
}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, EXP / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def due(t0, i):
    wait = t0 + i * PERIOD - time.perf_counter()
    if wait > 0:
        time.sleep(wait)


def paced_pool(fn, items, workers, t0):
    futures, n = [], 0
    if workers == 1:
        for i, item in enumerate(items):
            due(t0, i)
            fn(item)
            n += 1
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, item in enumerate(items):
                due(t0, i)
                futures.append(pool.submit(fn, item))
                n += 1
            for f in futures:
                f.result()
    return n


def setup(case, arm):
    kind, alt, workers = CASES[case]
    if kind == "G1":
        import cv2
        m = load("e15_power_g1", "e15_15b_g1.py")
        cv2.setNumThreads(2)
        frames = m.inputs()
        if arm == "base":
            fn = m.masks_base
        elif alt == "opt":
            fn = m.masks_opt
        elif alt == "torch":
            fn = m.masks_torch
        else:
            trt = load("e15_power_g1_trt", "e15_15b_g1_trt.py")
            fn = trt.TRT()
        for g in frames[:5]:
            fn(g)
        if hasattr(fn, "torch"):
            fn.torch.cuda.synchronize()
        return lambda t0: paced_pool(fn, (frames[i % len(frames)] for i in range(CALLS)), workers, t0)

    if kind == "G3":
        import cv2
        m = load("e15_power_g3", "e15_15b_g3.py")
        cv2.setNumThreads(2)
        cap = cv2.VideoCapture(VIDEO)
        assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == m.N
        gpu = m.Gpu() if arm == "alt" else None

        def run(t0):
            prev = None
            cum_x = cum_y = 0.0
            for i in range(CALLS):
                due(t0, i)
                ok, frame = cap.read()
                assert ok, f"G3 frame {i} missing"
                curr = m.gray_cpu(frame) if gpu is None else gpu.gray(frame)
                if prev is not None:
                    dx, dy, _ = m.phase_cpu(prev, curr) if gpu is None else gpu.phase(prev, curr)
                    cum_x += dx
                    cum_y += dy
                prev = curr
            cap.release()
            return CALLS
        return run

    if kind == "G4":
        import cv2
        m = load("e15_power_g4", "e15_15b_g4.py")
        cv2.setNumThreads(2)
        cap = m.packet_capture()
        decoder = m.NvJpeg() if arm == "alt" else None

        def run(t0):
            for i in range(CALLS):
                due(t0, i)
                ok, raw = cap.read()
                assert ok and raw is not None and raw.ndim == 2, f"G4 packet {i} missing"
                packet = raw.reshape(-1)
                frame = cv2.imdecode(packet, cv2.IMREAD_COLOR) if decoder is None else decoder(packet)
                assert frame is not None and frame.shape == (1080, 1920, 3), f"G4 frame {i} invalid"
            cap.release()
            return CALLS
        return run

    import cv2
    m = load("e15_power_g5", "e15_15b_g5.py")
    cv2.setNumThreads(2)
    with m.CACHE.open("rb") as f:
        requests = pickle.load(f)[2 if kind.endswith("k2") else 4]
    fn = m.GpuUpscale() if arm == "alt" else m.cpu_upscale

    def batch(row):
        for r in row:
            fn(r["crop"])

    return lambda t0: paced_pool(batch, requests[:CALLS], workers, t0)


def write_samples(out, sensor):
    with (out / "ina_samples.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "power_w", "tj_c", "gpu_mhz", "gpu_cap_mhz", "emc_mhz", "cpu0_mhz", "cpu_cap_mhz"])
        for row in sensor.S:
            w.writerow([round(row[0] - sensor.t0, 4), *[round(v, 5) for v in row[1:]]])


def measure(case, arm, out):
    import cv2  # noqa: F401
    sys.path.insert(0, str(EXP))
    from sensors import Sensors

    assert case in CASES and arm in ("base", "alt")
    out.mkdir(parents=True, exist_ok=True)
    run = setup(case, arm)
    sensor = Sensors(out, period=0.05)
    sensor.start()
    t0 = time.perf_counter() + 0.5
    error = None
    calls = 0
    try:
        calls = run(t0)
    except BaseException as e:
        error = f"{type(e).__name__}: {e}"
    finally:
        stats = sensor.stop()
        write_samples(out, sensor)
    result = dict(case=case, arm=arm, input_seconds=SECONDS, calls=calls,
                  input_cadence_fps=30, wall_s=round(time.perf_counter() - t0, 3),
                  power_mean_w=stats["power_mean_w"], power_max_w=stats["power_max_w"],
                  energy_j=stats["energy_j"], sensor_s=stats["sensor_s"], samples=len(sensor.S),
                  tj_start=stats["tj_start"], tj_max=stats["tj_max"], oc_events=stats["oc_events"],
                  gpu_mhz_mean=stats["gpu_mhz_mean"], emc_mhz_mean=stats["emc_mhz_mean"],
                  ram_peak_mb=stats["ram_peak_mb"], error=error)
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if error:
        raise RuntimeError(error)
    assert calls == CALLS, f"expected {CALLS} calls, got {calls}"
    assert len(sensor.S) >= 1000, f"too few INA samples: {len(sensor.S)}"


def collect():
    rows = []
    for case in CASES:
        for rep in (1, 2, 3):
            pair = {}
            for arm in ("base", "alt"):
                path = OUT / case / f"rep{rep}" / arm / "summary.json"
                if path.exists():
                    pair[arm] = json.loads(path.read_text())
            if len(pair) == 2:
                rows.append(dict(case=case, rep=rep, base_w=pair["base"]["power_mean_w"],
                                 alt_w=pair["alt"]["power_mean_w"],
                                 delta_w=pair["alt"]["power_mean_w"] - pair["base"]["power_mean_w"],
                                 base_energy_j=pair["base"]["energy_j"], alt_energy_j=pair["alt"]["energy_j"]))
    with (OUT / "paired_power.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "rep", "base_w", "alt_w", "delta_w", "base_energy_j", "alt_energy_j"])
        w.writeheader()
        w.writerows(rows)


def orchestrate(selected):
    OUT.mkdir(parents=True, exist_ok=True)
    for case in selected:
        for rep in (1, 2, 3):
            for arm in ("base", "alt"):  # ABABAB, three paired repetitions
                out = OUT / case / f"rep{rep}" / arm
                result_path = out / "summary.json"
                if result_path.exists():
                    previous = json.loads(result_path.read_text())
                    if previous.get("error") is None and previous.get("calls") == CALLS and previous.get("samples", 0) >= 1000:
                        continue
                    attempt = 1
                    failed = out.with_name(f"{arm}_attempt{attempt}_failed")
                    while failed.exists():
                        attempt += 1
                        failed = out.with_name(f"{arm}_attempt{attempt}_failed")
                    shutil.move(out, failed)
                out.mkdir(parents=True, exist_ok=True)
                phase_log = out / "phase0.log"
                for attempt in range(1, 31):
                    phase0 = subprocess.run(["bash", str(EXP / "e15_step0.sh")], cwd=ROOT,
                                            text=True, capture_output=True)
                    with phase_log.open("a", encoding="utf-8") as f:
                        f.write(f"\n===== phase0 attempt {attempt} =====\n{phase0.stdout}{phase0.stderr}")
                    if phase0.returncode == 0:
                        break
                else:
                    collect()
                    raise SystemExit(f"phase0 blocked after 30 attempts at {case} rep{rep} {arm}; see {phase_log}")
                cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "--measure", case, arm, str(out)]
                measured = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
                (out / "run.log").write_text(measured.stdout + measured.stderr, encoding="utf-8")
                if measured.returncode:
                    collect()
                    raise SystemExit(f"measurement failed at {case} rep{rep} {arm}; see {out / 'run.log'}")
                collect()
                print(f"saved {case} rep{rep} {arm}: {result_path}", flush=True)
    collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", nargs=3, metavar=("CASE", "ARM", "OUT"))
    ap.add_argument("--cases", nargs="+", choices=tuple(CASES))
    a = ap.parse_args()
    if a.measure:
        measure(a.measure[0], a.measure[1], Path(a.measure[2]))
    else:
        orchestrate(a.cases or list(CASES))
