#!/usr/bin/env python3
"""Build and assess the planned FP32/TF32-off G1 TensorRT mask path."""
import json
import resource
import subprocess
import concurrent.futures
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import importlib.util
_spec = importlib.util.spec_from_file_location("e15_15b_g1", Path(__file__).with_name("e15_15b_g1.py"))
_g1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_g1)
N, OUT, PERIOD, SEED, VIDEO = _g1.N, _g1.OUT, _g1.PERIOD, _g1.SEED, _g1.VIDEO
masks_base, masks_torch, inputs = _g1.masks_base, _g1.masks_torch, _g1.inputs
ONNX = ROOT / "results/e15/micro/G1_gradient.onnx"
ENGINE = ROOT / "results/e15/micro/G1_gradient_fp32.engine"
RESULT = ROOT / "results/e15/micro/G1_trt.json"


def export_model():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("kx", torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)[None, None])

        def forward(self, x):
            ky = self.kx.transpose(2, 3)
            p = F.pad(x, (1, 1, 1, 1), mode="reflect")
            ax = F.conv2d(p, self.kx).abs().round().clamp_(0, 255)
            ay = F.conv2d(p, ky).abs().round().clamp_(0, 255)
            z = torch.cat(((ax - ay).clamp_min_(0), (ay - ax).clamp_min_(0)), dim=1)
            z = F.pad(z, (4, 4, 4, 4), mode="reflect")
            return F.avg_pool2d(z, 9, stride=1).round().clamp_(0, 255)

    model = Net().eval()
    dummy = torch.zeros((1, 1, 540, 960), dtype=torch.float32)
    torch.onnx.export(model, dummy, ONNX, input_names=["input"], output_names=["blur_maps"], opset_version=17,
                      do_constant_folding=True, dynamo=False)


class TRT:
    def __init__(self):
        import tensorrt as trt
        import torch

        self.trt, self.torch = trt, torch
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(ENGINE.read_bytes())
        assert self.engine is not None
        self.local = __import__("threading").local()

    def __call__(self, g):
        torch = self.torch
        t = self.local
        if not hasattr(t, "ctx"):
            t.ctx = self.engine.create_execution_context()
            t.stream = torch.cuda.Stream()
            t.x = torch.empty((1, 1, 540, 960), device="cuda", dtype=torch.float32)
            t.y = torch.empty((1, 2, 540, 960), device="cuda", dtype=torch.float32)
            t.ctx.set_tensor_address("input", int(t.x.data_ptr()))
            t.ctx.set_tensor_address("blur_maps", int(t.y.data_ptr()))
        with torch.cuda.stream(t.stream):
            t.x.copy_(torch.from_numpy(g)[None, None])
            ok = t.ctx.execute_async_v3(t.stream.cuda_stream)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 failed")
            t.stream.synchronize()
            host = t.y[0].cpu().numpy().round().clip(0, 255).astype(np.uint8)
        return [cv2.threshold(m, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1] for m in host]


def cpu_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def pace_run(fn, frames, workers=1, blank_cpu_ms=0.0):
    for g in frames[:5]:
        fn(g)
    import torch
    torch.cuda.synchronize()
    lat = []
    t0 = time.perf_counter() + 0.25
    c0 = cpu_s()
    lat = [0.0] * len(frames)

    def one(i):
        g = frames[i]
        due = t0 + i * PERIOD
        if due > time.perf_counter():
            time.sleep(due - time.perf_counter())
        s = time.perf_counter()
        fn(g)
        lat[i] = (time.perf_counter() - s) * 1000

    if workers == 1:
        for i in range(len(frames)):
            one(i)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for f in [pool.submit(one, i) for i in range(len(frames))]:
                f.result()
    torch.cuda.synchronize()
    raw_cpu_ms = (cpu_s() - c0) / len(lat) * 1000
    return dict(n=len(lat), workers=workers, raw_cpu_ms_per_frame=raw_cpu_ms,
                blank_cpu_ms_per_frame=blank_cpu_ms, net_cpu_ms_per_frame=max(0, raw_cpu_ms - blank_cpu_ms),
                p95_ms=float(np.percentile(lat, 95)), p99_ms=float(np.percentile(lat, 99)),
                wall_s=time.perf_counter() - t0)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if not ONNX.exists():
        export_model()
    if not ENGINE.exists():
        subprocess.run(["/usr/bin/trtexec", f"--onnx={ONNX}", f"--saveEngine={ENGINE}", "--noTF32",
                        "--memPoolSize=workspace:2048", "--skipInference"], check=True)
    frames = inputs()
    base = [masks_base(g) for g in frames]
    torch_masks = [masks_torch(g) for g in frames]
    assert all(np.array_equal(a, b) for x, y in zip(base, torch_masks) for a, b in zip(x, y)), "torch path changed since G1 run"
    runner = TRT()
    got = [runner(g) for g in frames]
    equal = all(np.array_equal(a, b) for x, y in zip(base, got) for a, b in zip(x, y))
    result = {"frames": N, "seed": SEED, "mask_equal_500": equal, "onnx": str(ONNX), "engine": str(ENGINE)}
    if equal:
        base = json.loads(OUT.read_text())
        result["1"] = pace_run(runner, frames, blank_cpu_ms=base["blank_loop"]["1"]["net_cpu_ms_per_frame"])
        result["3"] = pace_run(runner, frames, workers=3, blank_cpu_ms=base["blank_loop"]["3"]["net_cpu_ms_per_frame"])
        result["passes_perf_gate"] = all(result[n]["net_cpu_ms_per_frame"] <= base["cpu_base"][n]["net_cpu_ms_per_frame"] / 2 and result[n]["p95_ms"] <= base["cpu_base"][n]["p95_ms"] for n in ("1", "3"))
    RESULT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
