#!/usr/bin/env python3
"""파이프라인 병목 측정 (yolo_lenet 구성: YOLO → 1D 크롭 → ZXing 7변형, LENet 없음).

A. 단계별 시간 (perf_counter + CUDA Event): MJPEG 복호화 / YOLO 전처리·추론·후처리 / 해독 전처리 / 변형별 ZXing 호출.
   변형별로 "그 변형만 읽은 코드"도 센다 → 어느 변형을 빼면 코드가 줄어드는지.
B. GPU 타임라인 (torch.profiler = CUPTI): 커널별 GPU 시간, GPU가 실제로 일한 시간 vs 프레임 시간, CPU가 GPU를 기다린 시간. chrome trace 저장(perfetto.dev에서 열기).
   Nsight Systems/Compute는 이 보드에 없어서(설치에 sudo 필요) 그 대체로 쓴다. 하드웨어 카운터(점유율, 메모리 처리량)는 이 방법으로는 못 본다.
C. 구간별 활용도 (tegrastats + devfreq): YOLO만 / 해독만 / 전체 직렬 파이프라인을 각각 돌리며 GPU 사용률, 코어별 CPU 사용률, GPU·EMC 클럭, 전력.
측정 대상 설정은 yolo_lenet과 같다(FP32/엔진, conf 0.25, iou 0.7, rect=False, 크롭 여백 20px, torch 스레드 1). lenet_utils는 수정 없이 import.
사용: profile_bottleneck.py <model(.pt|.engine)> --imgsz 960 --tag name   (안전장치는 호출하는 쪽: run_profile.sh)
"""
import argparse
import json
import math
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import zxingcpp

sys.path.insert(0, '/home/jetson/cho/yolo_lenet')
from lenet_utils import decode as ldec  # noqa: E402
from ultralytics import YOLO  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('--imgsz', type=int, default=960)
p.add_argument('--frames', type=int, default=120)
p.add_argument('--prof-frames', type=int, default=20)
p.add_argument('--secs', type=float, default=20)
p.add_argument('--tag', default='prof')
args = p.parse_args()

VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
OUT = Path(__file__).parent / 'results' / f'bottleneck-{args.tag}-{datetime.now():%Y%m%d-%H%M%S}'
OUT.mkdir(parents=True)
torch.set_num_threads(1)
perf = time.perf_counter
pct = lambda v, q: float(np.percentile(v, q)) if len(v) else float('nan')
R = {}  # 결과 모음

# ---------- 준비 ----------
cap = cv2.VideoCapture(VIDEO)
idx = np.linspace(30, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 30, args.frames).astype(int)
F = []
for i in idx:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    F.append(cap.read()[1])
J = [np.frombuffer(cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(), np.uint8) for f in F[:20]]
det = YOLO(args.model, task='detect')
kw = dict(imgsz=args.imgsz, conf=0.25, iou=0.7, rect=False, device='cuda', verbose=False)
for _ in range(5):
    det.predict(F[0], **kw)
torch.cuda.synchronize()
print(f'준비: 프레임 {len(F)}장, 모델 {Path(args.model).name}, imgsz {args.imgsz}', flush=True)


def crops_of(frame, result):
    H, W = frame.shape[:2]
    out = []
    for box, cid in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist()):
        if result.names[int(cid)] != '1D':
            continue
        x1, y1, x2, y2 = [round(v, 2) for v in box]
        a, b = max(0, math.floor(x1) - 20), max(0, math.floor(y1) - 20)
        c, d = min(W, math.ceil(x2) + 20), min(H, math.ceil(y2) + 20)
        if c > a and d > b:
            out.append(frame[b:d, a:c].copy())
    return out


# ---------- 변형별로 시간을 재는 해독 (lenet_utils.decode와 같은 처리, 측정용 복제) ----------
LA, GH = zxingcpp.Binarizer.LocalAverage, zxingcpp.Binarizer.GlobalHistogram
VN = ['color', 'gray', 'gray_4x', 'gray_4x_global', 'clahe_4x', 'otsu_4x', 'unsharp_4x']
new_acc = lambda: dict(base=0.0, prep={n: 0.0 for n in VN}, zx={n: 0.0 for n in VN}, found={n: 0 for n in VN}, solo={n: 0 for n in VN},
                       crops=0, crops_ok=0, first={n: 0 for n in VN})


def idecode(image, acc):
    t = perf()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    target = cv2.resize(gray, (image.shape[1] * 4, image.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
    acc['base'] += perf() - t
    steps = [('color', lambda: image, LA), ('gray', lambda: gray, LA), ('gray_4x', lambda: target, LA), ('gray_4x_global', lambda: target, GH),
             ('clahe_4x', lambda: cv2.createCLAHE(2.0, (8, 8)).apply(target), LA),
             ('otsu_4x', lambda: cv2.threshold(target, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1], LA),
             ('unsharp_4x', lambda: cv2.addWeighted(target, 1.6, cv2.GaussianBlur(target, (0, 0), 1), -0.6, 0), LA)]
    per = {}
    for name, mk, binarizer in steps:
        t = perf()
        cand = np.ascontiguousarray(mk())
        acc['prep'][name] += perf() - t
        t = perf()
        codes = zxingcpp.read_barcodes(cand, formats=zxingcpp.BarcodeFormat.LinearCodes, try_rotate=True, try_downscale=True,
                                       try_invert=True, binarizer=binarizer, return_errors=False)
        acc['zx'][name] += perf() - t
        per[name] = {(str(c.format), c.text) for c in codes if c.valid and c.text}
    allk = set().union(*per.values())
    acc['crops'] += 1
    acc['crops_ok'] += bool(allk)
    for n in VN:
        acc['found'][n] += len(per[n])
        acc['solo'][n] += sum(all(k not in per[m] for m in VN if m != n) for k in per[n])
    for n in VN:  # 앞 변형부터 시도해서 처음 읽히면 멈춘다고 가정했을 때 어느 변형이 "처음"인지
        if per[n]:
            acc['first'][n] += 1
            break
    return allk


# ============ A. 단계별 시간 ============
rows = []
acc = new_acc()
mism = 0
for k, f in enumerate(F):
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    ev0.record()
    a = perf()
    r = det.predict(f, **kw)[0]
    ev1.record()
    torch.cuda.synchronize()
    wall = (perf() - a) * 1000
    gpu_span = ev0.elapsed_time(ev1)
    sp = r.speed
    crops = crops_of(f, r)
    a = perf()
    for c in crops:
        got = idecode(c, acc)
        if k < 15 and {(x['format'], x['text']) for x in ldec(c, c.shape)[0]} != got:
            mism += 1
    dec = (perf() - a) * 1000 - (0 if k >= 15 else 0)  # (앞 15프레임은 검증용 ldec 호출이 섞여 있어 해독 시간 평균에서 제외)
    rows.append(dict(k=k, wall=wall, gpu_span=gpu_span, pre=sp['preprocess'], inf=sp['inference'], post=sp['postprocess'], n=len(crops), dec=dec, verified=k < 15))
good = [r for r in rows if not r['verified']]
ms = lambda key: [r[key] for r in good]
dec_ms = ms('dec')
mj = []
for i in range(60):
    a = perf()
    cv2.imdecode(J[i % len(J)], cv2.IMREAD_COLOR)
    mj.append((perf() - a) * 1000)
tot_mean = np.mean(ms('wall')) + np.mean(dec_ms)
A = dict(frames=len(good), crops_per_frame=float(np.mean(ms('n'))), zero_crop_frames_pct=float(np.mean([n == 0 for n in ms('n')]) * 100),
         yolo_wall=dict(mean=np.mean(ms('wall')), p50=pct(ms('wall'), 50), p95=pct(ms('wall'), 95)),
         yolo_pre=np.mean(ms('pre')), yolo_inf=np.mean(ms('inf')), yolo_post=np.mean(ms('post')), gpu_span_event=np.mean(ms('gpu_span')),
         decode=dict(mean=np.mean(dec_ms), p50=pct(dec_ms, 50), p95=pct(dec_ms, 95)), mjpeg=np.mean(mj), frame_total_mean=tot_mean,
         yolo_share_pct=np.mean(ms('wall')) / tot_mean * 100, decode_share_pct=np.mean(dec_ms) / tot_mean * 100,
         decode_check_mismatch=mism)
nc = max(acc['crops'], 1)
A['variants'] = {n: dict(zx_ms_per_crop=acc['zx'][n] / nc * 1000, prep_ms_per_crop=acc['prep'][n] / nc * 1000, codes=acc['found'][n],
                         only_this=acc['solo'][n], first_hit=acc['first'][n]) for n in VN}
A['decode_base_ms_per_crop'] = acc['base'] / nc * 1000
A['crops_measured'] = nc
A['crops_with_code_pct'] = acc['crops_ok'] / nc * 100
R['A'] = A
print('\n== A. 단계별 시간 (프레임당 평균, ms) ==')
print(f'MJPEG 복호화(참고) {A["mjpeg"]:.1f} | YOLO 합계 {A["yolo_wall"]["mean"]:.1f} (전처리 {A["yolo_pre"]:.1f} + 추론 {A["yolo_inf"]:.1f} + 후처리 {A["yolo_post"]:.1f}; CUDA Event 구간 {A["gpu_span_event"]:.1f})'
      f' | 해독 {A["decode"]["mean"]:.1f} (프레임당 크롭 {A["crops_per_frame"]:.1f}개, 크롭 0개 프레임 {A["zero_crop_frames_pct"]:.0f}%)')
print(f'YOLO {A["yolo_share_pct"]:.0f}% / 해독 {A["decode_share_pct"]:.0f}% (MJPEG 제외)  | 해독 검증: 앞 15프레임에서 lenet_utils.decode와 결과 불일치 {mism}건')
print(f'{"변형":16s} {"ZXing ms/크롭":>13s} {"전처리 ms/크롭":>14s} {"읽은 코드":>9s} {"이 변형만 읽음":>13s} {"앞에서부터 처음 읽음":>18s}')
for n in VN:
    v = A['variants'][n]
    print(f'{n:16s} {v["zx_ms_per_crop"]:13.2f} {v["prep_ms_per_crop"]:14.2f} {v["codes"]:9d} {v["only_this"]:13d} {v["first_hit"]:18d}')
print(f'공통 전처리(gray+4배 확대) {A["decode_base_ms_per_crop"]:.2f}ms/크롭 | 코드가 읽힌 크롭 {A["crops_with_code_pct"]:.0f}% ({nc}개 중)', flush=True)


# ============ B. GPU 타임라인 (torch.profiler) ============
try:
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i in range(args.prof_frames):
            det.predict(F[(i * 5) % len(F)], **kw)
            torch.cuda.synchronize()
    prof.export_chrome_trace(str(OUT / 'trace.json'))
    ka = list(prof.key_averages())
    dev = lambda e: getattr(e, 'self_device_time_total', None) or getattr(e, 'self_cuda_time_total', 0)
    is_dev = lambda e: 'CUDA' in str(getattr(e, 'device_type', ''))
    kern = sorted([e for e in ka if is_dev(e)], key=lambda e: -dev(e))
    n = args.prof_frames
    gpu_busy = sum(dev(e) for e in kern) / 1000 / n
    cpu_rows = sorted([e for e in ka if not is_dev(e)], key=lambda e: -e.self_cpu_time_total)
    wait = sum(e.self_cpu_time_total for e in ka if any(s in e.key for s in ('Synchronize', 'cudaMemcpy', 'cuMemcpy', 'cudaEventSynchronize'))) / 1000 / n
    B = dict(frames=n, gpu_busy_ms_per_frame=gpu_busy, cpu_sync_wait_ms_per_frame=wait,
             top_kernels=[dict(name=e.key[:90], ms_per_frame=dev(e) / 1000 / n, calls_per_frame=e.count / n) for e in kern[:12]],
             top_cpu=[dict(name=e.key[:70], ms_per_frame=e.self_cpu_time_total / 1000 / n, calls_per_frame=e.count / n) for e in cpu_rows[:10]])
    R['B'] = B
    print(f'\n== B. GPU 타임라인 (프레임 {n}장, YOLO 호출만) ==')
    print(f'GPU 커널·복사 실제 작업 시간 {gpu_busy:.1f}ms/프레임  vs  YOLO 호출 전체 {A["yolo_wall"]["mean"]:.1f}ms → GPU가 일한 비율 {gpu_busy / A["yolo_wall"]["mean"] * 100:.0f}%  | CPU가 동기화·복사 대기한 시간 {wait:.1f}ms')
    print('GPU 시간 상위 커널:')
    for t in B['top_kernels'][:8]:
        print(f'   {t["ms_per_frame"]:6.2f}ms  x{t["calls_per_frame"]:4.1f}  {t["name"]}')
    print('CPU 쪽 상위(자체 시간):')
    for t in B['top_cpu'][:6]:
        print(f'   {t["ms_per_frame"]:6.2f}ms  x{t["calls_per_frame"]:4.1f}  {t["name"]}')
    print(f'타임라인 파일: {OUT / "trace.json"} (perfetto.dev 또는 chrome://tracing에서 열기)', flush=True)
except Exception as e:  # CUPTI가 이 환경에서 안 될 수 있다
    R['B'] = dict(error=repr(e))
    print('\n== B. 실패:', repr(e), flush=True)

# ============ C. 구간별 활용도 (tegrastats + devfreq) ============
GPU_F = Path('/sys/class/devfreq/17000000.gpu/cur_freq')
EMC_F = Path('/sys/class/devfreq/bwmgr/cur_freq')
INA = next(h for h in Path('/sys/class/hwmon').glob('hwmon*') if (h / 'name').read_text().strip() == 'ina3221')


class Mon:
    def __init__(self):
        self.lines, self.gf, self.ef, self.pw, self.stop = [], [], [], [], False
        self.ts = subprocess.Popen(['tegrastats', '--interval', '200'], stdout=subprocess.PIPE, text=True, bufsize=1)
        self.t1 = threading.Thread(target=lambda: [self.lines.append(l) for l in self.ts.stdout], daemon=True)
        self.t2 = threading.Thread(target=self.clk, daemon=True)
        self.t1.start(); self.t2.start()

    def clk(self):
        while not self.stop:
            self.gf.append(int(GPU_F.read_text()) / 1e6); self.ef.append(int(EMC_F.read_text()) / 1e6)
            self.pw.append(int((INA / 'curr1_input').read_text()) * int((INA / 'in1_input').read_text()) / 1e6)
            time.sleep(0.1)

    def end(self):
        self.stop = True; self.ts.terminate(); self.t2.join(); time.sleep(0.2)
        G, C = [], []
        for l in self.lines:
            m, g = re.search(r'CPU \[([^\]]+)\]', l), re.search(r'GR3D_FREQ (\d+)%', l)
            if m and g:
                G.append(int(g.group(1))); C.append([int(x.split('%')[0]) for x in m.group(1).split(',') if 'off' not in x])
        core = [float(np.mean([c[i] for c in C])) for i in range(len(C[0]))] if C else []
        return dict(gpu_util_mean=float(np.mean(G)) if G else None, gpu_util_lt50_pct=float(np.mean([g < 50 for g in G]) * 100) if G else None,
                    cpu_core_mean=[round(x) for x in core], cpu_busiest=max(core) if core else None, cpu_total_mean=float(np.mean(core)) if core else None,
                    gpu_mhz_mean=float(np.mean(self.gf)), gpu_mhz_min=float(np.min(self.gf)), emc_mhz_mean=float(np.mean(self.ef)), emc_mhz_max=float(np.max(self.ef)),
                    power_w_mean=float(np.mean(self.pw)), power_w_max=float(np.max(self.pw)))


# 해독 전용 반복용 크롭: 위에서 쓴 프레임들의 검출 결과
all_crops = []
for f in F[:40]:
    all_crops += crops_of(f, det.predict(f, **kw)[0])
all_crops = all_crops[:80]
dummy = new_acc()
state = dict(i=0)


def yolo_only(i):
    det.predict(F[i % len(F)], **kw)


def decode_only(i):
    idecode(all_crops[i % len(all_crops)], dummy)


def serial_pipeline(i):
    f = F[i % len(F)]
    r = det.predict(f, **kw)[0]
    for c in crops_of(f, r):
        idecode(c, dummy)


R['C'] = {}
print('\n== C. 구간별 활용도 ==')
for name, fn in (('YOLO만 연속', yolo_only), ('해독만 연속(크롭 80개 반복)', decode_only), ('전체 직렬 파이프라인', serial_pipeline)):
    for _ in range(3):
        fn(0)
    torch.cuda.synchronize()
    mon, its, t0 = Mon(), 0, perf()
    while perf() - t0 < args.secs:
        fn(its); its += 1
    torch.cuda.synchronize()
    el = perf() - t0
    c = mon.end(); c['per_s'] = its / el
    R['C'][name] = c
    print(f'{name:26s} {c["per_s"]:5.1f}회/초 | GPU 사용률 평균 {c["gpu_util_mean"]:3.0f}% (50% 미만인 시간 {c["gpu_util_lt50_pct"]:3.0f}%) | CPU 코어별 {c["cpu_core_mean"]} 가장 바쁜 코어 {c["cpu_busiest"]:.0f}% | '
          f'GPU {c["gpu_mhz_mean"]:.0f}MHz(최저 {c["gpu_mhz_min"]:.0f}) EMC {c["emc_mhz_mean"]:.0f}MHz(최대 {c["emc_mhz_max"]:.0f}) | 전력 평균 {c["power_w_mean"]:.1f} 최대 {c["power_w_max"]:.1f}W', flush=True)

(OUT / 'summary.json').write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float))
print('\n결과 폴더:', OUT)
