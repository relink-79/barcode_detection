#!/usr/bin/env python3
"""YOLO 설정을 바꿨을 때(FP16, 입력 크기) 디코딩 결과가 달라지는지 같은 프레임에서 비교한다.
과전류를 줄이는 방법(oc_probe.py가 전력만 잼)이 읽는 코드 수를 해치지 않는지 확인하는 용도.
같은 200프레임(영상 전체에 고르게)에 대해 설정별로: 1D 검출 영역 수, 해독 성공 영역 수, 읽은 고유 코드 수, 기준(FP32@1280) 대비 놓친 코드/새로 읽은 코드.
해독은 yolo_lenet의 decode()(7변형)를 원본 크롭에 적용(LENet 없음 — 측정에서 기여가 거의 없었음). 사용: decode_impact.py [--frames 200]
"""
import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, '/home/jetson/cho/yolo_lenet')
from lenet_utils import decode as ldec  # noqa: E402
from ultralytics import YOLO  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--frames', type=int, default=200)
args = p.parse_args()
VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
YM = '/home/jetson/cho/BarBeR_Models/Saved Models/yolom_640_0.pt'
torch.set_num_threads(1)

cap = cv2.VideoCapture(VIDEO)
idx = np.linspace(30, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 30, args.frames).astype(int)
frames = []
for i in idx:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    ok, f = cap.read()
    frames.append(f)
print(f'프레임 {len(frames)}장 준비', flush=True)

CONFIGS = [('FP32 @1280 (현재, 기준)', False, 1280), ('FP16 @1280', True, 1280), ('FP32 @960', False, 960), ('FP32 @640', False, 640)]
res = {}
for name, half, sz in CONFIGS:
    model = YOLO(YM, task='detect')  # 설정마다 새 인스턴스 (FP16 전환이 섞이지 않도록)
    model.predict(frames[0], imgsz=sz, conf=0.25, iou=0.7, rect=False, device='cuda', half=half, verbose=False)
    t0 = time.perf_counter()
    regions = decoded = 0
    codes = {}
    yolo_ms = []
    for k, f in enumerate(frames):
        a = time.perf_counter()
        r = model.predict(f, imgsz=sz, conf=0.25, iou=0.7, rect=False, device='cuda', half=half, verbose=False)[0]
        yolo_ms.append((time.perf_counter() - a) * 1000)
        H, W = f.shape[:2]
        for box, cid in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.cls.cpu().tolist()):
            if r.names[int(cid)] != '1D':
                continue
            x1, y1, x2, y2 = [round(v, 2) for v in box]
            a_, b_ = max(0, math.floor(x1) - 20), max(0, math.floor(y1) - 20)
            c_, d_ = min(W, math.ceil(x2) + 20), min(H, math.ceil(y2) + 20)
            if c_ <= a_ or d_ <= b_:
                continue
            regions += 1
            found, _, _ = ldec(f[b_:d_, a_:c_].copy(), (d_ - b_, c_ - a_, 3))
            decoded += bool(found)
            for c in found:
                codes.setdefault((c['format'], c['text']), k)
    res[name] = dict(regions=regions, decoded=decoded, codes=codes, yolo_ms=float(np.median(yolo_ms)), wall=time.perf_counter() - t0)
    print(f'{name:26s} 1D 영역 {regions:4d} | 해독 성공 {decoded:4d} ({decoded / max(regions, 1) * 100:4.1f}%) | 고유 코드 {len(codes):3d} | YOLO 중앙값 {res[name]["yolo_ms"]:.0f}ms', flush=True)
    del model
    torch.cuda.empty_cache()

base = set(res[CONFIGS[0][0]]['codes'])
lines = ['', f'기준 = {CONFIGS[0][0]} (같은 {len(frames)}프레임)', f'{"설정":26s} {"고유 코드":>8s} {"기준만 읽음(놓친 것)":>20s} {"이 설정만 읽음":>14s} {"해독 영역":>10s} {"YOLO ms":>8s}']
for name, _, _ in CONFIGS:
    s = set(res[name]['codes'])
    lines.append(f'{name:26s} {len(s):8d} {len(base - s):20d} {len(s - base):14d} {res[name]["decoded"]:10d} {res[name]["yolo_ms"]:8.0f}')
print('\n'.join(lines))
out = Path(__file__).parent / 'results' / f'decode-impact-{datetime.now():%Y%m%d-%H%M%S}'
out.mkdir(parents=True)
(out / 'summary.txt').write_text('\n'.join(lines) + '\n')
(out / 'codes.json').write_text(json.dumps({n: [[f_, t_, k_] for (f_, t_), k_ in v['codes'].items()] for n, v in res.items()}, ensure_ascii=False))
print('결과 폴더:', out)
