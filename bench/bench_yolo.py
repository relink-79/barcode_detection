#!/usr/bin/env python3
"""YOLO 추론 속도 측정. .pt / .engine / .onnx 모두 같은 방식으로 비교한다.

사용: bench_yolo.py <모델> --imgsz 480 [--video 영상] [--frames 300]
영상 디코딩 시간은 제외하고 ultralytics의 전처리/추론/후처리 시간만 잰다.
"""
import argparse
import statistics
import time

import cv2
from ultralytics import YOLO

# 기준 영상: 11/26 저녁 촬영본 중 가장 길고 선명한 것 (145초, 4337프레임, 1920x1080 30fps)
# 이전(11/20 샘플 영상) 수치와는 영상이 달라 검출 수를 직접 비교할 수 없다.
DEFAULT_VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('--imgsz', type=int, required=True)
p.add_argument('--video', default=DEFAULT_VIDEO)
p.add_argument('--frames', type=int, default=300, help='영상에서 균등 간격으로 뽑을 프레임 수')
p.add_argument('--conf', type=float, default=0.20)
p.add_argument('--device', default='0')
args = p.parse_args()

if 'et_cuda' in args.model:
    import et_cuda_patch  # noqa: F401  (ExecuTorch CUDA 모델의 .ptd 로딩 보정)

model = YOLO(args.model)
kw = dict(imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)
if args.model.endswith('.pt'):
    kw['quantize'] = 16  # scanner.py와 동일한 FP16 설정

cap = cv2.VideoCapture(args.video)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
stride = max(total // args.frames, 1)

# 워밍업: 첫 프레임으로 10회 (CUDA 초기화/엔진 로드 시간 제외)
ok, first = cap.read()
for _ in range(10):
    model.predict(first, **kw)

pre, inf, post, wall, dets, with_det = [], [], [], [], 0, 0
i = 0
while len(wall) < args.frames:
    ok, frame = cap.read()
    if not ok:
        break
    i += 1
    if i % stride:
        continue
    t = time.perf_counter()
    r = model.predict(frame, **kw)[0]
    wall.append((time.perf_counter() - t) * 1000)
    pre.append(r.speed['preprocess']); inf.append(r.speed['inference']); post.append(r.speed['postprocess'])
    n = len(r.boxes); dets += n; with_det += n > 0

m = lambda x: statistics.mean(x)
med = statistics.median(wall)
print(f'{args.model.split("/")[-1]:24s} imgsz={args.imgsz} frames={len(wall)} | '
      f'pre {m(pre):5.1f} inf {m(inf):5.1f} post {m(post):5.1f} ms | '
      f'호출 전체 중앙값 {med:5.1f} ms (≈{1000/med:4.0f} FPS) p95 {sorted(wall)[int(len(wall)*.95)-1]:5.1f} ms | '
      f'검출 {dets} / 검출 프레임 {with_det}')
