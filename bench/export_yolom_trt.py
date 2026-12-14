#!/usr/bin/env python3
"""yolom_640_0.pt → TensorRT 엔진(입력 960 고정, 배치 1). 사용자 모델 폴더를 건드리지 않도록 .pt를 engines/로 복사해서 거기서 변환한다.
사용: export_yolom_trt.py --prec fp16|fp32 [--imgsz 960]
변환 직후 같은 프레임 몇 장에서 .pt(FP32)와 엔진의 검출 수를 비교해 엔진이 멀쩡한지 확인한다.
(변환은 메모리를 많이 쓴다 → 호출하는 쪽에서 systemd-run MemoryMax + choom, run_trt960.sh 참고)
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument('--prec', choices=['fp16', 'fp32'], required=True)
p.add_argument('--imgsz', type=int, default=960)
p.add_argument('--workspace', type=float, default=2.0, help='TensorRT 빌더 작업 메모리 상한(GiB)')
args = p.parse_args()

ENG = Path(__file__).parent / 'engines'
SRC = Path('/home/jetson/cho/BarBeR_Models/Saved Models/yolom_640_0.pt')
PT = ENG / 'yolom_640_0.pt'
OUT = ENG / f'yolom_{args.imgsz}_{args.prec}.engine'
if not PT.exists():
    shutil.copy2(SRC, PT)

t0 = time.time()
model = YOLO(str(PT), task='detect')
made = model.export(format='engine', imgsz=args.imgsz, batch=1, dynamic=False, simplify=True, workspace=args.workspace,
                    quantize=16 if args.prec == 'fp16' else 32, device=0, verbose=False)
Path(made).replace(OUT)
print(f'엔진 생성: {OUT} ({OUT.stat().st_size / 1e6:.1f}MB, {time.time() - t0:.0f}초)', flush=True)

# 검증: 같은 프레임 6장에서 .pt(FP32)와 엔진의 검출 수·클래스 비교
cap = cv2.VideoCapture('/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi')
ref, eng = YOLO(str(PT), task='detect'), YOLO(str(OUT), task='detect')
kw = dict(imgsz=args.imgsz, conf=0.25, iou=0.7, rect=False, device='cuda', verbose=False)
for i in np.linspace(900, 4200, 6).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    ok, f = cap.read()
    a, b = ref.predict(f, **kw)[0], eng.predict(f, **kw)[0]
    print(f'프레임 {i}: .pt {len(a.boxes)}개 / 엔진 {len(b.boxes)}개', flush=True)
