#!/usr/bin/env python3
"""BarBeR .pt(YOLO 또는 RT-DETR) → TensorRT FP16 엔진(입력 크기 고정, 배치 1). export_yolom_trt.py 의 범용판.
사용: export_trt.py "<.pt 경로>" --imgsz 480 [--prec fp16|fp32]  →  engines/<파일명>_<prec>.engine
사용자 모델 폴더를 건드리지 않도록 .pt를 engines/ 로 복사해서 거기서 변환한다.
변환 직후 같은 프레임 6장에서 .pt(FP32)와 엔진의 검출 수를 비교해 엔진이 멀쩡한지 확인한다.
(변환은 메모리를 많이 쓴다 → 호출하는 쪽에서 메모리 상한 + choom, run_trt_rtdetr.sh 참고)
"""
import argparse
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import RTDETR, YOLO

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('--imgsz', type=int, required=True)
p.add_argument('--prec', choices=['fp16', 'fp32'], default='fp16')
p.add_argument('--workspace', type=float, default=2.0, help='TensorRT 빌더 작업 메모리 상한(GiB)')
args = p.parse_args()

ENG = Path(__file__).parent / 'engines'
SRC = Path(args.model)
PT = ENG / f'{SRC.stem}_{args.imgsz}.pt'  # export_formats.py 와 같은 이름 규칙 (같은 모델을 다른 입력 크기로 내보내도 겹치지 않음)
OUT = ENG / f'{SRC.stem}_{args.imgsz}_{args.prec}.engine'
if not PT.exists():
    shutil.copy2(SRC, PT)

# RT-DETR 은 전용 predictor 가 필요해서 RTDETR 클래스로 연다 (YOLO 클래스로 열면 후처리가 맞지 않는다)
# RTDETR() 는 task 인자를 받지 않는다 (YOLO() 만 task='detect' 로 열 수 있음)
is_detr = 'rtdetr' in SRC.name.lower()
Net = (lambda path: RTDETR(path)) if is_detr else (lambda path: YOLO(path, task='detect'))

t0 = time.time()
model = Net(str(PT))
made = model.export(format='engine', imgsz=args.imgsz, batch=1, dynamic=False, simplify=True, workspace=args.workspace,
                    quantize=16 if args.prec == 'fp16' else 32, device=0, verbose=False)
Path(made).replace(OUT)
print(f'엔진 생성: {OUT} ({OUT.stat().st_size / 1e6:.1f}MB, {time.time() - t0:.0f}초)', flush=True)

# 검증: 같은 프레임 6장에서 .pt(FP32)와 엔진의 검출 수 비교
cap = cv2.VideoCapture('/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi')
ref, eng = Net(str(PT)), Net(str(OUT))
kw = dict(imgsz=args.imgsz, conf=0.25, iou=0.7, rect=False, device='cuda', verbose=False)  # rect=False: .pt 도 엔진과 같은 정사각 입력으로
for i in np.linspace(900, 4200, 6).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    ok, f = cap.read()
    a, b = ref.predict(f, **kw)[0], eng.predict(f, **kw)[0]
    print(f'프레임 {i}: .pt {len(a.boxes)}개 / 엔진 {len(b.boxes)}개', flush=True)
