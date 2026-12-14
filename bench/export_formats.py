#!/usr/bin/env python3
"""BarBeR .pt(YOLO 또는 RT-DETR)를 추론 엔진별 형식으로 내보낸다. (TensorRT 는 export_trt.py)
사용: export_formats.py "<.pt 경로>" --imgsz 960 --fmt onnx|et-xnnpack|et-cuda

  onnx        → engines/<이름>_<imgsz>.onnx           FP16, 배치 1, 크기 고정  (ONNX Runtime 용: CUDA EP / TensorRT EP)
  et-xnnpack  → engines/<이름>_<imgsz>_executorch_model/   FP32, CPU 전용 (ExecuTorch XNNPACK)
  et-cuda     → engines/<이름>_<imgsz>_et_cuda/             ExecuTorch CUDA 백엔드 (.pte + .ptd), export_et_cuda.py 호출

사용자 모델 폴더를 건드리지 않도록 .pt를 engines/<이름>_<imgsz>.pt 로 복사해서 거기서 내보낸다
(이름에 imgsz 를 붙여서 같은 모델을 다른 입력 크기로 내보내도 파일이 겹치지 않는다).
변환은 메모리를 많이 쓴다 → 호출하는 쪽에서 메모리 상한 + choom (run_engines.sh 참고).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('YOLO_AUTOINSTALL', 'False')
from ultralytics import RTDETR, YOLO  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('--imgsz', type=int, required=True)
p.add_argument('--fmt', choices=['onnx', 'et-xnnpack', 'et-cuda'], required=True)
p.add_argument('--et-opts', default='lowmem', help='et-cuda 전용: export_et_cuda.py 옵션 (noautotune 은 convolution 모델에서 실패함)')
args = p.parse_args()

ENG = Path(__file__).parent / 'engines'
SRC = Path(args.model)
PT = ENG / f'{SRC.stem}_{args.imgsz}.pt'
if not PT.exists():
    shutil.copy2(SRC, PT)

# RT-DETR 은 RTDETR 클래스, YOLO 는 task='detect' 로 연다 (RTDETR() 는 task 인자를 받지 않는다)
Net = RTDETR if 'rtdetr' in SRC.name.lower() else (lambda path: YOLO(path, task='detect'))

t0 = time.time()
if args.fmt == 'onnx':
    made = Net(str(PT)).export(format='onnx', imgsz=args.imgsz, batch=1, dynamic=False, simplify=True,
                               quantize=16, device=0, verbose=False)
elif args.fmt == 'et-xnnpack':
    made = Net(str(PT)).export(format='executorch', imgsz=args.imgsz, device='cpu', verbose=False)
else:  # et-cuda: noautotune 으로 내보내면 convolution 이 Triton 이 아닌 ATen 폴백(aoti_torch_cuda_convolution)으로 빠지는데
    #        ExecuTorch 1.6.0 CUDA 백엔드에 그 폴백 커널이 없어 변환이 실패한다 → CNN(YOLO, RT-DETR 백본)은 autotune 을 켠 채(기본) 변환한다.
    subprocess.run([sys.executable, str(Path(__file__).parent / 'export_et_cuda.py'), str(PT), str(args.imgsz),
                    *args.et_opts.split()], check=True)
    made = ENG / f'{PT.stem}_et_cuda'
print(f'생성: {made} ({time.time() - t0:.0f}초)', flush=True)
