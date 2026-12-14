#!/usr/bin/env python3
"""nd5 하드웨어 마이크로벤치: 1080p 한 장에 대한 전처리 연산(gray, 축소, Sobel, 임계, 닫힘)을
 ① OpenCV 최적화 끔(스칼라) ② OpenCV 최적화 켬(ARM NEON 등) ③ CUDA(torch) 로 재서 비교한다. + OpenCV 빌드의 SIMD/CUDA 지원 여부.
사용: venv-lab/bin/python exp/hw_micro.py   (측정 중 다른 작업 금지)
"""
import re
import time

import cv2
import numpy as np

cv2.setNumThreads(1)  # 코어 수 효과를 빼고 SIMD 효과만 보려고 1스레드
VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, 1500)
frame = cap.read()[1]
H, W = frame.shape[:2]
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
small = cv2.resize(gray, (960, 540), interpolation=cv2.INTER_AREA)
K = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
bw = (small > small.mean()).astype(np.uint8) * 255

OPS = {
    'BGR→gray (1080p)': lambda: cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
    'resize 1080p→960 (AREA)': lambda: cv2.resize(gray, (960, 540), interpolation=cv2.INTER_AREA),
    'Sobel x+y (960)': lambda: (cv2.Sobel(small, cv2.CV_16S, 1, 0), cv2.Sobel(small, cv2.CV_16S, 0, 1)),
    'threshold Otsu (960)': lambda: cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU),
    'closing 25x5 (960)': lambda: cv2.morphologyEx(bw, cv2.MORPH_CLOSE, K),
    'bicubic ×2 (1080p)': lambda: cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
}


def bench(fn, n=30, warm=3):
    for _ in range(warm):
        fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1000


info = cv2.getBuildInformation()
print('OpenCV', cv2.__version__)
for key in ('CPU_BASELINE', 'CPU_DISPATCH', 'NEON', 'Parallel framework', 'CUDA'):
    m = re.search(rf'^\s*{re.escape(key)}[^\n]*', info, re.M)
    print('  ', m.group(0).strip() if m else f'{key}: (빌드 정보에 없음)')
print('   cv2.cuda 장치 수:', cv2.cuda.getCudaEnabledDeviceCount() if hasattr(cv2, 'cuda') else '모듈 없음')

res = {}
for opt in (False, True):
    cv2.setUseOptimized(opt)
    for name, fn in OPS.items():
        res.setdefault(name, {})['opt' if opt else 'scalar'] = bench(fn)
cv2.setUseOptimized(True)

try:
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(frame).cuda()
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device='cuda')[None, None]

    def sync(f):
        def g():
            r = f()
            torch.cuda.synchronize()
            return r
        return g
    g32 = (0.114 * t[..., 0] + 0.587 * t[..., 1] + 0.299 * t[..., 2]).float()[None, None]
    sm = F.interpolate(g32, size=(540, 960), mode='area')
    bwt = (sm > sm.mean()).float()
    cuda_ops = {
        'BGR→gray (1080p)': lambda: (0.114 * t[..., 0] + 0.587 * t[..., 1] + 0.299 * t[..., 2]),
        'resize 1080p→960 (AREA)': lambda: F.interpolate(g32, size=(540, 960), mode='area'),
        'Sobel x+y (960)': lambda: (F.conv2d(sm, kx, padding=1), F.conv2d(sm, kx.transpose(2, 3), padding=1)),
        'threshold Otsu (960)': lambda: (sm > sm.mean() + 2 * sm.std()),
        'closing 25x5 (960)': lambda: -F.max_pool2d(-F.max_pool2d(bwt, (5, 25), stride=1, padding=(2, 12)), (5, 25), stride=1, padding=(2, 12)),
        'bicubic ×2 (1080p)': lambda: F.interpolate(g32, scale_factor=2, mode='bicubic'),
    }
    for name, fn in cuda_ops.items():
        res[name]['cuda'] = bench(sync(fn))
    res['업로드 1080p BGR (호스트→GPU)'] = {'cuda': bench(lambda: torch.from_numpy(frame).cuda())}
    res['결과 마스크 960x540 (GPU→호스트)'] = {'cuda': bench(lambda: (bwt[0, 0] > 0.5).to(torch.uint8).cpu().numpy())}
except Exception as e:  # CUDA 가 없거나 실패해도 CPU 결과는 보여준다
    print('CUDA 마이크로벤치 건너뜀:', e)

print(f'\n{"연산":34s}{"CPU 스칼라":>12}{"CPU 최적화":>12}{"CUDA":>10}   (ms, 1스레드)')
for name, d in res.items():
    f = lambda k: f'{d[k]:.2f}' if k in d else '-'
    print(f'{name:34s}{f("scalar"):>12}{f("opt"):>12}{f("cuda"):>10}')
