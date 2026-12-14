#!/usr/bin/env python3
"""JPEG(MJPEG) 복호화 비교: CPU vs GPU(nvJPEG) vs 하드웨어(GStreamer nvjpegdec).
같은 1080p JPEG으로 프레임당 벽시계 시간과 CPU 사용 시간(프로세스 CPU time)을 잰다.
카메라(/dev/video0)가 비어 있으면 실제 카메라 MJPEG 프레임으로도 시험한다.
사용: venv-lab/bin/python jpeg_decode_test.py
"""
import os
import resource
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from torchvision.io import decode_jpeg, ImageReadMode

VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
N, ITER = 30, 150
tmp = Path(tempfile.mkdtemp(prefix='jpegtest-', dir='/tmp/claude-1000/-home-jetson-cho/76582ba6-10c5-48fe-ae7b-fbb7eff41cf2/scratchpad'))

# ---- 1) 시험용 JPEG 준비: 영상 프레임을 q90 JPEG으로 재인코딩 ----
cap = cv2.VideoCapture(VIDEO)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
jpgs = []
for i in np.linspace(30, total - 30, N).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    ok, f = cap.read()
    jpgs.append(cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    (tmp / f'f{len(jpgs) - 1:03d}.jpg').write_bytes(jpgs[-1])
print(f'시험 JPEG {N}장, 1920x1080, 평균 {st.mean(len(j) for j in jpgs) / 1024:.0f}KB (q90 재인코딩)')


def bench(name, fn, per=1, sync=False):
    """fn 1회 호출이 per장을 처리하면 장당 시간으로 환산한다."""
    for k in range(10):
        fn(k)
    if sync:
        torch.cuda.synchronize()
    w0, c0 = time.perf_counter(), time.process_time()
    for k in range(ITER):
        fn(k)
    if sync:
        torch.cuda.synchronize()
    w, c = (time.perf_counter() - w0) / ITER * 1000 / per, (time.process_time() - c0) / ITER * 1000 / per
    print(f'  {name:46s} 벽시계 {w:6.2f}ms  CPU시간 {c:6.2f}ms  ({1000 / w:5.0f}장/초)')
    return w, c


def run_set(label, blobs):
    print(f'[{label}]')
    arrs = [np.frombuffer(b, np.uint8) for b in blobs]
    tens = [torch.frombuffer(bytearray(b), dtype=torch.uint8) for b in blobs]
    bench('CPU  cv2.imdecode (BGR)', lambda k: cv2.imdecode(arrs[k % len(arrs)], cv2.IMREAD_COLOR))
    bench('CPU  cv2.imdecode (그레이만)', lambda k: cv2.imdecode(arrs[k % len(arrs)], cv2.IMREAD_GRAYSCALE))
    bench('CPU  torchvision decode_jpeg', lambda k: decode_jpeg(tens[k % len(tens)], device='cpu'))
    try:
        bench('GPU  torchvision nvJPEG (GPU에 둔 채)', lambda k: decode_jpeg(tens[k % len(tens)], device='cuda'), sync=True)
        bench('GPU  nvJPEG + CPU로 다시 가져오기(.cpu())', lambda k: decode_jpeg(tens[k % len(tens)], device='cuda').cpu(), sync=True)
        bench('GPU  nvJPEG 배치 8장 (장당 환산)', lambda k: decode_jpeg([tens[(k + j) % len(tens)] for j in range(8)], device='cuda'), per=8, sync=True)
        # 정확도: CPU 결과와 비교
        a = cv2.cvtColor(cv2.imdecode(arrs[0], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(int)
        b = decode_jpeg(tens[0], device='cuda').permute(1, 2, 0).cpu().numpy().astype(int)
        print(f'  (GPU와 CPU 결과 평균 절대 차이 {np.abs(a - b).mean():.2f} / 255)')
    except Exception as e:  # noqa: BLE001
        print(f'  GPU nvJPEG 실패: {type(e).__name__}: {str(e)[:150]}')


def gst(decoder, nbuf):
    cmd = ['gst-launch-1.0', '-q', 'multifilesrc', f'location={tmp}/f%03d.jpg', 'loop=true', f'num-buffers={nbuf}',
           'caps=image/jpeg,framerate=(fraction)1000/1', '!', 'jpegparse', '!', *decoder.split(), '!', 'fakesink', 'sync=false']
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    w = time.perf_counter() - t
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    return w, (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime), p.returncode, p.stderr.strip()[:200]


def run_gst():
    print('[GStreamer 파이프라인 (multifilesrc → 디코더 → fakesink)]')
    for name, dec in (('CPU  jpegdec', 'jpegdec'), ('HW   nvjpegdec', 'nvjpegdec')):
        w1, c1, rc1, e1 = gst(dec, 30)
        w2, c2, rc2, e2 = gst(dec, 330)
        if rc1 or rc2:
            print(f'  {name:46s} 실패 rc={rc1 or rc2}: {(e1 or e2)[:160]}')
            continue
        per_w, per_c = (w2 - w1) / 300 * 1000, (c2 - c1) / 300 * 1000
        print(f'  {name:46s} 벽시계 {per_w:6.2f}ms  CPU시간 {per_c:6.2f}ms  ({1000 / per_w:5.0f}장/초)')


run_set('영상 프레임을 q90으로 재인코딩한 JPEG', jpgs)
run_gst()

# ---- 2) 실제 카메라 MJPEG 프레임 (가능할 때만) ----
print('[실제 카메라 MJPEG 프레임]')
try:
    cam = cv2.VideoCapture('/dev/video0', cv2.CAP_V4L2)
    if not cam.isOpened():
        raise RuntimeError('카메라를 열 수 없음 (다른 앱이 사용 중이거나 연결 문제)')
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1920); cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080); cam.set(cv2.CAP_PROP_FPS, 30)
    cam.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # 압축된 JPEG 바이트를 그대로 받는다
    raw = []
    for _ in range(40):
        ok, f = cam.read()
        if ok and f is not None and f.ndim <= 2 and f.size > 1000 and bytes(f.ravel()[:2]) == b'\xff\xd8':
            raw.append(bytes(f.ravel()))
    cam.release()
    if len(raw) < 10:
        raise RuntimeError(f'원시 MJPEG 프레임을 못 받음 ({len(raw)}장)')
    has_dht = [b'\xff\xc4' in r[:700] for r in raw]
    print(f'  받은 프레임 {len(raw)}장, 평균 {st.mean(len(r) for r in raw) / 1024:.0f}KB, 허프만 테이블(DHT) 포함 {sum(has_dht)}/{len(raw)}장')
    run_set('카메라 원본 MJPEG', raw[:30])
except Exception as e:  # noqa: BLE001
    print(f'  건너뜀: {type(e).__name__}: {str(e)[:150]}')
print('임시 파일:', tmp)
