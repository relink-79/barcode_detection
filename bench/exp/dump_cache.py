"""E0 캐시 덤프: 영상의 모든 프레임에 대해 (1) 전역 이동량(phase correlation), (2) YOLO 바코드 박스, (3) 박스별 7변형 해독 결과(zxing 좌표 포함)와 변형별 소요시간을 저장한다.
이후 모든 정책(전부 해독 / Track-ID 캐시 / SlotMap 건너뛰기 / 적응형 3변형→7변형)을 같은 입력으로 결정론적으로 재생 비교하기 위한 공통 입력이다. 이 스크립트는 기존 파일을 수정하지 않는다.

설정은 expbench.py 의 TRT FP16 기준 실험(video_trt_fp16)과 같다: YOLO imgsz 960, conf 0.25, iou 0.7, '1D' 클래스, 크롭 여백 20,
해독은 decoders.Decoder 와 같은 7변형(LinearCodes, rotate/downscale/invert 켬). 다만 변형을 하나씩 따로 호출해 변형별 결과·시간을 기록한다(early exit 없음).
실시간 하네스와 달리 프레임을 버리지 않고 전부 처리한다(순차 처리, 해독 시간은 단일 스레드 기준).

산출물 (<out>/<영상 이름>/):
  frames.jsonl  프레임당 1줄: k, dx, dy, resp, sharp, det_ms, boxes[{b, conf, crop, prep_ms, v{변형: {ms, r[[text, format, [x0,y0,..x3,y3]]]}}}]
                dx,dy = 직전 프레임 대비 화면 내용 이동량(원본 해상도 px, 480x270 에서 계산 후 x4; motion_profile.py 와 같은 정의), 첫 프레임은 0
                폴리곤 좌표는 원본 프레임 좌표계(크롭 오프셋·변형 배율 보정 후), 순서는 top_left, top_right, bottom_right, bottom_left
  meta.json     입력·설정·버전·집계(프레임·박스 수, 총 시간)

사용: venv-lab/bin/python exp/dump_cache.py [--video PATH] [--model PATH] [--out DIR] [--max-frames N]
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
import zxingcpp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decoders import ALL, GH, LA  # noqa: E402

BENCH = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument('--video', default='/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi')
p.add_argument('--model', default=str(BENCH / 'engines/yolom_960_fp16.engine'))
p.add_argument('--out', default=str(BENCH / 'results/slot_cache'))
p.add_argument('--imgsz', type=int, default=960)
p.add_argument('--conf', type=float, default=0.25)
p.add_argument('--iou', type=float, default=0.7)
p.add_argument('--margin', type=int, default=20)
p.add_argument('--max-frames', type=int, default=0, help='0 = 전체')
args = p.parse_args()

FMT = zxingcpp.BarcodeFormat.LinearCodes
ZKW = dict(try_rotate=True, try_downscale=True, try_invert=True, return_errors=False)  # Decoder 기본값과 동일
SCALE = {'color': 1, 'gray': 1, 'gray_4x': 4, 'gray_4x_global': 4, 'clahe_4x': 4, 'otsu_4x': 4, 'unsharp_4x': 4}
CLAHE = cv2.createCLAHE(2.0, (8, 8))


def decode_variants(crop, ox, oy):
    """한 크롭을 7변형으로 각각 해독 → (shared 전처리 ms, {변형: {ms, r}}). 4x 변형이 공유하는 gray/4x 리사이즈는 prep_ms 로 따로 잰다."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    target = cv2.resize(gray, (crop.shape[1] * 4, crop.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
    prep = (time.perf_counter() - t0) * 1000
    build = dict(color=lambda: (crop, LA), gray=lambda: (gray, LA), gray_4x=lambda: (target, LA), gray_4x_global=lambda: (target, GH),
                 clahe_4x=lambda: (CLAHE.apply(target), LA),
                 otsu_4x=lambda: (cv2.threshold(target, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1], LA),
                 unsharp_4x=lambda: (cv2.addWeighted(target, 1.6, cv2.GaussianBlur(target, (0, 0), 1), -0.6, 0), LA))
    out = {}
    for name in ALL:
        t = time.perf_counter()
        img, binarizer = build[name]()
        res, s = [], SCALE[name]
        for c in zxingcpp.read_barcodes(np.ascontiguousarray(img), formats=FMT, binarizer=binarizer, **ZKW):
            if not c.valid or not c.text:
                continue
            q = c.position
            pts = [round(v, 1) for pt in (q.top_left, q.top_right, q.bottom_right, q.bottom_left) for v in (pt.x / s + ox, pt.y / s + oy)]
            res.append([c.text, str(c.format), pts])
        out[name] = dict(ms=round((time.perf_counter() - t) * 1000, 2), r=res)
    return round(prep, 2), out


import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

torch.set_num_threads(1)
det = YOLO(args.model, task='detect')
kw = dict(imgsz=args.imgsz, conf=args.conf, iou=args.iou, rect=False, device='cuda', verbose=False)

cap = cv2.VideoCapture(args.video)
NTOT = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
SRC_FPS = cap.get(cv2.CAP_PROP_FPS)
N = min(NTOT, args.max_frames) if args.max_frames else NTOT
ok, first = cap.read()
H, W = first.shape[:2]
for _ in range(5):
    det.predict(first, **kw)
for _ in range(3):
    decode_variants(first[300:500, 600:1200], 600, 300)
torch.cuda.synchronize()  # 프레임 0 은 이미 읽었으므로 되감지 않는다(루프에서 first 를 재사용, 이후 cap.read() 는 프레임 1부터)

out_dir = Path(args.out) / Path(args.video).stem
out_dir.mkdir(parents=True, exist_ok=True)
meta = dict(video=args.video, frames_total=NTOT, frames_requested=N, fps=SRC_FPS, width=W, height=H, model=args.model, imgsz=args.imgsz,
            conf=args.conf, iou=args.iou, margin=args.margin, variants=ALL, started=datetime.now().isoformat(timespec='seconds'),
            motion=dict(size=[480, 270], interp='INTER_AREA', window='hanning', scale_to_full=4, convention='row k = shift of frame k relative to frame k-1'),
            versions=dict(zxingcpp=__import__('importlib.metadata').metadata.version('zxing-cpp'), cv2=cv2.__version__, torch=torch.__version__),
            note='per-variant ms measured sequentially, single thread, no frame dropping; prep_ms = gray + 4x resize shared by the 4x variants')

prev, win, k = None, None, 0
n_boxes = n_jobs = 0
t_start = time.time()
dec_ms = det_ms_sum = 0.0
with open(out_dir / 'frames.jsonl', 'w') as fh:
    while k < N:
        ok, frame = (True, first) if k == 0 else cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
        sharp = float(cv2.Laplacian(g, cv2.CV_32F).var())
        dx = dy = resp = 0.0
        if prev is not None:
            (dx, dy), resp = cv2.phaseCorrelate(prev, g, win)
            dx, dy = dx * 4, dy * 4
        prev = g

        t0 = time.perf_counter()
        r = det.predict(frame, **kw)[0]
        xyxy, cls, cf = r.boxes.xyxy.cpu().tolist(), r.boxes.cls.cpu().tolist(), r.boxes.conf.cpu().tolist()
        d_ms = (time.perf_counter() - t0) * 1000
        det_ms_sum += d_ms
        boxes = []
        for b, c_, conf in zip(xyxy, cls, cf):
            if r.names[int(c_)] != '1D':
                continue
            x1, y1, x2, y2 = [round(v, 2) for v in b]
            a, bb, c, d = max(0, math.floor(x1) - args.margin), max(0, math.floor(y1) - args.margin), min(W, math.ceil(x2) + args.margin), min(H, math.ceil(y2) + args.margin)
            item = dict(b=[round(v, 1) for v in b], conf=round(conf, 3), crop=[a, bb, c, d])
            if c > a and d > bb:
                item['prep_ms'], item['v'] = decode_variants(frame[bb:d, a:c].copy(), a, bb)
                dec_ms += item['prep_ms'] + sum(v['ms'] for v in item['v'].values())
                n_jobs += 1
            boxes.append(item)
        n_boxes += len(boxes)
        fh.write(json.dumps(dict(k=k, dx=round(dx, 2), dy=round(dy, 2), resp=round(resp, 3), sharp=round(sharp, 1), det_ms=round(d_ms, 1), boxes=boxes),
                            separators=(',', ':')) + '\n')
        k += 1
        if k % 100 == 0:
            el = time.time() - t_start
            print(f'{k}/{N} frames | boxes {n_boxes} | {el:.0f}s elapsed, ETA {el / k * (N - k):.0f}s', flush=True)

meta.update(frames_done=k, boxes=n_boxes, decode_jobs=n_jobs, decode_ms_total=round(dec_ms), detect_ms_mean=round(det_ms_sum / max(k, 1), 1),
            decode_ms_per_job=round(dec_ms / max(n_jobs, 1), 1), elapsed_s=round(time.time() - t_start), finished=datetime.now().isoformat(timespec='seconds'))
(out_dir / 'meta.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False))
print(json.dumps(meta, ensure_ascii=False))
