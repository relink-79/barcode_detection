#!/usr/bin/env python3
"""실시간(카메라 흉내) 파이프라인 측정: 영상을 N fps로 흘려보내며 운영 코드(scanner.py의 BarcodeScanner.decode)를
수정 없이 그대로 호출해서 YOLO / ZXing / 서가 OCR 시간, 건너뛴 프레임, 읽은 바코드 수, 온도·전력을 함께 잰다.

예) realtime_decode.py engines/yolon_480_2.engine --imgsz 480 --fps 30 --tag rt-trt-n480
    realtime_decode.py engines/yolon_480_2.engine --imgsz 480 --fps 0  --tag rt-trt-n480-free   (제한 없이 전 프레임)

--fps N  : 영상을 N fps로 흘려보낸다. 처리가 느리면 최신 프레임만 처리하고 나머지는 건너뛴다(카메라와 동일).
--fps 0  : 제한 없이 모든 프레임을 순서대로 처리한다(건너뜀 없음).
운영 코드의 기본값과 같게 enhance(재시도 전처리)는 끄고 신뢰도 0.20을 쓴다. scanner.py는 import만 하고 수정하지 않는다.
"""
import argparse
import json
import re
import statistics as st
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import zxingcpp

APP = '/home/jetson/cho/barcode-reader'
LENET = '/home/jetson/cho/yolo_lenet'
from ultralytics import YOLO  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('--imgsz', type=int, required=True)
p.add_argument('--fps', type=float, default=30)
p.add_argument('--device', default='0')
p.add_argument('--video', default=f'{APP}/video/camera-20261126-204150-617198.avi')
p.add_argument('--max-seconds', type=float, default=0, help='영상 앞부분 N초만 사용 (0=전체)')
p.add_argument('--enhance', action='store_true', help='운영 코드의 재시도 전처리 켜기 (기본 꺼짐, 앱 기본값과 동일)')
p.add_argument('--conf', type=float, default=None, help='신뢰도 (기본: app 0.20, lenet 0.25 — 각 코드의 기본값)')
p.add_argument('--no-ocr', action='store_true', help='실험용: 서가 OCR(tesseract) 단계 끄기')
p.add_argument('--pipeline', choices=('app', 'lenet'), default='app',
               help='app: 운영 scanner.py / lenet: yolo_lenet(YOLO → ZXing 7변형 → 실패 시 LENet 복원 후 재해독)')
p.add_argument('--lenet-weights', default='/home/jetson/cho/weights/lenet/LENet.pth')
p.add_argument('--no-lenet', action='store_true',
               help='lenet 파이프라인에서 LENet 복원과 그 뒤 재해독을 뺀다 (모델도 올리지 않음). 나머지(YOLO·크롭·7변형 해독)는 그대로')
p.add_argument('--iou', type=float, default=0.7, help='lenet 파이프라인의 NMS IoU (yolo_lenet 기본값)')
p.add_argument('--cooldown', type=float, default=52)
p.add_argument('--tag', default='rt')
args = p.parse_args()
if args.conf is None:
    args.conf = 0.25 if args.pipeline == 'lenet' else 0.20
if 'et_cuda' in args.model:
    import et_cuda_patch  # noqa: F401

if args.pipeline == 'app':
    cv2.setNumThreads(2)  # 앱(main)과 동일 (lenet 파이프라인은 yolo_lenet 코드가 설정하지 않으므로 기본값 그대로)

# ---- sysfs 센서 ----
def zone(name):
    return next(z for z in Path('/sys/class/thermal').glob('thermal_zone*') if (z / 'type').read_text().strip() == name)

def hwmon(name):
    return next((h for h in Path('/sys/class/hwmon').glob(f'hwmon*') if (h / 'name').read_text().strip() == name), None)

TJ, FAN, OC = zone('tj-thermal'), hwmon('pwmfan'), hwmon('soctherm_oc')
GPU, CPU0 = Path('/sys/class/devfreq/17000000.gpu'), Path('/sys/devices/system/cpu/cpu0/cpufreq')
rd = lambda x: int(x.read_text())
tj = lambda: rd(TJ / 'temp') / 1000
oc_cnt = lambda: sum(rd(f) for f in OC.glob('oc*_event_cnt')) if OC else 0
gpu_cap = lambda: rd(GPU / 'max_freq') / 1e6
cpu_cap = lambda: rd(CPU0 / 'scaling_max_freq') / 1e3

import torch  # noqa: E402
T = dict(yolo=0.0, zx=0.0, ocr=0.0, zx_n=0, ocr_n=0, lenet=0.0, lenet_n=0)
RESET_KEYS = ('yolo', 'zx', 'ocr', 'lenet')

if args.pipeline == 'app':
    # ---- 운영 코드 준비 (BarcodeScanner.__init__ 우회: 형식이 다른 모델 파일을 쓰기 위함) ----
    sys.path.insert(0, APP)
    import scanner as app  # noqa: E402  (운영 코드 그대로)
    torch.set_num_threads(4)  # 앱 __init__과 동일
    is_pt = args.model.endswith('.pt')
    sc = app.BarcodeScanner.__new__(app.BarcodeScanner)
    sc.model = YOLO(args.model)
    sc.device, sc.confidence, sc.imgsz = args.device, args.conf, args.imgsz
    sc.half = args.device != 'cpu' and is_pt

    # ---- 시간 계측: 운영 코드 안쪽을 건드리지 않고 외부 함수만 감싼다 ----
    _predict = sc.model.predict
    def predict(*a, **k):
        if not is_pt:
            k.pop('quantize', None)
        t = time.perf_counter(); r = _predict(*a, **k); T['yolo'] += time.perf_counter() - t; return r
    sc.model.predict = predict
    _rb = zxingcpp.read_barcodes
    def read_barcodes(*a, **k):
        t = time.perf_counter(); r = _rb(*a, **k); T['zx'] += time.perf_counter() - t; T['zx_n'] += 1; return r
    zxingcpp.read_barcodes = read_barcodes
    if hasattr(app, 'printed_shelf'):  # 서가 OCR을 뺀 앱(2026-12-02~)에는 없다 → 이 경우 OCR 시간은 항상 0
        _ps = app.printed_shelf
        def printed_shelf(*a, **k):
            t = time.perf_counter(); r = _ps(*a, **k); T['ocr'] += time.perf_counter() - t; T['ocr_n'] += 1; return r
        app.printed_shelf = printed_shelf
        if args.no_ocr:  # 실험용: 서가 OCR(tesseract) 단계를 끈다 (지연 꼬리가 프레임 누락의 원인인지 검증)
            app.printed_shelf = lambda *a, **k: None

    def decode_frame(frame):
        return sc.decode(frame, args.enhance)
else:
    # ---- yolo_lenet 준비: lenet_utils(load_model/restore/decode)는 사용자 코드를 수정 없이 import ----
    # 프레임당 흐름은 yolo_lenet/run_video.py 268~331행과 동일하게 재현한다. 영상 인코딩·화면 그리기·
    # 이미지 저장은 처리 시간에 섞이지 않도록 뺀다. 설정(FP32, imgsz, conf 0.25, iou 0.7, rect=False,
    # 크롭 여백 20px, torch 스레드 1)도 그 스크립트 그대로다.
    import math
    import numpy as np
    sys.path.insert(0, LENET)
    from lenet_utils import decode as lenet_decode, load_model, restore  # noqa: E402
    dev = torch.device('cpu' if args.device == 'cpu' else 'cuda')
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    detector = YOLO(args.model, task='detect')
    assert set(detector.names.values()) == {'1D', '2D'}, detector.names
    if args.model.endswith('.pt'):  # .engine(TensorRT)은 정밀도가 엔진 안에 고정돼 있어 확인 대상이 아님
        assert next(detector.model.parameters()).dtype == torch.float32
    lenet = None if args.no_lenet else load_model(args.lenet_weights, dev)

    def predict(frame):
        t = time.perf_counter()
        r = detector.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, rect=False,
                             device=str(dev), verbose=False)[0]
        T['yolo'] += time.perf_counter() - t
        return r

    def timed_decode(img, shape):
        codes, ms, calls = lenet_decode(img, shape)  # ZXing 7변형 호출 + 전처리(4배 확대, CLAHE 등) 시간 포함
        T['zx'] += ms / 1e3; T['zx_n'] += calls
        return codes

    def timed_restore(img):
        out, tm = restore(lenet, img, dev)
        T['lenet'] += tm['restore_end_to_end_ms'] / 1e3; T['lenet_n'] += 1
        return out

    predict(np.zeros((args.imgsz, args.imgsz, 3), np.uint8))
    for _ in range(0 if args.no_lenet else 8):
        restore(lenet, np.full((128, 256, 3), 128, np.uint8), dev)

    def decode_frame(frame):
        height, width = frame.shape[:2]
        result = predict(frame)
        found, regions, st_ = [], [], dict(orig=0, lenet=0, n2d=0)
        for box, cid in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist()):
            cls = result.names[int(cid)]
            x1, y1, x2, y2 = [round(v, 2) for v in box]
            a, b = max(0, math.floor(x1) - 20), max(0, math.floor(y1) - 20)
            c, d = min(width, math.ceil(x2) + 20), min(height, math.ceil(y2) + 20)
            if c <= a or d <= b:
                continue
            if cls != '1D':  # 2D는 위치만 표시(디코딩 없음)라 영역·해독률 집계에서 뺀다
                st_['n2d'] += 1
                continue
            crop = frame[b:d, a:c].copy()
            codes, stage = timed_decode(crop, crop.shape), '원본'
            if codes:
                st_['orig'] += 1
            elif not args.no_lenet:
                native = timed_restore(crop)
                codes, stage = timed_decode(native, crop.shape), 'LENet'
                if not codes and crop.shape[0] > crop.shape[1]:
                    horizontal = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
                    alternative = timed_restore(horizontal)
                    codes, stage = timed_decode(alternative, horizontal.shape), 'LENet 가로'
                st_['lenet'] += bool(codes)
            found += [dict(format=code['format'], text=code['text'], method=stage) for code in codes]
            regions.append(dict(decoded=bool(codes)))
        return dict(results=found, detections=regions, stats=st_)

out = Path(__file__).parent / 'results' / f'{args.tag}-{datetime.now():%Y%m%d-%H%M%S}'
out.mkdir(parents=True)
cap = cv2.VideoCapture(args.video)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
n = min(total, int(args.max_seconds * src_fps)) if args.max_seconds else total

ok, first = cap.read()
for _ in range(5):  # 워밍업 (모델/CUDA 초기화는 측정에서 제외)
    decode_frame(first)
T.update(yolo=0.0, zx=0.0, ocr=0.0, zx_n=0, ocr_n=0, lenet=0.0, lenet_n=0)
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

t0 = time.time()
while args.cooldown and tj() > args.cooldown and time.time() - t0 < 900:
    print(f'식히는 중: tj={tj():.1f}°C → 목표 {args.cooldown}°C', flush=True)
    time.sleep(10)
mode = subprocess.run(['nvpmodel', '-q'], capture_output=True, text=True).stdout.splitlines()[0]
tj0, gcap0, ccap0 = tj(), gpu_cap(), cpu_cap()
print(f'시작: {mode} tj={tj0:.1f}°C 영상 {n}프레임({n / src_fps:.0f}초) fps={args.fps or "제한없음"}', flush=True)

# ---- 입력: 카메라 흉내(스레드) 또는 전 프레임 순차 ----
cond = threading.Condition()
slot, done, read_ms = [None], [False], []

def reader():
    c = cv2.VideoCapture(args.video)
    start = time.perf_counter()
    for k in range(n):
        a = time.perf_counter()
        okk, f = c.read()
        read_ms.append((time.perf_counter() - a) * 1000)  # 영상(MJPEG) 디코딩 CPU 비용
        if not okk:
            break
        d = start + k / args.fps - time.perf_counter()
        if d > 0:
            time.sleep(d)
        with cond:
            slot[0] = (k, time.perf_counter(), f)
            cond.notify()
    with cond:
        done[0] = True
        cond.notify()

tg = subprocess.Popen(['tegrastats', '--interval', '500', '--logfile', str(out / 'tegrastats.log')],
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)
oc0, start_epoch = oc_cnt(), time.time()
rows, unique, min_gcap, min_ccap, max_tj, max_fan = [], {}, gcap0, ccap0, tj0, 0
t_start = time.perf_counter()
if args.fps:
    threading.Thread(target=reader, daemon=True).start()
seq = cv2.VideoCapture(args.video) if not args.fps else None
last = -1
try:
    while True:
        if args.fps:
            with cond:
                while (slot[0] is None or slot[0][0] == last) and not done[0]:
                    cond.wait()
                if slot[0] is None or slot[0][0] == last:
                    break
                k, tcap, frame = slot[0]
        else:
            k = last + 1
            if k >= n:
                break
            okk, frame = seq.read()
            tcap = time.perf_counter()
            if not okk:
                break
        last = k
        for key in RESET_KEYS:
            T[key] = 0.0
        T['zx_n'] = T['ocr_n'] = T['lenet_n'] = 0
        a = time.perf_counter()
        res = decode_frame(frame)
        total_ms = (time.perf_counter() - a) * 1000
        lag = (time.perf_counter() - tcap) * 1000
        det = res['detections']
        for r in res['results']:
            e = unique.setdefault((r['format'], r['text']), dict(first=k, stages=set()))
            e['stages'].add(r.get('method', ''))  # app: 'YOLO ROI' / 'full frame' …, lenet: '원본' / 'LENet' / 'LENet 가로'
        sx = res.get('stats', {})
        rows.append(dict(k=k, total=total_ms, yolo=T['yolo'] * 1e3, zx=T['zx'] * 1e3, ocr=T['ocr'] * 1e3,
                         lenet=T['lenet'] * 1e3,
                         other=total_ms - (T['yolo'] + T['zx'] + T['ocr'] + T['lenet']) * 1e3, zx_n=T['zx_n'], ocr_n=T['ocr_n'],
                         lenet_n=T['lenet_n'], regions=len(det), decoded=sum(d['decoded'] for d in det),
                         orig_dec=sx.get('orig', 0), lenet_dec=sx.get('lenet', 0), n2d=sx.get('n2d', 0),
                         codes=len(res['results']), lag=lag,
                         rss_mb=int(Path('/proc/self/statm').read_text().split()[1]) * 4096 / 2**20))  # 이 프로세스의 CPU측 상주 메모리
        if len(rows) % 15 == 1:  # 약 0.5초마다 상태 샘플링
            min_gcap, min_ccap = min(min_gcap, gpu_cap()), min(min_ccap, cpu_cap())
            max_tj = max(max_tj, tj())
            max_fan = max(max_fan, rd(FAN / 'pwm1') if FAN else 0)
finally:
    elapsed = time.perf_counter() - t_start
    time.sleep(1)
    tg.terminate()
    tg.wait(timeout=5)

# ---- tegrastats 요약 ----
pw, cpuf, gu, ram = [], [], [], []
for line in (out / 'tegrastats.log').read_text().splitlines():
    m = re.match(r'(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)', line)
    if not m:
        continue
    a = re.search(r'RAM (\d+)/(\d+)MB', line); ram += [int(a.group(1))] if a else []  # 보드 전체 사용량(CPU+GPU 공유 메모리)
    a = re.search(r'VDD_IN (\d+)mW', line); pw += [int(a.group(1))] if a else []
    g = re.search(r'GR3D_FREQ (\d+)%', line); gu += [int(g.group(1))] if g else []
    c = re.search(r'CPU \[(.*?)\]', line)
    if c:
        f = [int(x.split('@')[1]) for x in c.group(1).split(',') if '@' in x]
        cpuf += [st.mean(f)] if f else []

# ---- 요약 ----
P = len(rows)
dropped = n - P
col = lambda key: [r[key] for r in rows]
def stat(key):
    v = sorted(col(key)); return st.median(v), v[max(int(len(v) * .95) - 1, 0)], v[-1]
fmt = lambda s: f'{s[0]:6.1f} / {s[1]:6.1f} / {s[2]:7.1f}'
budget = 1000 / args.fps if args.fps else 0
over = sum(r['total'] > budget for r in rows) / P * 100 if budget else float('nan')
zx_codes = sum(1 for (f_, _t) in unique if f_ != 'Shelf OCR')
ocr_codes = len(unique) - zx_codes
is_short_itf = lambda f_, t_: f_.endswith('ITF') and len(t_) < 6  # yolo_lenet README의 '6자 미만 ITF = 미확인' 기준
short_itf = sum(1 for (f_, t_) in unique if is_short_itf(f_, t_))
only_lenet = sum(1 for e in unique.values() if e['stages'] and e['stages'] <= {'LENet', 'LENet 가로'})  # LENet 복원으로만 읽힌 코드
only_fullframe = sum(1 for e in unique.values() if e['stages'] == {'full frame'})  # 전체 프레임 스캔으로만 읽힌 코드
(out / 'codes.json').write_text(json.dumps(
    [dict(format=f_, text=t_, first_frame=e['first'], stages=sorted(e['stages']), short_itf=is_short_itf(f_, t_))
     for (f_, t_), e in sorted(unique.items(), key=lambda kv: kv[1]['first'])], ensure_ascii=False, indent=0))
regions, decoded = sum(col('regions')), sum(col('decoded'))
res = dict(pipeline=args.pipeline, model=args.model, imgsz=args.imgsz, fps=args.fps, frames_total=n, processed=P, dropped=dropped,
           drop_pct=round(dropped / n * 100, 1), eff_fps=round(P / elapsed, 1),
           total_ms=stat('total')[0], yolo_ms=stat('yolo')[0], zxing_ms=stat('zx')[0], ocr_ms=stat('ocr')[0],
           lenet_ms=stat('lenet')[0], lenet_p95=stat('lenet')[1], lenet_calls=sum(col('lenet_n')),
           orig_decoded_regions=sum(col('orig_dec')), lenet_decoded_regions=sum(col('lenet_dec')), regions_2d=sum(col('n2d')),
           unique_total=len(unique), unique_short_itf=short_itf, unique_only_lenet=only_lenet, unique_only_fullframe=only_fullframe,
           total_p95=stat('total')[1], zxing_p95=stat('zx')[1], ocr_p95=stat('ocr')[1],
           over_budget_pct=round(over, 1), lag_med=stat('lag')[0], read_ms_med=st.median(read_ms) if read_ms else None,
           regions=regions, decoded_regions=decoded, decode_rate_pct=round(decoded / regions * 100, 1) if regions else None,
           unique_zxing=zx_codes, unique_ocr=ocr_codes, ocr_calls=sum(col('ocr_n')),
           rss_peak_mb=round(max(col('rss_mb'))), board_ram_peak_mb=max(ram) if ram else None,
           gpu_alloc_peak_mb=round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
           tj_start=tj0, tj_max=max_tj, power_mean_mw=round(st.mean(pw)) if pw else None, power_max_mw=max(pw) if pw else None,
           cpu_mhz_mean=round(st.mean(cpuf)) if cpuf else None, gpu_util_mean=round(st.mean(gu), 1) if gu else None,
           gpu_cap=(gcap0, min_gcap), cpu_cap=(ccap0, min_ccap), oc_events=oc_cnt() - oc0, fan_pwm_max=max_fan)
(out / 'summary.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
import csv  # noqa: E402
with open(out / 'frames.csv', 'w', newline='') as f_:
    w = csv.DictWriter(f_, fieldnames=list(rows[0])); w.writeheader()
    w.writerows({k_: round(v, 2) if isinstance(v, float) else v for k_, v in r.items()} for r in rows)

lines = [
    f'[{args.pipeline}{"·LENet 없음" if args.no_lenet else ""}] 모델 {args.model} imgsz={args.imgsz} conf={args.conf} | 입력 fps={args.fps or "제한없음"} | 영상 {n}프레임({n / src_fps:.0f}초) | {mode}',
    f'처리 {P}프레임, 건너뜀 {dropped}프레임({res["drop_pct"]}%), 실효 처리율 {res["eff_fps"]}fps, 소요 {elapsed:.0f}초',
    '지연(ms)  중앙값 / p95 / 최대',
    f'  총 처리     {fmt(stat("total"))}' + (f'   (33ms 예산 초과 프레임 {over:.0f}%)' if budget else ''),
    f'  YOLO        {fmt(stat("yolo"))}',
    f'  ZXing       {fmt(stat("zx"))}   (프레임당 호출 {st.mean(col("zx_n")):.1f}회)' + ('  ← 7변형 해독+전처리 시간 포함' if args.pipeline == 'lenet' else ''),
    f'  서가 OCR    {fmt(stat("ocr"))}   (총 {res["ocr_calls"]}회 tesseract 실행)' if args.pipeline == 'app' else '',
    f'  LENet 복원  {fmt(stat("lenet"))}   (총 {res["lenet_calls"]}회 복원, 통계는 복원 없는 프레임(0ms)도 포함한 전 프레임 기준)' if args.pipeline == 'lenet' else '',
    f'  기타        {fmt(stat("other"))}',
    f'  캡처→처리완료 {fmt(stat("lag"))}' if args.fps else '  (제한 없음 모드: 지연 지표 생략)',
    f'영상 읽기(MJPEG 디코딩) 중앙값 {res["read_ms_med"]:.1f}ms' if res['read_ms_med'] else '',
    f'검출 영역 {regions}개 중 디코딩 성공 {decoded}개 ({res["decode_rate_pct"]}%)' + (f'  (1D만 집계, 2D {res["regions_2d"]}개 제외)' if args.pipeline == 'lenet' else ''),
    f'  └ 원본 크롭으로 읽음 {res["orig_decoded_regions"]}개 / LENet 복원 후 읽음 {res["lenet_decoded_regions"]}개' if args.pipeline == 'lenet' else '',
    f'읽어낸 고유 코드: ZXing {zx_codes}개 + 서가 OCR {ocr_codes}개 (이 중 6자 미만 ITF {short_itf}개, LENet 복원으로만 읽힌 코드 {only_lenet}개, 전체 프레임 스캔으로만 읽힌 코드 {only_fullframe}개)',
    f'메모리: 이 프로세스 RSS 최대 {res["rss_peak_mb"]}MB, 보드 전체 사용 최대 {res["board_ram_peak_mb"]}MB / 7485MB (CPU·GPU 공유), PyTorch GPU 할당 최대 {res["gpu_alloc_peak_mb"]}MB',
    f'온도 tj {tj0:.1f}→최대 {max_tj:.1f}°C, 전력 평균 {res["power_mean_mw"]}mW(최대 {res["power_max_mw"]}), CPU 평균 {res["cpu_mhz_mean"]}MHz, GPU 사용률 {res["gpu_util_mean"]}%',
    f'클럭 상한 GPU {gcap0:.0f}→{min_gcap:.0f}MHz, CPU {ccap0:.0f}→{min_ccap:.0f}MHz, 과전류 이벤트 {res["oc_events"]}건, 팬 PWM 최대 {max_fan}/255',
]
(out / 'summary.txt').write_text('\n'.join(l for l in lines if l) + '\n')
print('\n'.join(l for l in lines if l))
print('결과 폴더:', out)
