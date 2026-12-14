#!/usr/bin/env python3
"""과전류(OC) 이벤트가 어느 단계에서 생기는지, 어떻게 줄일 수 있는지 분리 측정.

각 단계(YOLO / LENet / 7변형 해독 / MJPEG 복호화)를 따로 SECS초씩 돌리면서
 - soctherm_oc 이벤트 카운터 증가량(정확한 값: 단계 시작/끝에서 읽음)
 - INA3221 VDD_IN 전류·전압을 25Hz로 샘플링 → 전력 평균/p95/최대, 한계(curr1_crit=4936mA)에 가까운 시간 비율
 - 처리 속도(초당 횟수), 1회 시간 p50/p95
를 기록한다. 줄이는 방법 후보(FP16, 입력 크기, 가동률)도 같은 방식으로 잰다. 시스템 설정은 바꾸지 않는다(sudo 불필요).
LENet/해독 함수는 yolo_lenet/lenet_utils.py를 수정 없이 import한다.
사용: oc_probe.py [--secs 20]   (안전장치는 호출하는 쪽에서: systemd-run MemoryMax + choom, run_ocprobe.sh 참고)
"""
import argparse
import json
import math
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, '/home/jetson/cho/yolo_lenet')
from lenet_utils import decode as ldec, load_model, restore  # noqa: E402
from ultralytics import YOLO  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--secs', type=float, default=20)
p.add_argument('--cool', type=float, default=56, help='각 단계 시작 전 tj가 이 온도 이하가 될 때까지 대기(최대 150초)')
args = p.parse_args()

VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
YM = '/home/jetson/cho/BarBeR_Models/Saved Models/yolom_640_0.pt'
PROD = '/home/jetson/cho/barcode-reader/models/barcode-yolov8s.pt'
LW = '/home/jetson/cho/weights/lenet/LENet.pth'

# ---- 센서 ----
hw = lambda name: next(h for h in Path('/sys/class/hwmon').glob('hwmon*') if (h / 'name').read_text().strip() == name)
INA, OCH = hw('ina3221'), hw('soctherm_oc')
TJ = next(z for z in Path('/sys/class/thermal').glob('thermal_zone*') if (z / 'type').read_text().strip() == 'tj-thermal')
rd = lambda f: int(Path(f).read_text())
oc_total = lambda: sum(rd(f) for f in OCH.glob('oc*_event_cnt'))
tj = lambda: rd(TJ / 'temp') / 1000
CRIT_MA = rd(INA / 'curr1_crit')

# ---- 준비: 영상 프레임(바코드가 있는 구간), JPEG 바이트, 크롭 ----
dev = torch.device('cuda')
torch.set_num_threads(1)
cap = cv2.VideoCapture(VIDEO)
F = []
for i in np.linspace(900, 4200, 24).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    ok, f = cap.read()
    F.append(f)
J = [np.frombuffer(cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(), np.uint8) for f in F]
ym32, ym16 = YOLO(YM, task='detect'), YOLO(YM, task='detect')  # FP16 전환이 FP32 인스턴스에 섞이지 않도록 따로 만든다
ys = YOLO(PROD)
lenet = load_model(LW, dev)

crops = []
for f in F:
    r = ym32.predict(f, imgsz=1280, conf=0.25, iou=0.7, rect=False, device='cuda', verbose=False)[0]
    H, W = f.shape[:2]
    for box, cid in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.cls.cpu().tolist()):
        if r.names[int(cid)] != '1D':
            continue
        x1, y1, x2, y2 = box
        a, b = max(0, math.floor(x1) - 20), max(0, math.floor(y1) - 20)
        c, d = min(W, math.ceil(x2) + 20), min(H, math.ceil(y2) + 20)
        if c > a and d > b:
            crops.append(f[b:d, a:c].copy())
crops = crops[:80]
print(f'준비 완료: 프레임 {len(F)}장, 크롭 {len(crops)}개, VDD_IN 한계 {CRIT_MA}mA', flush=True)

# ---- 단계 함수들 ----
def yolom(model, imgsz, half):
    return lambda i: model.predict(F[i % len(F)], imgsz=imgsz, conf=0.25, iou=0.7, rect=False, device='cuda',
                                   half=half, verbose=False)

app_yolo = lambda i: ys.predict(F[i % len(F)], imgsz=960, conf=0.20, device='0', quantize=16, verbose=False)
lenet_fn = lambda i: restore(lenet, crops[i % len(crops)], dev)
decode_fn = lambda i: ldec(crops[i % len(crops)], crops[i % len(crops)].shape)
mjpeg_fn = lambda i: cv2.imdecode(J[i % len(J)], cv2.IMREAD_COLOR)


def bg_mjpeg(stop):  # 카메라 리더 스레드 흉내: 30fps 페이스로 MJPEG 복호화 (앱/하니스의 실제 조건)
    k, start = 0, time.perf_counter()
    while not stop.is_set():
        cv2.imdecode(J[k % len(J)], cv2.IMREAD_COLOR)
        k += 1
        d = start + k / 30 - time.perf_counter()
        if d > 0:
            time.sleep(d)


def bg_decode(stop):  # 최악 겹침 시험: GPU 연산과 동시에 CPU 해독을 계속 돌림 (실제 파이프라인은 순차라서 이렇게 겹치지 않음)
    k = 0
    while not stop.is_set():
        decode_fn(k); k += 1


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_flag, self.ma, self.mw = False, [], []

    def run(self):
        while not self.stop_flag:
            ma, mv = rd(INA / 'curr1_input'), rd(INA / 'in1_input')
            self.ma.append(ma); self.mw.append(ma * mv / 1e6)
            time.sleep(0.04)


pct = lambda v, q: sorted(v)[min(int(len(v) * q), len(v) - 1)] if v else float('nan')
results = []


def phase(name, fn, bg=None, duty=0.0):
    for _ in range(3):  # 워밍업 (cuDNN 선택·메모리 할당은 측정에서 제외)
        fn(0)
    torch.cuda.synchronize()
    waited = 0
    while tj() > args.cool and waited < 150:
        time.sleep(5); waited += 5
    s, stop = Sampler(), threading.Event()
    bt = threading.Thread(target=bg, args=(stop,), daemon=True) if bg else None
    oc0, tj0 = oc_total(), tj()
    s.start()
    if bt:
        bt.start()
    its, t0 = [], time.perf_counter()
    while time.perf_counter() - t0 < args.secs:
        a = time.perf_counter()
        fn(len(its))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        b = time.perf_counter()
        its.append((b - a) * 1000)
        if duty:
            time.sleep((b - a) * duty)  # duty=1 → 추론 시간만큼 쉼(가동률 50%)
    el = time.perf_counter() - t0
    stop.set(); s.stop_flag = True
    s.join(); bt and bt.join()
    oc = oc_total() - oc0
    r = dict(name=name, oc=oc, oc_per_s=round(oc / el, 2), p_mean_w=round(sum(s.mw) / len(s.mw), 1), p_p95_w=round(pct(s.mw, .95), 1),
             p_max_w=round(max(s.mw), 1), near_limit_pct=round(sum(m > CRIT_MA * 0.9 for m in s.ma) / len(s.ma) * 100, 1),
             over_limit_pct=round(sum(m >= CRIT_MA for m in s.ma) / len(s.ma) * 100, 1),
             per_s=round(len(its) / el, 1), it_p50_ms=round(pct(its, .5), 1), it_p95_ms=round(pct(its, .95), 1),
             tj_start=tj0, tj_end=tj(), samples=len(s.ma))
    results.append(r)
    print(f'{name:44s} OC {oc:4d} ({r["oc_per_s"]:5.2f}/초) | 전력 평균 {r["p_mean_w"]:5.1f} p95 {r["p_p95_w"]:5.1f} 최대 {r["p_max_w"]:5.1f}W '
          f'| 한계90%↑ {r["near_limit_pct"]:4.1f}% | {r["per_s"]:6.1f}회/초 p50 {r["it_p50_ms"]:6.1f} p95 {r["it_p95_ms"]:6.1f}ms | tj {tj0:.0f}→{r["tj_end"]:.0f}°C', flush=True)


# ---- 측정 순서 ----
phase('0 유휴', lambda i: time.sleep(0.05))
phase('1 YOLO yolom@1280 FP32 연속 (현재 구성)', yolom(ym32, 1280, False))
phase('2 YOLO yolom@1280 FP16 연속', yolom(ym16, 1280, True))
phase('3 YOLO yolom@1280 FP32, 가동률 50%', yolom(ym32, 1280, False), duty=1.0)
phase('4 YOLO yolom@960 FP32', yolom(ym32, 960, False))
phase('5 YOLO yolom@640 FP32', yolom(ym32, 640, False))
phase('6 앱 YOLO yolov8s@960 FP16 (기준)', app_yolo)
phase('7 LENet 복원 연속 (실제 크롭)', lenet_fn)
phase('8 7변형 해독 연속 (CPU, 실제 크롭)', decode_fn)
phase('9 MJPEG 복호화 연속 (CPU)', mjpeg_fn)
phase('10 YOLO FP32 + MJPEG 30fps 스레드 (실제 조건)', yolom(ym32, 1280, False), bg=bg_mjpeg)
phase('11 YOLO FP16 + MJPEG 30fps 스레드', yolom(ym16, 1280, True), bg=bg_mjpeg)
phase('12 YOLO FP32 + CPU 해독 스레드 (최악 겹침)', yolom(ym32, 1280, False), bg=bg_decode)

out = Path(__file__).parent / 'results' / f'oc-probe-{datetime.now():%Y%m%d-%H%M%S}'
out.mkdir(parents=True)
(out / 'summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=1))
print('결과 폴더:', out)
