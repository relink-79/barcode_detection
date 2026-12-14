#!/usr/bin/env python3
"""지속 부하 측정: 추론 지연/FPS + 온도·전력·GPU 클럭을 함께 기록해 쓰로틀링 시점을 찾는다.

예) sustained.py engines/yolon_480_2.engine --imgsz 480 --duration 300 --tag trt-n480
    sustained.py engines/yolon_480_2.pt --imgsz 480 --duration 300 --fps 30 --tag pt-n480-30fps
출력: results/<tag>-<시각>/{timeline.csv, summary.txt, tegrastats.log}

--fps 0  : 쉬지 않고 최대 속도 (최악의 발열 조건)
--fps 30 : 카메라처럼 30fps로 제한 (모델이 느리면 프레임을 건너뜀)
영상은 --preload 장을 미리 메모리에 올려 반복한다(디코딩 비용 제외, 순수 추론 부하).
시작 전 --cooldown 온도(tj)까지 식힌 뒤 시작해서 실험 간 출발 조건을 맞춘다.

쓰로틀링 판정: GPU/CPU 클럭 '상한'(devfreq max_freq, cpufreq scaling_max_freq)이 시작값보다
내려간 최초 시각, 지연 중앙값이 기준 대비 +10% 넘은 시각, 과전류(oc) 이벤트 증가.
(GPU 현재 클럭은 nvhost_podgov 거버너가 부하에 따라 움직이므로 낮다고 쓰로틀링은 아니다.)
"""
import argparse
import csv
import re
import statistics as st
import subprocess
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('--imgsz', type=int, required=True)
p.add_argument('--duration', type=int, default=300, help='측정 시간(초)')
p.add_argument('--fps', type=float, default=0)
p.add_argument('--cooldown', type=float, default=52, help='시작 전 목표 tj 온도(°C), 0이면 생략')
p.add_argument('--preload', type=int, default=120, help='메모리에 올릴 프레임 수 (1080p 120장 ≈ 0.75GB)')
p.add_argument('--tag', default='run')
p.add_argument('--video', default='/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi')
p.add_argument('--conf', type=float, default=0.20)
p.add_argument('--device', default='0')
args = p.parse_args()

if 'et_cuda' in args.model:
    import et_cuda_patch  # noqa: F401  (ExecuTorch CUDA 모델의 .ptd 로딩 보정)

# ---- sysfs 센서 ----
def zone(name):
    return next(z for z in Path('/sys/class/thermal').glob('thermal_zone*') if (z / 'type').read_text().strip() == name)

def hwmon(name):
    return next((h for h in Path('/sys/class/hwmon').glob('hwmon*') if (h / 'name').read_text().strip() == name), None)

TJ, FAN, TACH, OC = zone('tj-thermal'), hwmon('pwmfan'), hwmon('pwm_tach'), hwmon('soctherm_oc')
GPU, CPU0 = Path('/sys/class/devfreq/17000000.gpu'), Path('/sys/devices/system/cpu/cpu0/cpufreq')
rd = lambda path: int(path.read_text())
tj = lambda: rd(TJ / 'temp') / 1000
fan_pwm = lambda: rd(FAN / 'pwm1') if FAN else -1
fan_rpm = lambda: rd(TACH / 'rpm') if TACH else -1
oc_cnt = lambda: sum(rd(f) for f in OC.glob('oc*_event_cnt')) if OC else 0
gpu_now = lambda: rd(GPU / 'cur_freq') / 1e6   # MHz
gpu_cap = lambda: rd(GPU / 'max_freq') / 1e6   # 열/전력 제한이 걸리면 내려간다
cpu_cap = lambda: rd(CPU0 / 'scaling_max_freq') / 1e3

# ---- 준비 ----
out = Path(__file__).parent / 'results' / f'{args.tag}-{datetime.now():%Y%m%d-%H%M%S}'
out.mkdir(parents=True)
model = YOLO(args.model)
kw = dict(imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)
if args.model.endswith('.pt'):
    kw['quantize'] = 16

cap = cv2.VideoCapture(args.video)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frames = []
for i in range(args.preload):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i * total / args.preload))
    ok, fr = cap.read()
    if ok:
        frames.append(fr)
cap.release()
print(f'프레임 {len(frames)}장 로드 ({frames[0].shape[1]}x{frames[0].shape[0]})', flush=True)

t0 = time.time()
while args.cooldown and tj() > args.cooldown and time.time() - t0 < 900:
    print(f'식히는 중: tj={tj():.1f}°C → 목표 {args.cooldown}°C', flush=True)
    time.sleep(10)
for _ in range(10):  # 워밍업
    model.predict(frames[0], **kw)
mode = subprocess.run(['nvpmodel', '-q'], capture_output=True, text=True).stdout.splitlines()[0]
start_tj = tj()
print(f'시작: {mode}, tj={start_tj:.1f}°C, GPU 상한 {gpu_cap():.0f}MHz, CPU 상한 {cpu_cap():.0f}MHz, {args.duration}초 측정', flush=True)

# ---- 측정 루프 ----
tg = subprocess.Popen(['tegrastats', '--interval', '500', '--logfile', str(out / 'tegrastats.log')],
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)
oc0 = oc_cnt()
start_epoch, t_start = time.time(), time.perf_counter()
sec, extra = {}, {}
period = 1 / args.fps if args.fps else 0
next_t, k = t_start, 0
try:
    while time.perf_counter() - t_start < args.duration:
        frame = frames[k % len(frames)]
        k += 1
        a = time.perf_counter()
        r = model.predict(frame, **kw)[0]
        wall = (time.perf_counter() - a) * 1000
        s = int(a - t_start)
        d = sec.setdefault(s, {'wall': [], 'inf': [], 'gpu': []})
        d['wall'].append(wall)
        d['inf'].append(r.speed['inference'])
        d['gpu'].append(gpu_now())
        if s not in extra:
            extra[s] = (tj(), fan_pwm(), fan_rpm(), oc_cnt() - oc0, gpu_cap(), cpu_cap())
        if period:
            next_t += period
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()  # 밀리면 따라잡지 않고 건너뜀
finally:
    time.sleep(1)
    tg.terminate()
    tg.wait(timeout=5)

# ---- tegrastats 파싱 (초 단위 평균) ----
def num(rx, line):
    m = re.search(rx, line)
    return float(m.group(1)) if m else None

tgs = {}
for line in (out / 'tegrastats.log').read_text().splitlines():
    m = re.match(r'(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)', line)
    if not m:
        continue
    s = int(datetime.strptime(m.group(1), '%m-%d-%Y %H:%M:%S').timestamp() - start_epoch)
    cpu = re.search(r'CPU \[(.*?)\]', line)
    cf = [int(c.split('@')[1]) for c in cpu.group(1).split(',') if '@' in c] if cpu else []
    tgs.setdefault(s, []).append(dict(
        gpu_util=num(r'GR3D_FREQ (\d+)%', line), cpu_mhz=st.mean(cf) if cf else None,
        gpu_c=num(r'\bgpu@([\d.]+)C', line), cpu_c=num(r'\bcpu@([\d.]+)C', line),
        p_in=num(r'VDD_IN (\d+)mW', line), p_gpu=num(r'VDD_CPU_GPU_CV (\d+)mW', line)))

def avg(s, key):
    v = [x[key] for x in tgs.get(s, []) if x[key] is not None]
    return st.mean(v) if v else None

rows = []
for s in sorted(sec):
    d, e = sec[s], extra[s]
    w = sorted(d['wall'])
    rows.append(dict(t=s, fps=len(w), wall_ms_med=st.median(w), wall_ms_p95=w[max(int(len(w) * .95) - 1, 0)],
                     inf_ms=st.mean(d['inf']), gpu_util=avg(s, 'gpu_util'), gpu_mhz=st.mean(d['gpu']), gpu_cap_mhz=e[4],
                     cpu_mhz=avg(s, 'cpu_mhz'), cpu_cap_mhz=e[5], tj_c=e[0], gpu_c=avg(s, 'gpu_c'), cpu_c=avg(s, 'cpu_c'),
                     power_in_mw=avg(s, 'p_in'), power_gpucpu_mw=avg(s, 'p_gpu'), fan_pwm=e[1], fan_rpm=e[2], oc_events=e[3]))
with open(out / 'timeline.csv', 'w', newline='') as f:
    wtr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wtr.writeheader()
    wtr.writerows({k_: (round(v, 2) if isinstance(v, float) else v) for k_, v in r.items()} for r in rows)

# ---- 요약 + 쓰로틀링 판정 ----
col = lambda key: [r[key] for r in rows]
T = col('t')
n = len(rows)
head, tail = (0, 30), (max(n - 30, 0), n)

def window(key, lo, hi, fn=st.median):
    v = [r[key] for r in rows if lo <= r['t'] < hi and r[key] is not None]
    return fn(v) if v else None

def first_cross_up(vals, ref, frac, win=30):
    for i in range(win, len(vals) + 1):
        if st.median(vals[i - win:i]) > ref * frac:
            return T[i - 1]
    return None

f = lambda v, nd=1: '-' if v is None else f'{v:.{nd}f}'
lat_ref = window('wall_ms_med', *head)
t_gcap = next((r['t'] for r in rows if r['gpu_cap_mhz'] < rows[0]['gpu_cap_mhz'] - 1), None)
t_ccap = next((r['t'] for r in rows if r['cpu_cap_mhz'] < rows[0]['cpu_cap_mhz'] - 1), None)
t_lat = first_cross_up(col('wall_ms_med'), lat_ref, 1.10) if lat_ref else None
t_oc = next((r['t'] for r in rows if r['oc_events'] > 0), None)
t_temp = {th: next((r['t'] for r in rows if r['tj_c'] >= th), None) for th in (60, 70, 80, 90)}
at = lambda t, key: next((r[key] for r in rows if r['t'] == t), None)
nz = lambda key: [x for x in col(key) if x]
tag = lambda t: '관찰 안 됨' if t is None else f'{t}초 (tj {f(at(t, "tj_c"))}°C)'
lines = [
    f'모델: {args.model}  imgsz={args.imgsz}  fps제한={args.fps or "없음"}  측정={args.duration}s  {mode}',
    f'tj: 시작 {start_tj:.1f} → 최대 {max(col("tj_c")):.1f}°C   GPU 최대 {f(max(nz("gpu_c") or [None]))}°C   팬 최대 PWM {max(col("fan_pwm"))}/255 ({max(col("fan_rpm"))}rpm)',
    'tj 도달 시각(초): ' + ', '.join(f'{th}°C={v if v is not None else "미도달"}' for th, v in t_temp.items()),
    f'전력 VDD_IN(mW): 평균 {f(window("power_in_mw", 0, n + 1, st.mean), 0)}  최대 {f(max(nz("power_in_mw") or [None]), 0)}',
    '처음 30초 → 마지막 30초:',
    f'  FPS {f(window("fps", *head))} → {f(window("fps", *tail))}   지연 중앙값(ms) {f(window("wall_ms_med", *head))} → {f(window("wall_ms_med", *tail))}',
    f'  GPU 클럭 {f(window("gpu_mhz", *head), 0)} → {f(window("gpu_mhz", *tail), 0)}MHz (사용률 {f(window("gpu_util", *head), 0)} → {f(window("gpu_util", *tail), 0)}%)   CPU {f(window("cpu_mhz", *head), 0)} → {f(window("cpu_mhz", *tail), 0)}MHz',
    f'  전력 {f(window("power_in_mw", *head), 0)} → {f(window("power_in_mw", *tail), 0)}mW   tj {f(window("tj_c", *head))} → {f(window("tj_c", *tail))}°C',
    f'GPU 상한 {rows[0]["gpu_cap_mhz"]:.0f} → {rows[-1]["gpu_cap_mhz"]:.0f}MHz, CPU 상한 {rows[0]["cpu_cap_mhz"]:.0f} → {rows[-1]["cpu_cap_mhz"]:.0f}MHz',
    f'쓰로틀링 판정: GPU 상한 하락 = {tag(t_gcap)} / CPU 상한 하락 = {tag(t_ccap)} / 과전류(oc) 이벤트 = {tag(t_oc)} (총 {rows[-1]["oc_events"]}건)',
    f'속도 저하: 지연 중앙값(30초 창)이 기준 대비 +10% 넘은 시각 = {tag(t_lat)}',
]
(out / 'summary.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
print('결과 폴더:', out)
