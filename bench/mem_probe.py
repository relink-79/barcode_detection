#!/usr/bin/env python3
"""모델 1개의 메모리 사용량을 단계별로 재고, 같은 프레임으로 속도·검출 수도 함께 기록한다.

사용: mem_probe.py <모델> --imgsz 480 [--frames 100] [--tag 이름]
  예) mem_probe.py "/home/jetson/cho/BarBeR_Models/Saved Models/rtdetr_480_2.pt" --imgsz 480
      mem_probe.py engines/yolon_480_2.engine --imgsz 480

Jetson은 CPU·GPU가 같은 RAM을 쓰므로 "보드 사용량" = MemTotal - MemAvailable 이 곧 VRAM 포함 수치다.
단계마다 값이 어떻게 늘어나는지 보려고 모델 하나당 새 프로세스로 돌린다(CUDA 컨텍스트가 매번 새로 잡힌다).
  시작 → import → CUDA 초기화 → 모델 객체 생성 → 워밍업(.pt는 이때 GPU로 올라감) → 추론 구간
각 단계 안의 순간 최대값은 50ms 간격 샘플러가 잡는다(로딩 중 일시적 2배 증가 같은 것).
결과: 화면 출력 + results/mem_summary.csv 에 한 줄 추가(--csv 로 변경).
"""
import argparse
import csv
import statistics as st
import threading
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('--imgsz', type=int, required=True)
p.add_argument('--frames', type=int, default=100, help='영상에서 균등 간격으로 뽑을 프레임 수')
p.add_argument('--warmup', type=int, default=10)
p.add_argument('--conf', type=float, default=0.20)
p.add_argument('--device', default='0')
p.add_argument('--arch', choices=('auto', 'yolo', 'rtdetr'), default='auto',
               help='auto: 파일명에 rtdetr 가 있으면 RTDETR, 아니면 YOLO (RT-DETR은 전용 predictor가 필요)')
p.add_argument('--video', default='/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi')
p.add_argument('--tag', default='')
p.add_argument('--backend', default='', help='CSV 에 남길 추론 엔진 이름 (예: trt, ort-cuda, et-cuda, et-xnnpack, torch-fp16)')
p.add_argument('--csv', default=str(Path(__file__).parent / 'results' / 'mem_summary.csv'))
p.add_argument('--min-avail', type=int, default=300, help='MemAvailable(MB)이 이 아래로 내려가면 OOM 전에 측정을 중단')
args = p.parse_args()

MB = 2**20


def meminfo():
    d = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k, v = line.split(':')
        d[k] = int(v.split()[0]) / 1024  # kB → MB
    return d['MemTotal'] - d['MemAvailable'], d['MemAvailable']


def rss():
    return int(Path('/proc/self/statm').read_text().split()[1]) * 4096 / MB


# ---- 50ms 샘플러: 단계별 순간 최대 ----
stage = {'name': '시작'}
peak = {}          # 단계 → 보드 사용량 최대(MB)
rss_peak = [0.0]
min_avail = [1e9]
abort = threading.Event()
stop = threading.Event()


def sampler():
    while not stop.is_set():
        used, avail = meminfo()
        s = stage['name']
        peak[s] = max(peak.get(s, 0), used)
        rss_peak[0] = max(rss_peak[0], rss())
        min_avail[0] = min(min_avail[0], avail)
        if avail < args.min_avail:
            abort.set()
        time.sleep(0.05)


threading.Thread(target=sampler, daemon=True).start()
rows = []  # (단계, 보드 사용 MB, 프로세스 RSS MB, torch 할당 MB, torch 예약 MB)


def snap(name, torch=None):
    time.sleep(0.3)  # 값이 가라앉길 잠깐 기다림
    used, _ = meminfo()
    a = r = 0.0
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        a, r = torch.cuda.memory_allocated() / MB, torch.cuda.memory_reserved() / MB
    rows.append((name, used, rss(), a, r))
    peak[name] = max(peak.get(name, 0), used)
    stage['name'] = name


snap('시작')
stage['name'] = 'import 중'
import cv2  # noqa: E402
import torch  # noqa: E402
from ultralytics import RTDETR, YOLO  # noqa: E402
if 'et_cuda' in args.model:
    import et_cuda_patch  # noqa: F401  (ExecuTorch CUDA 모델의 .ptd 로딩 보정, bench_yolo.py 와 동일)
snap('import 후', torch)

if args.device != 'cpu':  # CPU 백엔드(ExecuTorch XNNPACK)는 CUDA 컨텍스트를 만들지 않는다 → 그 메모리를 섞지 않는다
    torch.zeros(1, device='cuda')
snap('CUDA 초기화', torch)

stage['name'] = '모델 로딩 중'
arch = args.arch if args.arch != 'auto' else ('rtdetr' if 'rtdetr' in Path(args.model).name.lower() else 'yolo')
model = RTDETR(args.model) if arch == 'rtdetr' else YOLO(args.model, task='detect')  # RTDETR() 는 task 인자를 받지 않는다
snap('모델 객체 생성', torch)

# rect=False: 모든 엔진이 같은 정사각 입력을 받게 한다. 기본값(rect=True)이면 .pt 만 16:9 에 맞춘 직사각 입력(예: 480x288)으로
# 돌아서 고정 크기 엔진(TensorRT/ONNX/ExecuTorch)보다 일이 적어 보인다. realtime_decode.py·verify_letterbox.py 도 rect=False 를 쓴다.
kw = dict(imgsz=args.imgsz, conf=args.conf, device=args.device, rect=False, verbose=False)
if args.model.endswith('.pt'):
    kw['quantize'] = 16  # scanner.py / bench_yolo.py 와 같은 FP16 설정

cap = cv2.VideoCapture(args.video)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
ok, first = cap.read()
stage['name'] = '워밍업 중'
for _ in range(args.warmup):
    model.predict(first, **kw)
snap('워밍업 후', torch)
try:  # ONNX Runtime 이면 실제로 쓰인 실행 제공자(CUDA 로 돌았는지 CPU 로 떨어졌는지)를 남긴다
    print('ORT providers:', model.predictor.model.session.get_providers())
except Exception:
    pass

stage['name'] = '추론 중'
wall, dets, with_det, done = [], 0, 0, 0
for i in range(args.frames):
    if abort.is_set():
        break
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i * total / args.frames))
    ok, frame = cap.read()  # 프레임은 하나씩만 들고 있다(미리 올려 두면 그 자체가 메모리를 먹는다)
    if not ok:
        continue
    t = time.perf_counter()
    r = model.predict(frame, **kw)[0]
    wall.append((time.perf_counter() - t) * 1000)
    n = len(r.boxes)
    dets += n
    with_det += n > 0
    done += 1
cap.release()
snap('추론 후', torch)
stop.set()

# ---- 출력 ----
cuda_on = args.device != 'cpu'
free, tot = torch.cuda.mem_get_info() if cuda_on else (0, 0)
base = rows[0][1]
print(f'\n모델 {Path(args.model).name} ({arch}) imgsz={args.imgsz} | 프레임 {done}/{args.frames}' + ('  ※ 메모리 부족으로 중단' if abort.is_set() else ''))
print(f'{"단계":<14}{"보드 사용":>10}{"(순간최대)":>11}{"RSS":>8}{"torch할당":>10}{"torch예약":>10}   (MB)')
for n, used, rs, a, rv in rows:
    print(f'{n:<14}{used:>10.0f}{peak.get(n, used):>11.0f}{rs:>8.0f}{a:>10.0f}{rv:>10.0f}')
for n in ('모델 로딩 중', '워밍업 중', '추론 중'):
    if n in peak:
        print(f'{n:<14}{"":>10}{peak[n]:>11.0f}')
used = {n: u for n, u, *_ in rows}
run_peak = max(peak.values())
print(f'\n모델 때문에 늘어난 양 (CUDA 초기화 → 워밍업 후): {used["워밍업 후"] - used["CUDA 초기화"]:+.0f}MB')
print(f'전체 증가 (시작 → 최대): {run_peak - base:+.0f}MB, 보드 사용 최대 {run_peak:.0f}MB, 가용 최소 {min_avail[0]:.0f}MB')
print(f'CUDA mem_get_info: free {free / MB:.0f} / total {tot / MB:.0f}MB (Jetson에선 시스템 RAM 기준), torch 할당 최대 {torch.cuda.max_memory_allocated() / MB:.0f}MB')
if wall:
    med, p95 = st.median(wall), sorted(wall)[max(int(len(wall) * .95) - 1, 0)]
    print(f'속도: 호출 전체 중앙값 {med:.1f}ms (≈{1000 / med:.1f}fps), p95 {p95:.1f}ms | 검출 {dets}개, 검출 프레임 {with_det}/{done}')

csv_path = Path(args.csv)
csv_path.parent.mkdir(parents=True, exist_ok=True)
new = not csv_path.exists()
with csv_path.open('a', newline='') as f:
    w = csv.writer(f)
    if new:
        w.writerow(['time', 'tag', 'model', 'arch', 'imgsz', 'frames', 'aborted', 'base_mb', 'cuda_init_mb', 'warm_mb', 'peak_mb',
                    'model_delta_mb', 'total_delta_mb', 'min_avail_mb', 'rss_peak_mb', 'torch_alloc_peak_mb', 'torch_reserved_mb',
                    'med_ms', 'p95_ms', 'dets', 'det_frames', 'backend'])
    w.writerow([time.strftime('%F %T'), args.tag, Path(args.model).name, arch, args.imgsz, done, int(abort.is_set()),
                round(base), round(used['CUDA 초기화']), round(used['워밍업 후']), round(run_peak),
                round(used['워밍업 후'] - used['CUDA 초기화']), round(run_peak - base), round(min_avail[0]), round(rss_peak[0]),
                round(torch.cuda.max_memory_allocated() / MB), round(rows[-1][4]),
                round(st.median(wall), 1) if wall else '', round(p95, 1) if wall else '', dets, with_det, args.backend])
print(f'→ {csv_path}')
