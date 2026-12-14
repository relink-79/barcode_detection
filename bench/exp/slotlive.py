#!/usr/bin/env python3
"""E2 라이브 측정: 실제 보드에서 YOLO(TRT) + 해독 정책 하나를 같은 영상으로 돌려 시간·전력·재현율을 잰다 (E1 모의 결과의 검증).
expbench.py 는 수정하지 않는다(다른 대기열이 쓰는 파일). 처리는 기존 baseline 과 같은 동기 루프: 검출 → (정책) → 해독 → 다음 프레임, 해독 워커 없음.

정책 --policy
  A   모든 박스 7변형 (기준선)      A3 모든 박스 3변형(color,gray_4x,clahe_4x)      A1 모든 박스 clahe_4x 만
  B   Track-ID 캐시: tracker.py(LK+IoU 헝가리안)로 ID 를 붙이고 코드를 읽은 트랙은 건너뜀, 7변형 (기존 --track --dedup cache)
  D   Spatial SlotMap(slotmap.py): 미확정 슬롯은 3변형, own 코드 실패 3회째부터 7변형, 확정된 슬롯은 건너뜀      D1 같은데 1단계가 clahe_4x
  A1R A1 + 회전 변형(E5, slotmap.ROT = 4배 확대 후 -8도): clahe_4x 가 박스 안 코드를 못 읽은 박스에만 회전 변형을 추가로 시도
  DR  D + 7변형으로 올라가는 단계(own 실패 3회째부터)에 회전 변형을 추가
이동량 --motion (D/D1 만): inline = 처리 경로에서 직전 '처리한' 프레임과의 phase correlation(E1 pair 규칙), thread = 입력 스레드에서 모든 프레임에 대해 계산(누적, E1 의 추론을 검증)
입력 --fps 30 = 실시간(처리가 느리면 최신 프레임만 처리, 나머지는 버림) / --fps 0 = 모든 프레임 순차 처리(고정 작업량)
결과: <out>/<name>/rep<i>-<시각>/{summary.json, codes.json(책 코드별 처음 읽힌 프레임·world-x 중앙값), frames.csv, config.json, tegrastats.log}
"""
import argparse
import csv
import json
import math
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from decoders import ALL  # noqa: E402
from sensors import Sensors  # noqa: E402
from slotmap import ROT, SHELF, SUB3, SlotMap, decode, own_codes  # noqa: E402
from tracker import Tracker  # noqa: E402

VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--policy', required=True, choices=['A', 'A3', 'A1', 'A1R', 'B', 'D', 'D1', 'DR'])
p.add_argument('--motion', choices=['inline', 'thread'], default='inline')
p.add_argument('--model', default=str(HERE.parent / 'engines/yolom_960_fp16.engine'))
p.add_argument('--imgsz', type=int, default=960)
p.add_argument('--conf', type=float, default=0.25)
p.add_argument('--iou', type=float, default=0.7)
p.add_argument('--margin', type=int, default=20)
p.add_argument('--fps', type=float, default=30, help='0 = 모든 프레임 순차 처리(고정 작업량)')
p.add_argument('--max-seconds', type=float, default=0)
p.add_argument('--reps', type=int, default=1)
p.add_argument('--cooldown', type=float, default=58, help='각 반복 전 tj 가 이 온도 이하가 될 때까지 대기(최대 120초)')
p.add_argument('--out', default=str(HERE.parent / 'results/slot_live'))
args = p.parse_args()
perf = time.perf_counter
ms = lambda a: (perf() - a) * 1000
pct = lambda v, q: float(np.percentile(v, q)) if len(v) else float('nan')
GT = set(json.load(open(HERE / 'gt_books.json'))['gt'])
VARS = dict(A=tuple(ALL), A3=SUB3, A1=('clahe_4x',), A1R=('clahe_4x',)).get(args.policy)
SLOT = args.policy in ('D', 'D1', 'DR')

cap0 = cv2.VideoCapture(VIDEO)
NTOT, SRC_FPS = int(cap0.get(cv2.CAP_PROP_FRAME_COUNT)), cap0.get(cv2.CAP_PROP_FPS) or 30
N = min(NTOT, int(args.max_seconds * SRC_FPS)) if args.max_seconds else NTOT
ok, first = cap0.read()
H, W = first.shape[:2]
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

torch.set_num_threads(1)
det = YOLO(args.model, task='detect')
kw = dict(imgsz=args.imgsz, conf=args.conf, iou=args.iou, rect=False, device='cuda', verbose=False)


def detect(frame):
    r = det.predict(frame, **kw)[0]
    xyxy, cls = r.boxes.xyxy.cpu().tolist(), r.boxes.cls.cpu().tolist()
    return [b for b, c in zip(xyxy, cls) if r.names[int(c)] == '1D']


def gray480(f):
    return cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)


WIN = cv2.createHanningWindow((480, 270), cv2.CV_32F)
for _ in range(5):
    detect(first)
torch.cuda.synchronize()
for _ in range(3):
    decode(first[300:500, 600:1200].copy(), 600, 300, ALL)
    decode(first[300:500, 600:1200].copy(), 600, 300, (ROT,))
cv2.phaseCorrelate(gray480(first), gray480(first), WIN)


def crop_box(frame, box):
    x1, y1, x2, y2 = [round(v, 2) for v in box]
    a, b, c, d = max(0, math.floor(x1) - args.margin), max(0, math.floor(y1) - args.margin), min(W, math.ceil(x2) + args.margin), min(H, math.ceil(y2) + args.margin)
    return (frame[b:d, a:c].copy(), a, b) if c > a and d > b else None


def run_once(rep):
    out = Path(args.out) / args.name / f'rep{rep}-{datetime.now():%Y%m%d-%H%M%S}'
    out.mkdir(parents=True)
    (out / 'config.json').write_text(json.dumps(vars(args), indent=1))
    sensors = Sensors(out)
    t_w = time.time()
    while sensors.tj > args.cooldown and time.time() - t_w < 120:
        time.sleep(5)
    tj_before = sensors.tj
    unique, wx, rows = {}, {}, []
    cnt = dict(jobs=0, vruns=0, skipped=0, rot=0)
    sm = SlotMap(tier1=SUB3 if args.policy in ('D', 'DR') else ('clahe_4x',), need=2, escalate=3) if SLOT else None
    tracker = Tracker(W=W, H=H) if args.policy == 'B' else None
    st = dict(prev=None, cum=0.0, n=0)
    T0 = [0.0]

    # ---- 입력 ----
    cond, slot, done_flag = threading.Condition(), [None], [False]

    def reader():  # 카메라 흉내. thread 모션이면 여기서 모든 프레임의 이동량을 누적한다
        c = cv2.VideoCapture(VIDEO)
        T0[0] = perf()
        prev, cum = None, 0.0
        for k in range(N):
            okk, f = c.read()
            if not okk:
                break
            if SLOT and args.motion == 'thread':
                g = gray480(f)
                if prev is not None:
                    (dx, _), _ = cv2.phaseCorrelate(prev, g, WIN)
                    cum += dx * 4
                prev = g
            d = T0[0] + k / args.fps - perf()
            if d > 0:
                time.sleep(d)
            with cond:
                slot[0] = (k, perf(), f, cum)
                cond.notify()
        with cond:
            done_flag[0] = True
            cond.notify()

    seq = dict(cap=None, k=0)

    def get(last):
        if args.fps <= 0:  # 순차: 모든 프레임
            if seq['cap'] is None:
                seq['cap'] = cv2.VideoCapture(VIDEO); T0[0] = perf()
            if seq['k'] >= N:
                return None
            okk, f = seq['cap'].read()
            if not okk:
                return None
            seq['k'] += 1
            return seq['k'] - 1, perf(), f, 0.0
        with cond:
            while (slot[0] is None or slot[0][0] == last) and not done_flag[0]:
                cond.wait()
            return None if (slot[0] is None or slot[0][0] == last) else slot[0]

    def record(texts, k):
        now = perf() - T0[0]
        for t in texts:
            unique.setdefault(t, dict(first_k=k, t=now))

    # ---- 프레임 하나 ----
    def step(frame, k, cumT):
        r = dict(k=k, yolo=0.0, motion=0.0, track=0.0, decode=0.0, rot=0.0, boxes=0, jobs=0, skipped=0)
        if tracker:
            a = perf(); tracker.propagate(frame); r['track'] = ms(a)
        a = perf(); dets = detect(frame); r['yolo'] = ms(a)
        if tracker:
            a = perf(); tracker.update([(*b, 1.0) for b in dets], st['n']); r['track'] += ms(a)
            items, tr = [], []
            for t in tracker.tracks:
                cb = crop_box(frame, t.box) if t.misses == 0 else None
                if cb:
                    items.append((t.box, *cb)); tr.append(t)
        else:
            items = [(b, *cb) for b in dets for cb in [crop_box(frame, b)] if cb]
        r['boxes'] = len(items)
        a0 = perf()
        if SLOT:
            if args.motion == 'inline':
                a = perf(); g = gray480(frame)
                if st['prev'] is not None:
                    (dx, _), _ = cv2.phaseCorrelate(st['prev'], g, WIN)
                    st['cum'] += dx * 4
                st['prev'] = g; r['motion'] = ms(a); cumk = st['cum']
            else:
                cumk = cumT
            a0 = perf()
            acts = sm.plan(k, [it[0] for it in items], cumk)
            for (box, crop, ox, oy), (vs, s_idx, w) in zip(items, acts):
                if vs is None:
                    r['skipped'] += 1
                    wx.setdefault(sm.slots[s_idx].conf, []).append(w)
                    continue
                res = decode(crop, ox, oy, vs)
                if args.policy == 'DR' and len(vs) == len(ALL):  # 7변형 단계에서만 회전 변형 추가
                    a = perf(); res = res + decode(crop, ox, oy, (ROT,)); r['rot'] += ms(a); cnt['rot'] += 1; cnt['vruns'] += 1
                own = own_codes(res, box)
                if s_idx is not None:
                    sm.observe(k, s_idx, w, own)
                    if len(own) == 1:
                        wx.setdefault(next(iter(own)), []).append(w)
                record({t for t, _, _ in res}, k)
                r['jobs'] += 1; cnt['vruns'] += len(vs)
        elif tracker:
            for (box, crop, ox, oy), t in zip(items, tr):
                if t.decoded:
                    r['skipped'] += 1
                    continue
                res = decode(crop, ox, oy, tuple(ALL))
                for x in {t_ for t_, _, _ in res}:
                    t.decoded.setdefault(x, k)
                record({t_ for t_, _, _ in res}, k)
                r['jobs'] += 1; cnt['vruns'] += len(ALL)
        else:
            for box, crop, ox, oy in items:
                res = decode(crop, ox, oy, VARS)
                if args.policy == 'A1R' and not own_codes(res, box):  # 기본 변형이 박스 안 코드를 못 읽은 박스만
                    a = perf(); res = res + decode(crop, ox, oy, (ROT,)); r['rot'] += ms(a); cnt['rot'] += 1; cnt['vruns'] += 1
                record({t for t, _, _ in res}, k)
                r['jobs'] += 1; cnt['vruns'] += len(VARS)
        r['decode'] = ms(a0)  # 정책 판단 + 해독 (이동량·추적·검출 제외)
        st['n'] += 1
        cnt['jobs'] += r['jobs']; cnt['skipped'] += r['skipped']
        return r

    # ---- 실행 ----
    sensors.start()
    if args.fps > 0:
        threading.Thread(target=reader, daemon=True).start()
    t_start, last = perf(), -1
    while True:
        it = get(last)
        if it is None:
            break
        k, tcap, frame, cumT = it
        last = k
        tpick = perf()
        r = step(frame, k, cumT)
        r['t_end'], r['tcap'], r['tpick'] = perf(), tcap, tpick
        rows.append(r)
    t_end = perf()
    hw = sensors.stop()

    # ---- 요약 ----
    P, dur = len(rows), t_end - t_start
    for r in rows:
        r['total'], r['lag'], r['wait'] = (r['t_end'] - r['tpick']) * 1000, (r['t_end'] - r['tcap']) * 1000, (r['tpick'] - r['tcap']) * 1000
    col = lambda key: [r[key] for r in rows]
    books = {t for t in unique if not SHELF.fullmatch(t)}
    tot, lag, boxed = col('total'), col('lag'), [r['total'] for r in rows if r['boxes']]
    summary = dict(name=args.name, policy=args.policy, motion=args.motion if SLOT else None, fps=args.fps, frames_total=N, processed=P, dropped=N - P, drop_pct=(N - P) / N * 100,
                   proc_fps=P / dur, duration_s=dur, ms_mean=float(np.mean(tot)), ms_p50=pct(tot, 50), ms_p95=pct(tot, 95), ms_p99=pct(tot, 99), ms_p95_boxed=pct(boxed, 95),
                   lag_p50_ms=pct(lag, 50), lag_p95_ms=pct(lag, 95), lag_p99_ms=pct(lag, 99), yolo_ms=float(np.mean(col('yolo'))), motion_ms=float(np.mean(col('motion'))),
                   track_ms=float(np.mean(col('track'))), decode_ms=float(np.mean(col('decode'))), rot_ms=float(np.mean(col('rot'))), rot_runs=cnt['rot'], boxes_per_frame=float(np.mean(col('boxes'))),
                   jobs=cnt['jobs'], var_runs=cnt['vruns'], skipped=cnt['skipped'], gt=len(books & GT), gt_total=len(GT), extra=len(books - GT), unique_total=len(unique),
                   tj_before=tj_before, energy_j_per_gt=hw['energy_j'] / max(len(books & GT), 1), **hw)
    if sm:
        summary.update(sm.summary())
    if tracker:
        summary['tracks_created'] = tracker.created
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    codes = {t: dict(first_k=e['first_k'], first_t=round(e['t'], 3), book=t in books, gt=t in GT,
                     **({'wx_med': float(np.median(wx[t])), 'wx_n': len(wx[t])} if t in wx and t in books else {})) for t, e in unique.items()}
    (out / 'codes.json').write_text(json.dumps(codes, ensure_ascii=False))
    keys = ['k', 'wait', 'yolo', 'motion', 'track', 'decode', 'rot', 'boxes', 'jobs', 'skipped', 'total', 'lag']
    with open(out / 'frames.csv', 'w', newline='') as f_:
        w_ = csv.writer(f_)
        w_.writerow(keys)
        w_.writerows([[round(r[k_], 2) if isinstance(r[k_], float) else r[k_] for k_ in keys] for r in rows])
    print(f'[{args.name} rep{rep}] 처리 {P}/{N}프레임 ({summary["proc_fps"]:.1f}fps) | GT {summary["gt"]}/{len(GT)} +{summary["extra"]} | ms/프레임 평균 {summary["ms_mean"]:.1f} p95 {summary["ms_p95"]:.0f} '
          f'| 작업 {cnt["jobs"]} 생략 {cnt["skipped"]} | 지연 p50/p95 {summary["lag_p50_ms"]:.0f}/{summary["lag_p95_ms"]:.0f}ms | 전력 {hw["power_mean_w"]:.1f}W | tj {hw["tj_max"]:.0f}°C | {out}', flush=True)


for rep in range(1, args.reps + 1):
    run_once(rep)
