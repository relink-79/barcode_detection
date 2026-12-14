#!/usr/bin/env python3
"""실험 하니스: 영상을 30fps 실시간으로 흘려보내며(느리면 최신 프레임만 처리, 나머지는 건너뜀) 한 설정을 측정한다.
기존 Baseline 코드(realtime_decode.py, yolo_lenet)는 수정하지 않는다. 실험별 옵션으로 켜고 끈다 → Ablation 가능.
Baseline(Exp 0) = 옵션 없이: YOLO(.pt FP32, 960) → 1D 크롭(여백 20) → 7변형 해독, 동기 처리, LENet 없음.

옵션 요약
 --mode direct --direct full|down|tile2|tile3|grid2x3_ov20   Exp2 YOLO 없이 직접 해독 (grid<행>x<열>_ov<겹침%>: 추가 실험 nd1)
 --imgsz N --model X                              Exp1/Exp7 YOLO 입력 크기·백엔드(.pt/.engine). 해독은 항상 원본 프레임에서 자른 ROI.
 --track --interval N                             Exp3 N프레임마다 YOLO, 사이는 광학 흐름 추적
 --dedup cache|retry|priority [--max-attempts --backoff --budget-ms] [--sharp-ratio R]   Exp4 중복 해독 제거 (--track 필요)
 --variants a,b --formats code128 --no-rotate --no-downscale --no-invert --early-exit --margin M --parallel-rois W   Exp5 해독 최적화
 --workers W [--queue Q --qpolicy drop_oldest|drop_new|block]   Exp6 YOLO(GPU)와 해독(CPU 워커 W개)을 겹치는 비동기 파이프라인
 --reps 3                                          같은 설정을 반복(각 반복은 별도 폴더, 사이에 냉각)
 --prof                                            E9: --nd(hybrid)+--workers 에서 해독 단계별 시간(벽시계·스레드 CPU)을 frames_prof.csv·roi_prof.csv·prof_meta.json 에 더 남긴다(기본 꺼짐, 성능 측정용이 아님)
결과: results/exp/<name>/rep<i>-<시각>/{summary.json, frames.csv, codes.json, config.json, tegrastats.log}
"""
import argparse
import csv
import json
import math
import queue
import statistics as st
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from decoders import ALL, Decoder, direct_decode  # noqa: E402
from sensors import Sensors  # noqa: E402
from tracker import Tracker  # noqa: E402

VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
PT = '/home/jetson/cho/BarBeR_Models/Saved Models/yolom_640_0.pt'
REF = '/home/jetson/cho/bench/results/rt-nolenet-m1280-free-20261202-215824/codes.json'  # 기준 집합: 1280 전 프레임 처리(정답 아님)

p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--model', default=PT)
p.add_argument('--mode', choices=['yolo', 'direct'], default='yolo')
p.add_argument('--nd', default='', help='non-DNN 파이프라인 설정 문자열 (nd.py 상단 설명 참고). --mode direct 와 함께')
p.add_argument('--direct', default='full', help='full|down|tile2|tile3|grid<행>x<열>[_ov<겹침%%>] (decoders.parse_tiling)')
p.add_argument('--imgsz', type=int, default=960)
p.add_argument('--conf', type=float, default=0.25)
p.add_argument('--iou', type=float, default=0.7)
p.add_argument('--margin', type=int, default=20)
p.add_argument('--interval', type=int, default=1)
p.add_argument('--track', action='store_true')
p.add_argument('--dedup', choices=['none', 'cache', 'retry', 'priority'], default='none')
p.add_argument('--max-attempts', type=int, default=3)
p.add_argument('--backoff', type=int, default=5)
p.add_argument('--budget-ms', type=float, default=0)
p.add_argument('--sharp-ratio', type=float, default=0)
p.add_argument('--dump-overlay', action='store_true', help='결과 영상용: 처리한 프레임마다 ROI 박스·읽은 코드를 overlay.jsonl로 저장(기본 꺼짐, 타이밍 실험 설정은 영향 없음)')
p.add_argument('--dump-obs', action='store_true', help='E7: --nd 의 코드마다 (프레임, 중심 x, 중심 y) 관측을 obs.json 으로 저장(기본 꺼짐, 끄면 기존과 같은 출력)')
p.add_argument('--motion', choices=['none', 'thread'], default='none', help='E7: thread = 입력 스레드에서 매 프레임 화면 이동량(phase correlation, slotlive.py thread 모드와 같은 정의)을 계산해 motion.csv 로 저장. 이동량 시간은 tcap 뒤에 들어가 지연에 포함됨')
p.add_argument('--live-judge', action='store_true', help='E8: 읽힌 코드를 판정 스레드(live_judge.LiveJudge)에 넘겨 서가 배정·오배가 판정을 주행 중에 한다. --dump-obs 와 --motion thread 가 필요(기본 꺼짐, 끄면 기존과 같은 실행)')
p.add_argument('--emit', default='', help='E8: HOST:PORT 로 판정 이벤트를 UDP(연결 안 한 소켓, 한 줄 JSON = 데이터그램 하나)로 보낸다. 예외는 세고 무시. 없으면 events.jsonl 만 쓴다')
p.add_argument('--prof', action='store_true', help='E9: 해독 단계별 시간 기록(nd.py prof). --nd 와 --workers 가 필요. 기본 꺼짐: 끄면 기존과 같은 실행·같은 출력(해독 결과는 켜도 같다). 켠 실행은 성능 측정으로 세지 않는다')
p.add_argument('--audit', action='store_true', help='진단: 캐시된 트랙도 10프레임마다 다시 읽어 ID 오매칭 비율을 본다(타이밍 실험엔 쓰지 말 것)')
p.add_argument('--variants', default='all')
p.add_argument('--formats', choices=['linear', 'code128'], default='linear')
p.add_argument('--no-rotate', action='store_true')
p.add_argument('--no-downscale', action='store_true')
p.add_argument('--no-invert', action='store_true')
p.add_argument('--early-exit', action='store_true')
p.add_argument('--parallel-rois', type=int, default=0)
p.add_argument('--workers', type=int, default=0)
p.add_argument('--queue', type=int, default=4)
p.add_argument('--qpolicy', choices=['drop_oldest', 'drop_new', 'block'], default='drop_oldest')
p.add_argument('--fps', type=float, default=30)
p.add_argument('--max-seconds', type=float, default=0)
p.add_argument('--reps', type=int, default=1)
p.add_argument('--cooldown', type=float, default=58, help='각 반복 전 tj가 이 온도 이하가 될 때까지 대기(최대 120초). 시작 온도는 tj_before로 기록')
p.add_argument('--out', default=str(HERE.parent / 'results' / 'exp'))
args = p.parse_args()
assert not args.dump_obs or args.nd, '--dump-obs 는 --nd 가 필요하다'
assert not args.live_judge or (args.dump_obs and args.motion == 'thread'), '--live-judge 는 --dump-obs 와 --motion thread 가 필요하다'
assert not args.emit or args.live_judge, '--emit 은 --live-judge 가 필요하다'
assert not args.prof or (args.nd and args.workers), '--prof 는 --nd 와 --workers 가 필요하다'
if args.dedup != 'none' or args.interval > 1 or args.sharp_ratio:
    assert args.track, '--dedup / --interval>1 / --sharp-ratio 는 --track 이 필요하다'
perf = time.perf_counter
ms = lambda a: (perf() - a) * 1000
pct = lambda v, q: float(np.percentile(v, q)) if len(v) else float('nan')

# ---------- 준비 (워밍업은 측정에서 제외) ----------
cap0 = cv2.VideoCapture(VIDEO)
NTOT, SRC_FPS = int(cap0.get(cv2.CAP_PROP_FRAME_COUNT)), cap0.get(cv2.CAP_PROP_FPS) or 30
N = min(NTOT, int(args.max_seconds * SRC_FPS)) if args.max_seconds else NTOT
ok, first = cap0.read()
H, W = first.shape[:2]
if args.mode == 'yolo':
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(1)
    det = YOLO(args.model, task='detect')
    kw = dict(imgsz=args.imgsz, conf=args.conf, iou=args.iou, rect=False, device='cuda', verbose=False)

    def detect(frame):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        r = det.predict(frame, **kw)[0]
        e1.record()
        a = perf()
        xyxy, cls, cf = r.boxes.xyxy.cpu().tolist(), r.boxes.cls.cpu().tolist(), r.boxes.conf.cpu().tolist()  # GPU→CPU 복사 + 동기화
        d2h = ms(a)
        e1.synchronize()
        sp = r.speed
        dets = [(b[0], b[1], b[2], b[3], c) for b, k_, c in zip(xyxy, cls, cf) if r.names[int(k_)] == '1D']
        return dets, dict(pre=sp['preprocess'], inf=sp['inference'], post=sp['postprocess'], d2h=d2h, gpu=e0.elapsed_time(e1))
    for _ in range(5):
        detect(first)
    torch.cuda.synchronize()
variants = ALL if args.variants == 'all' else args.variants.split(',')
decoder = Decoder(variants, args.formats, not args.no_rotate, not args.no_downscale, not args.no_invert, args.early_exit)
for _ in range(3):
    decoder(first[300:500, 600:1200])
ndp = None
if args.nd:  # non-DNN 파이프라인 (워커 모드에서는 이것이 프레임 단위 해독기)
    from nd import NDPipeline
    ndp = NDPipeline(args.nd, W, H, prof=args.prof)
    decoder = ndp
    for _ in range(3):  # 워밍업(CUDA 초기화·라이브러리 로드를 측정 밖으로)
        ndp(first)
    ndp.stats.update(frames=0, regions=0)
    if args.prof:
        ndp.take_prof()  # 워밍업 기록은 버린다
def gray480(f):  # slotlive.py·dump_cache.py 와 같은 정의: 480x270 INTER_AREA, gray, float32
    return cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)


WIN = cv2.createHanningWindow((480, 270), cv2.CV_32F)
if args.live_judge:  # E8: 목록 엑셀 읽기는 준비 단계(측정 밖). 옵션이 꺼져 있으면 아무것도 import 하지 않는다
    import socket
    import live_judge  # noqa: E402
    CAT = live_judge.load_catalog()
if args.motion == 'thread':
    for _ in range(3):
        cv2.phaseCorrelate(gray480(first), gray480(first), WIN)  # 워밍업(측정 밖)
ref = {(c['format'], c['text']): c['first_frame'] for c in json.load(open(REF)) if '128' in c['format']}
pool = ThreadPoolExecutor(args.parallel_rois) if args.parallel_rois else None
is128 = lambda f: '128' in f
is_weak = lambda f, t: ('ITF' in f and len(t) < 6) or 'Codabar' in f


def crop_box(frame, box, m):
    x1, y1, x2, y2 = [round(v, 2) for v in box]
    a, b, c, d = max(0, math.floor(x1) - m), max(0, math.floor(y1) - m), min(W, math.ceil(x2) + m), min(H, math.ceil(y2) + m)
    return frame[b:d, a:c].copy() if c > a and d > b else None


STAGES = ['gray', 'tile', 'roi_find', 'rf_resize', 'rf_grad', 'rf_thresh', 'rf_box', 'skipcov', 'roi_dec', 'call']  # nd.py prof 기록의 (벽시계, 스레드 CPU) 쌍. 앞 5개 중 gray·tile·roi_find·skipcov·roi_dec 가 겹치지 않는 최상위 단계
TOP = ['gray', 'tile', 'roi_find', 'skipcov', 'roi_dec']


def write_prof(out, profrows, t0, meta):
    """E9 --prof 출력: frames_prof.csv(job 한 줄), roi_prof.csv(영역 한 줄), prof_meta.json. 시각은 입력 스레드 시작(T0) 기준 ms."""
    import importlib.metadata
    ms_ = lambda v: round(v * 1000, 4)
    fcols = ['k', 'wid', 't_q_ms', 't_start_ms', 't_end_ms', 'qwait_ms', 'dec_ms', 'dec_cpu_ms', 'fin_ms'] + [f'{s_}_{x}' for s_ in STAGES for x in ('w', 'c')] + \
            ['stage_sum_ms', 'n_tile_reg', 'n_cand', 'n_roi_raw', 'n_roi_dec', 'n_found', 'tile_up_w', 'tile_zx_w', 'tile_zx_c', 'roi_up_w', 'roi_up_c', 'roi_zx_w', 'roi_zx_c', 'roi_ok', 'roi_reg']
    n_max = 0
    with open(out / 'frames_prof.csv', 'w', newline='') as ff, open(out / 'roi_prof.csv', 'w', newline='') as fr_:
        wf, wr = csv.writer(ff), csv.writer(fr_)
        wf.writerow(fcols)
        wr.writerow(['k', 'wid', 'kind', 'idx', 'w', 'h', 'orient', 'up_ms', 'up_cpu_ms', 'zx_ms', 'zx_cpu_ms', 'nfound'])
        for pr in sorted(profrows, key=lambda d: d['t0']):
            rec = pr['rec'] or dict(regions=[])
            st = {s_: rec.get(s_, (0.0, 0.0)) for s_ in STAGES}
            tile = [g for g in rec['regions'] if g[0] == 0]
            roi = [g for g in rec['regions'] if g[0] == 1]
            n_max += int(rec.get('n_cand', 0) > meta['max_rois'])
            row = [pr['k'], pr['wid'], ms_(pr['tq'] - t0), ms_(pr['t0'] - t0), ms_(pr['t1'] - t0), ms_(pr['t0'] - pr['tq']), ms_(pr['t1'] - pr['t0']), ms_(pr['dec_cpu']), round(pr['fin_ms'], 4)]
            row += [ms_(v) for s_ in STAGES for v in st[s_]]
            row += [ms_(sum(st[s_][0] for s_ in TOP)), len(tile), rec.get('n_cand', 0), rec.get('n_roi_raw', 0), rec.get('n_roi_dec', 0), rec.get('n_found', 0),
                    ms_(sum(g[4] for g in tile)), ms_(sum(g[6] for g in tile)), ms_(sum(g[7] for g in tile)),
                    ms_(sum(g[4] for g in roi)), ms_(sum(g[5] for g in roi)), ms_(sum(g[6] for g in roi)), ms_(sum(g[7] for g in roi)), sum(1 for g in roi if g[8] > 0), len(roi)]
            wf.writerow(row)
            for kind, grp in (('tile', tile), ('roi', roi)):
                for i, g in enumerate(grp):
                    wr.writerow([pr['k'], pr['wid'], kind, i, g[1], g[2], g[3], ms_(g[4]), ms_(g[5]), ms_(g[6]), ms_(g[7]), g[8]])
    meta = dict(meta, frames_max_rois=n_max, n_prof_jobs=len(profrows), cv2_num_threads=cv2.getNumThreads(), cv2_use_optimized=cv2.useOptimized(),
                zxing_cpp_version=importlib.metadata.version('zxing-cpp'), opencv_version=cv2.__version__)
    (out / 'prof_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))


def run_once(rep):
    out = Path(args.out) / args.name / f'rep{rep}-{datetime.now():%Y%m%d-%H%M%S}'
    out.mkdir(parents=True)
    (out / 'config.json').write_text(json.dumps(vars(args), indent=1))
    sensors = Sensors(out)
    t_w = time.time()
    while sensors.tj > args.cooldown and time.time() - t_w < 120:
        time.sleep(5)
    tj_before = sensors.tj
    tracker = Tracker(W=W, H=H) if args.track else None
    lock = threading.Lock()
    unique, rows, frames, read_ms = {}, [], {}, []
    cnt = dict(job_drop=0, qmax=0, audit_n=0, audit_bad=0, audit_noread=0, audit_partial=0, jobs=0, decode_calls=0)
    jobs_lat, state = [], dict(n=0)
    profrows = []  # --prof: worker_prof 가 job 마다 하나씩 넣는다(list.append 는 스레드 안전)
    ov = {}  # --dump-overlay: 프레임 번호 → [{box, codes, tid, tried}]
    obs = {}  # --dump-obs: 텍스트 → [[프레임, cx, cy]]
    mot_ms, mot_rows = [], []  # --motion thread: 프레임당 이동량 계산 시간, (k, dx, dy, resp, cum)
    judge_q, cur_k, judge_ms, jstat = queue.SimpleQueue(), [-1], [], dict(errors=0)  # --live-judge: (k, text, cx) 큐, 메인 루프가 처리한 최신 k, 처리 시간(ms), 전송 오류 수
    judge = None

    # ---- 입력: 카메라 흉내(스레드). 처리가 느리면 최신 프레임만 남기고 나머지는 건너뜀 ----
    cond, slot, done_flag = threading.Condition(), [None], [False]
    T0 = [0.0]

    def reader():
        c = cv2.VideoCapture(VIDEO)
        T0[0] = perf()
        prev, cum = None, 0.0
        for k in range(N):
            a = perf()
            okk, f = c.read()
            read_ms.append(ms(a))
            if not okk:
                break
            d = T0[0] + k / args.fps - perf()
            if d > 0:
                time.sleep(d)
            tcap = perf()  # 카메라 도착 시각(속도 맞추기 직후). 아래 이동량 계산은 이 뒤라서 지연(lag)에 포함된다
            if args.motion == 'thread':
                a = perf()
                g = gray480(f)
                dx = dy = resp = 0.0
                if prev is not None:
                    (dx, dy), resp = cv2.phaseCorrelate(prev, g, WIN)
                    dx, dy = dx * 4, dy * 4  # 원본 해상도 px (dump_cache.py 의 dx 와 같은 단위)
                    cum += dx
                prev = g
                mot_ms.append(ms(a))
                mot_rows.append((k, dx, dy, resp, cum))
            with cond:
                slot[0] = (k, tcap, f)
                cond.notify()
        with cond:
            done_flag[0] = True
            cond.notify()

    JSTOP = object()

    def judge_loop():  # --live-judge: 판정 스레드 1개. 큐를 비우며 feed, 메인 루프가 처리한 최신 k 로 tick. 처리 시간은 feed 호출과 '이벤트를 낸 tick' 하나씩을 한 번으로 잰다
        while True:
            try:
                it = judge_q.get(timeout=0.05)
            except queue.Empty:
                it = None
            if it is JSTOP:
                break
            try:
                if it is not None:
                    a = perf()
                    judge.feed(*it)
                    judge_ms.append(ms(a))
                if cur_k[0] > judge.k_now:
                    n0, a = judge.stats['events'], perf()
                    judge.tick(cur_k[0])
                    if judge.stats['events'] > n0:
                        judge_ms.append(ms(a))
            except Exception:  # 판정 오류가 측정 실행을 멈추지 않게. 횟수는 summary 에 남긴다
                jstat['exc'] = jstat.get('exc', 0) + 1
                if jstat['exc'] == 1:
                    import traceback
                    traceback.print_exc()

    def record(codes, k, now):  # lock 안에서 호출
        for c in codes:
            e = unique.setdefault((c['format'], c['text']), dict(first_k=k, t=now - T0[0], variants=set()))
            e['variants'].update(c['variants'])

    def finalize(j, codes, now, dec_ms, qwait=0.0):
        with lock:
            cnt['decode_calls'] += 1
            record(codes, j['k'], now)
            if args.dump_obs:
                for c in codes:
                    if c.get('c') is not None:
                        obs.setdefault(c['text'], []).append([j['k'], round(c['c'][0], 1), round(c['c'][1], 1)])
                        if args.live_judge:
                            judge_q.put((j['k'], c['text'], round(c['c'][0], 1)))  # 판정 계산은 판정 스레드에서(여기서는 넣기만)
            t = j['track']
            if t is not None:
                t.inflight = False
                if j.get('audit'):
                    cnt['audit_n'] += 1
                    keys = {(c['format'], c['text']) for c in codes}
                    if not keys:
                        cnt['audit_noread'] += 1       # 다시 읽었더니 아무것도 안 읽힘(블러 등) — 오매칭 아님
                    elif keys.isdisjoint(t.decoded):
                        cnt['audit_bad'] += 1          # 캐시된 코드와 하나도 안 겹침 → ID가 다른 바코드로 넘어간 오매칭
                    elif keys != set(t.decoded):
                        cnt['audit_partial'] += 1      # 겹치지만 다름(여백 안에 이웃 바코드가 같이 읽힘 등)
                else:
                    t.attempts += 1
                    t.last_try = j['n']
                    if j['sharp'] is not None:
                        t.best_sharp = max(t.best_sharp, j['sharp'])
                    for c in codes:
                        t.decoded.setdefault((c['format'], c['text']), j['k'])
            jobs_lat.append((now - j['tcap']) * 1000)
            if args.dump_overlay:
                ov.setdefault(j['k'], []).append(dict(box=j['box'], codes=[c['text'] for c in codes], tid=t.id if t is not None else None, tried=True))
            fr = frames.get(j['k'])
            if fr is not None:
                fr['dec'] += dec_ms
                fr['qwait'] = max(fr['qwait'], qwait)
                fr['job_done'] = max(fr['job_done'], now)

    def select(jobs, n):
        out_ = []
        for j in jobs:
            t = j['track']
            if args.dedup != 'none':
                with lock:
                    if t.inflight:
                        continue
                    if t.decoded:
                        if args.audit and n % 10 == 0:
                            j['audit'] = True
                            out_.append(j)
                        continue
                    if args.dedup in ('retry', 'priority') and t.attempts >= args.max_attempts and (n - t.last_try) < args.backoff:
                        continue
            j['sharp'] = None
            if args.sharp_ratio:
                s = float(cv2.Laplacian(cv2.cvtColor(j['crop'], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                j['sharp'] = s
                if t is not None and t.attempts > 0 and s < args.sharp_ratio * t.best_sharp:
                    continue
            out_.append(j)
        if args.dedup == 'priority':
            out_.sort(key=lambda j: (j['track'].attempts, -(j['sharp'] or 0)))
        return out_

    # ---- 비동기 해독 워커 (Exp6) ----
    jobq = queue.Queue(maxsize=args.queue) if args.workers else None

    def release(j):
        if j['track'] is not None:
            j['track'].inflight = False

    def enqueue(j):
        if j['track'] is not None:
            j['track'].inflight = True
        j['tq'] = perf()
        while True:
            try:
                jobq.put_nowait(j)
                cnt['qmax'] = max(cnt['qmax'], jobq.qsize())
                return
            except queue.Full:
                if args.qpolicy == 'drop_new':
                    cnt['job_drop'] += 1; release(j); return
                if args.qpolicy == 'drop_oldest':
                    try:
                        release(jobq.get_nowait()); cnt['job_drop'] += 1
                    except queue.Empty:
                        pass
                else:
                    jobq.put(j); return

    def worker():
        while True:
            j = jobq.get()
            if j is None:
                return
            a = perf()
            codes = decoder(j['crop'])
            b = perf()
            finalize(j, codes, b, (b - a) * 1000, (a - j['tq']) * 1000)

    def worker_prof(wid):  # --prof 전용. worker() 와 같은 순서(decoder 호출 직후의 시각 b 를 finalize 에 넘김)에 스레드 CPU 와 단계 기록만 더한다. worker() 는 건드리지 않았다
        while True:
            j = jobq.get()
            if j is None:
                return
            c0 = time.thread_time()
            a = perf()
            codes = decoder(j['crop'])
            b = perf()
            c1 = time.thread_time()
            rec = ndp.take_prof()
            f0 = perf()
            finalize(j, codes, b, (b - a) * 1000, (a - j['tq']) * 1000)
            f1 = perf()
            profrows.append(dict(k=j['k'], wid=wid, tq=j['tq'], t0=a, t1=b, dec_cpu=c1 - c0, fin_ms=(f1 - f0) * 1000, rec=rec))

    workers = [threading.Thread(target=worker_prof, args=(i,), daemon=True) for i in range(args.workers)] if args.prof else \
              [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]

    # ---- 프레임 하나 처리 ----
    def step(frame, k, tcap, tpick):
        r = dict(k=k, wait=(tpick - tcap) * 1000, det=0, pre=0.0, inf=0.0, post=0.0, d2h=0.0, gpu=0.0, track=0.0, crop=0.0, dedup=0.0, decode=0.0, rois=0, jobs=0)
        if args.mode == 'direct':
            a = perf()
            if args.nd:  # 추가 실험 nd1~nd5: 설정 가능한 non-DNN 파이프라인. --workers 가 있으면 프레임 단위 비동기(워커 W개)
                j = dict(track=None, crop=frame, k=k, n=state['n'], tcap=tcap, sharp=None, box=None)
                state['n'] += 1
                if args.workers:
                    r['jobs'], r['t_det_done'] = 1, perf()
                    frames[k] = dict(tcap=tcap, dec=0.0, qwait=0.0, job_done=0.0, t_det_done=r['t_det_done'])
                    enqueue(j)
                    return r
                codes = ndp(frame)
                b = perf()
                r['decode'], r['jobs'] = (b - a) * 1000, 1
                finalize(j, codes, b, r['decode'])
                return r
            codes = direct_decode(frame, args.direct)
            b = perf()
            r['decode'], r['jobs'] = (b - a) * 1000, 1
            with lock:
                record(codes, k, b)
                jobs_lat.append((b - tcap) * 1000)
                if args.dump_overlay:
                    ov.setdefault(k, []).append(dict(box=None, codes=[c['text'] for c in codes], tid=None, tried=True))
            return r
        n = state['n']; state['n'] += 1
        dets = []
        if tracker:
            a = perf(); tracker.propagate(frame); r['track'] = ms(a)
        if n % args.interval == 0:
            dets, ti = detect(frame)
            r.update(det=1, **ti)
            if tracker:
                a = perf(); tracker.update(dets, n); r['track'] += ms(a)
        rois = [(t.box, t) for t in tracker.tracks if t.misses == 0] if tracker else [(d[:4], None) for d in dets]
        a = perf()
        jobs = []
        for box, t in rois:
            c = crop_box(frame, box, args.margin)
            if c is not None:
                jobs.append(dict(track=t, crop=c, k=k, n=n, tcap=tcap, sharp=None, box=[float(v) for v in box]))
        r['crop'], r['rois'] = ms(a), len(jobs)
        a = perf()
        if tracker:
            jobs = select(jobs, n)
        r['dedup'] = ms(a)
        if args.dump_overlay and tracker:  # 중복 제거로 건너뛴(이미 읽은) 트랙도 박스와 읽은 값을 보여준다
            picked = {id(j['track']) for j in jobs}
            with lock:
                for bx, t in rois:
                    if id(t) not in picked and t.decoded:
                        ov.setdefault(k, []).append(dict(box=[float(v) for v in bx], codes=[x[1] for x in t.decoded], tid=t.id, tried=False))
        r['jobs'] = len(jobs)
        r['t_det_done'] = perf()
        if args.workers:
            frames[k] = dict(tcap=tcap, dec=0.0, qwait=0.0, job_done=0.0, t_det_done=r['t_det_done'])
            for j in jobs:
                enqueue(j)
        else:
            a0 = perf()
            if pool and len(jobs) > 1:
                res = list(pool.map(lambda j: decoder(j['crop']), jobs))
                b = perf()
                for j, codes in zip(jobs, res):
                    finalize(j, codes, b, 0.0)
            else:
                for j in jobs:
                    if args.budget_ms and ms(a0) > args.budget_ms:
                        break
                    a = perf()
                    codes = decoder(j['crop'])
                    b = perf()
                    finalize(j, codes, b, (b - a) * 1000)
            r['decode'] = ms(a0)
        return r

    # ---- 실행 ----
    jt = None
    if args.live_judge:
        sock, dest = None, None
        if args.emit:
            host, port = args.emit.rsplit(':', 1)
            sock, dest = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port))

        def sink(b):  # 연결 안 한 UDP sendto. 받는 쪽이 없어도 예외는 세고 무시
            try:
                sock.sendto(b, dest)
            except OSError:
                jstat['errors'] += 1
        judge = live_judge.LiveJudge(CAT, lambda k_: mot_rows[k_][4], sink if sock else None)
        jt = threading.Thread(target=judge_loop, daemon=True)
        jt.start()
    sensors.start()
    threading.Thread(target=reader, daemon=True).start()
    for w in workers:
        w.start()
    pt0 = time.process_time() if args.prof else 0.0
    t_start, last = perf(), -1
    while True:
        with cond:
            while (slot[0] is None or slot[0][0] == last) and not done_flag[0]:
                cond.wait()
            if slot[0] is None or slot[0][0] == last:
                break
            k, tcap, frame = slot[0]
        last = k
        if judge is not None:
            cur_k[0] = k
        tpick = perf()
        r = step(frame, k, tcap, tpick)
        r['t_end'] = perf()
        r['tcap'], r['tpick'] = tcap, tpick
        rows.append(r)
    for _ in workers:
        jobq.put(None)
    for w in workers:
        w.join()
    t_end = perf()
    pt1 = time.process_time() if args.prof else 0.0
    hw = sensors.stop()
    if judge is not None:  # 큐에 남은 것을 모두 처리하고 마지막 서가를 마감한다(측정 구간 밖: 전력·지연 표본은 이미 끝)
        judge_q.put(JSTOP)
        jt.join()
        a = perf()
        judge.finish(cur_k[0])
        judge_ms.append(ms(a))
        if sock is not None:
            sock.close()

    # ---- 요약 ----
    for r in rows:
        fr = frames.get(r['k'])
        done = max(r['t_end'], fr['job_done']) if fr else r['t_end']
        r['lag'] = (done - r['tcap']) * 1000
        r['total'] = (done - r['tpick']) * 1000
        r['dec_cpu'] = fr['dec'] if fr else r['decode']
        r['qwait'] = fr['qwait'] if fr else 0.0
    P, dur = len(rows), t_end - t_start
    col = lambda key: [r[key] for r in rows]
    mean = lambda key: float(np.mean(col(key))) if rows else 0.0
    yolo_rows = [r for r in rows if r['det']]
    yolo_ms = [r['pre'] + r['inf'] + r['post'] + r['d2h'] for r in yolo_rows]
    lag = col('lag')
    stage_names = ['pre', 'inf', 'post', 'd2h', 'track', 'crop', 'dedup', 'dec_cpu']
    stage = {s: mean(s) for s in stage_names}
    tot_cpu = sum(stage.values()) or 1.0
    codes128 = {k_: v for k_, v in unique.items() if is128(k_[0])}
    found_ref = [k_ for k_ in ref if k_ in codes128]
    delay = [codes128[k_]['t'] - ref[k_] / SRC_FPS for k_ in found_ref]
    summary = dict(
        name=args.name, frames_total=N, input_fps_target=args.fps, input_fps_actual=(max(col('k')) + 1) / (max(col('tcap')) - T0[0]) if rows else None,
        processed=P, dropped=N - P, drop_pct=(N - P) / N * 100, proc_fps=P / dur, duration_s=dur,
        yolo_calls=len(yolo_rows), yolo_call_fps=1000 / np.mean(yolo_ms) if yolo_ms else None, yolo_call_ms=float(np.mean(yolo_ms)) if yolo_ms else None,
        unique_total=len(unique), unique_code128=len(codes128), unique_weak=sum(is_weak(*k_) for k_ in unique),
        new_code128_per_s=len(codes128) / dur, first_code_s=min((v['t'] for v in unique.values()), default=None),
        ref_code128=len(ref), ref_found=len(found_ref), ref_cov_pct=len(found_ref) / len(ref) * 100,
        delay_med_s=float(np.median(delay)) if delay else None, delay_p90_s=pct(delay, 90) if delay else None,
        lag_mean_ms=float(np.mean(lag)) if lag else None, lag_p50_ms=pct(lag, 50), lag_p95_ms=pct(lag, 95), lag_p99_ms=pct(lag, 99),
        job_lat_p50_ms=pct(jobs_lat, 50), job_lat_p95_ms=pct(jobs_lat, 95), job_lat_p99_ms=pct(jobs_lat, 99),
        wait_mean_ms=mean('wait'), read_ms_mean=float(np.mean(read_ms)) if read_ms else None,
        stage_ms=stage, stage_share_pct={s: v / tot_cpu * 100 for s, v in stage.items()}, gpu_event_ms_mean=float(np.mean([r['gpu'] for r in yolo_rows])) if yolo_rows else None,
        rois_per_frame=mean('rois'), jobs_per_frame=mean('jobs'), nd_regions_per_frame=(ndp.stats['regions'] / max(ndp.stats['frames'], 1)) if ndp else None, decode_calls=cnt['decode_calls'], qmax=cnt['qmax'], job_drop=cnt['job_drop'],
        energy_j_per_code128=hw['energy_j'] / max(len(codes128), 1), tj_before=tj_before,
        track_quality_iou_mean=float(np.mean(tracker.quality)) if tracker and tracker.quality else None,
        track_quality_iou_p10=pct(tracker.quality, 10) if tracker and tracker.quality else None,
        tracks_created=tracker.created if tracker else None, flow_fail=tracker.flow_fail if tracker else None,
        motion_ms_mean=float(np.mean(mot_ms)) if mot_ms else None, motion_ms_p95=pct(mot_ms, 95) if mot_ms else None,
        judge_ms_mean=float(np.mean(judge_ms)) if judge is not None and judge_ms else None, judge_ms_p95=pct(judge_ms, 95) if judge is not None and judge_ms else None,
        judge_ms_max=max(judge_ms) if judge is not None and judge_ms else None, judge_ms_total=float(np.sum(judge_ms)) if judge is not None else None,
        judge_calls=len(judge_ms) if judge is not None else None, judge_events=judge.stats['events'] if judge is not None else None,
        emit_bytes=judge.stats['bytes'] if judge is not None else None, emit_errors=jstat['errors'] if judge is not None else None,
        judge_exceptions=jstat.get('exc', 0) if judge is not None else None,
        judge_late_obs=judge.stats['late_obs'] if judge is not None else None, judge_late_new_books=judge.stats['late_new_books'] if judge is not None else None,
        audit_checked=cnt['audit_n'], audit_mismatch=cnt['audit_bad'], audit_partial=cnt['audit_partial'], audit_noread=cnt['audit_noread'], **hw)
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    if args.dump_overlay:
        (out / 'overlay.jsonl').write_text('\n'.join(json.dumps(dict(k=r['k'], t=round(r['tcap'] - T0[0], 3), items=ov.get(r['k'], []))) for r in rows) + '\n')
    (out / 'codes.json').write_text(json.dumps([dict(format=f, text=t, first_frame=e['first_k'], first_t=round(e['t'], 3), weak=is_weak(f, t),
                                                     variants=sorted(e['variants'])) for (f, t), e in sorted(unique.items(), key=lambda kv: kv[1]['t'])], ensure_ascii=False))
    if args.dump_obs:
        (out / 'obs.json').write_text(json.dumps({t: sorted(v) for t, v in obs.items()}, ensure_ascii=False))
    if judge is not None:
        (out / 'events.jsonl').write_text('\n'.join(judge.lines) + '\n')
        (out / 'judge_ms.json').write_text(json.dumps([round(v, 4) for v in judge_ms]))
    if args.prof:
        from nd import MAX_ROIS
        write_prof(out, profrows, T0[0], dict(max_rois=MAX_ROIS, process_cpu_s=pt1 - pt0, run_s=t_end - t_start, mean_cores=(pt1 - pt0) / (t_end - t_start), nd_spec=args.nd, workers=args.workers,
                                              note='process_cpu_s = time.process_time() 차이(전 스레드 합, 센서·입력·이동량 스레드 포함). 시각 열은 입력 스레드 시작 T0 기준 ms'))
    if mot_rows:
        with open(out / 'motion.csv', 'w', newline='') as f_:
            w_ = csv.writer(f_)
            w_.writerow(['k', 'dx', 'dy', 'resp', 'cum'])
            w_.writerows([[k_, round(dx_, 4), round(dy_, 4), round(rp_, 4), round(cm_, 3)] for k_, dx_, dy_, rp_, cm_ in mot_rows])
    keys = ['k', 'wait', 'det', 'pre', 'inf', 'post', 'd2h', 'gpu', 'track', 'crop', 'dedup', 'decode', 'dec_cpu', 'qwait', 'rois', 'jobs', 'total', 'lag']
    with open(out / 'frames.csv', 'w', newline='') as f_:
        w = csv.writer(f_)
        w.writerow(keys)
        w.writerows([[round(r[k_], 2) if isinstance(r[k_], float) else r[k_] for k_ in keys] for r in rows])
    print(f'[{args.name} rep{rep}] 처리 {P}/{N}프레임 ({summary["proc_fps"]:.1f}fps) | Code128 {len(codes128)} (전체 {len(unique)}) | 지연 p50/p95 {summary["lag_p50_ms"]:.0f}/{summary["lag_p95_ms"]:.0f}ms | '
          f'전력 {hw["power_mean_w"]:.1f}W 에너지 {hw["energy_j"]:.0f}J ({summary["energy_j_per_code128"]:.2f}J/코드) | 과전류 {hw["oc_events"]} | tj {hw["tj_max"]:.0f}°C | {out}', flush=True)
    return summary


for rep in range(1, args.reps + 1):
    run_once(rep)
