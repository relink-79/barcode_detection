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
 --nd "...;fb=zr;fbk=2;fbsel=lru"                   E13 13e: 실패 ROI 대체 해독(nd.py 옵션). fbasync=1 은 결과를 원 프레임에 소급 기록한다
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
p.add_argument('--motion', choices=['none', 'thread', 'post'], default='none', help='E11: post = thread 와 같은 계산을 프레임을 slot 에 넣고 워커를 깨운 뒤에 한다(값·motion.csv 는 같음). E7: thread = 입력 스레드에서 매 프레임 화면 이동량(phase correlation, slotlive.py thread 모드와 같은 정의)을 계산해 motion.csv 로 저장. 이동량 시간은 tcap 뒤에 들어가 지연에 포함됨')
p.add_argument('--live-judge', action='store_true', help='E8: 읽힌 코드를 판정 스레드(live_judge.LiveJudge)에 넘겨 서가 배정·오배가 판정을 주행 중에 한다. --dump-obs 와 --motion thread 가 필요(기본 꺼짐, 끄면 기존과 같은 실행)')
p.add_argument('--emit', default='', help='E8: HOST:PORT 로 판정 이벤트를 UDP(연결 안 한 소켓, 한 줄 JSON = 데이터그램 하나)로 보낸다. 예외는 세고 무시. 없으면 events.jsonl 만 쓴다')
p.add_argument('--prof', action='store_true', help='E9: 해독 단계별 시간 기록(nd.py prof). --nd 와 --workers 가 필요. 기본 꺼짐: 끄면 기존과 같은 실행·같은 출력(해독 결과는 켜도 같다). 켠 실행은 성능 측정으로 세지 않는다')
p.add_argument('--e15', action='store_true', help='E15 15a: 추가 계측(입력 스레드 읽기·전달·움직임 시각, finalize 잠금 대기·기록 시간, 프로세스·스레드 CPU, 100 ms sysfs 표본: cpufreq·EMC·GPU 클럭·온도). 해독 결과를 바꾸지 않는다. 기본 꺼짐: 끄면 exp/e15_io.py 를 부르지 않는다')
p.add_argument('--e15-workers', action='store_true', help='E15 ③: 프레임별 워커 TID와 디코드 시작·끝 monotonic 시각을 기록한다(기본 꺼짐)')
p.add_argument('--e17', action='store_true', help='E17: 첫 cap.read 직전부터 최종 병합 직후까지 프로세스 CPU 경계를 기록하고, E17 G/S 워커 보조 GPU 경로를 입력 전에 준비한다')
p.add_argument('--e17-immediate-merge', action='store_true', help='E17 M: 비동기 보조 해독 완료를 전용 수집 스레드에서 즉시 병합한다')
p.add_argument('--e20', choices=['base', 'det', 'assist', 'c'], default='', help='E20: CPU 기본 경로 계측, YOLO 검출 전용, 검출+CPU 보조 해독 또는 E19 C 공통 계측')
p.add_argument('--e20-offset', type=int, default=0, help='E20 보조 프레임의 k%%5 시작 위치')
p.add_argument('--e21-queue', type=int, choices=(1,4), default=None, help='E21 CPU decode queue limit (1 or 4 queued frames)')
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
if args.e20 in ('det', 'assist') and args.model == PT:
    args.model = str(HERE.parent / 'engines/yolom_960_fp16.engine')
assert not args.dump_obs or args.nd, '--dump-obs 는 --nd 가 필요하다'
assert not args.live_judge or (args.dump_obs and args.motion in ('thread', 'post')), '--live-judge 는 --dump-obs 와 --motion thread|post 가 필요하다'
assert not args.emit or args.live_judge, '--emit 은 --live-judge 가 필요하다'
assert not args.prof or (args.nd and args.workers), '--prof 는 --nd 와 --workers 가 필요하다'
assert not args.e15 or (args.nd and args.workers), '--e15 는 --nd 와 --workers 가 필요하다'
assert not args.e15_workers or (args.nd and args.workers), '--e15-workers 는 --nd 와 --workers 가 필요하다'
assert not args.e17 or (args.e15 and args.nd and args.workers and args.dump_obs and args.motion == 'post'), '--e17 는 --e15, --nd, --workers, --dump-obs, --motion post 가 필요하다'
assert not args.e17_immediate_merge or (args.e17 and args.nd and args.workers), '--e17-immediate-merge 는 --e17, --nd, --workers 가 필요하다'
assert not args.e20 or (args.mode == 'direct' and args.nd and args.workers == 3 and args.dump_obs and args.motion == 'post'
                        and args.queue == 4 and args.qpolicy == 'drop_oldest' and args.fps == 30
                        and ((args.e20 == 'c' and args.e15 and args.e17 and args.e17_immediate_merge and not args.prof and not args.track)
                             or (args.e20 != 'c' and not args.e15 and not args.e17 and not args.prof and not args.track))), '--e20 은 계획된 direct CPU 기본 설정이어야 한다'
assert not args.e20 or 0 <= args.e20_offset <= 4, '--e20-offset 는 0..4 여야 한다'
assert args.e21_queue is None or args.e20 == 'assist', '--e21-queue requires the E20 assist pipeline'
if args.dedup != 'none' or args.interval > 1 or args.sharp_ratio:
    assert args.track, '--dedup / --interval>1 / --sharp-ratio 는 --track 이 필요하다'
import os  # noqa: E402
if os.environ.get('E13_SWITCH'):  # 진단 전용(본 측정에는 쓰지 않는다): GIL 전환 간격(초). 값을 바꿔도 해독 결과는 같고 스레드 대기만 달라진다
    sys.setswitchinterval(float(os.environ['E13_SWITCH']))
perf = time.perf_counter
ms = lambda a: (perf() - a) * 1000
pct = lambda v, q: float(np.percentile(v, q)) if len(v) else float('nan')

# ---------- 준비 (워밍업은 측정에서 제외) ----------
cap0 = cv2.VideoCapture(VIDEO)
NTOT, SRC_FPS = int(cap0.get(cv2.CAP_PROP_FRAME_COUNT)), cap0.get(cv2.CAP_PROP_FPS) or 30
N = min(NTOT, int(args.max_seconds * SRC_FPS)) if args.max_seconds else NTOT
assert not args.e20 or (NTOT == N == 4337 and abs(SRC_FPS - 30) < .01), '--e20 는 4337프레임 30 fps 원본 전체가 필요하다'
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
    if args.e17:
        from e17_merge_audit import audit as e17_merge_audit
    ndp = NDPipeline(args.nd, W, H, prof=args.prof)
    ndp.e17audit = args.e17
    decoder = ndp
    for _ in range(3):  # 워밍업(CUDA 초기화·라이브러리 로드를 측정 밖으로)
        ndp(first)
    ndp.stats.update(frames=0, regions=0)
    if ndp.e17trace:
        ndp.e17_rows.clear()
    if args.prof:
        ndp.take_prof()  # 워밍업 기록은 버린다
    assert not args.e17 or (ndp.fbasync and ndp.fb == 'zr' and ndp.fbsel == 'randf' and ndp.fbk == 2), '--e17 은 E15e 비동기 Zr k=2 설정이 필요하다'
    assert not args.e20 or args.e20 == 'c' or not ndp.fb, '--e20 B/D/G 기본 경로에는 Zr 대체 해독이 없어야 한다'
def gray480(f):  # slotlive.py·dump_cache.py 와 같은 정의: 480x270 INTER_AREA, gray, float32
    return cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)


WIN = cv2.createHanningWindow((480, 270), cv2.CV_32F)
if args.live_judge:  # E8: 목록 엑셀 읽기는 준비 단계(측정 밖). 옵션이 꺼져 있으면 아무것도 import 하지 않는다
    import socket
    import live_judge  # noqa: E402
    CAT = live_judge.load_catalog()
if args.motion in ('thread', 'post'):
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


STAGES = ['gray', 'tile', 'roi_find', 'rf_resize', 'rf_grad', 'rf_thresh', 'rf_box', 'skipcov', 'roi_dec', 'call',
          'find_wait', 'find_lat', 'rdec_w', 'rdec_a', 'odd_wait', 'odd_lat']  # nd.py prof 기록의 (벽시계, 스레드 CPU) 쌍. 앞 5개 중 gray·tile·roi_find·skipcov·roi_dec 가 겹치지 않는 최상위 단계(E9, fpar 없음).
#   뒤 6개는 E11 11d(fpar=1·rsplit=2): find_wait/odd_wait = 워커가 보조 스레드를 기다린 시간, find_lat/odd_lat = 맡긴 뒤 보조가 시작하기까지, rdec_w/rdec_a = 워커/보조의 ROI 해독. fpar 에서는 roi_find 가 보조 스레드 시간이라
#   stage_sum_ms(= 위 5개 합)는 스레드별 합이고 크리티컬 패스가 아니다(분석은 exp/e11_prof.py)
TOP = ['gray', 'tile', 'roi_find', 'skipcov', 'roi_dec']


def write_prof(out, profrows, t0, meta):
    """E9 --prof 출력: frames_prof.csv(job 한 줄), roi_prof.csv(영역 한 줄), prof_meta.json. 시각은 입력 스레드 시작(T0) 기준 ms."""
    import importlib.metadata
    ms_ = lambda v: round(v * 1000, 4)
    fcols = ['k', 'wid', 't_q_ms', 't_start_ms', 't_end_ms', 'qwait_ms', 'dec_ms', 'dec_cpu_ms', 'fin_ms'] + [f'{s_}_{x}' for s_ in STAGES for x in ('w', 'c')] + \
            ['stage_sum_ms', 'n_tile_reg', 'n_cand', 'n_roi_raw', 'n_roi_dec', 'n_found', 'tile_up_w', 'tile_zx_w', 'tile_zx_c', 'roi_up_w', 'roi_up_c', 'roi_zx_w', 'roi_zx_c', 'roi_ok', 'roi_reg',
            'roi_up_aux_w', 'roi_up_aux_c', 'roi_zx_aux_w', 'roi_zx_aux_c', 'roi_reg_aux']  # 뒤 5개 = E11 11d: ROI 해독 중 보조 스레드(thr=1)가 한 것
    n_max = 0
    with open(out / 'frames_prof.csv', 'w', newline='') as ff, open(out / 'roi_prof.csv', 'w', newline='') as fr_:
        wf, wr = csv.writer(ff), csv.writer(fr_)
        wf.writerow(fcols)
        wr.writerow(['k', 'wid', 'kind', 'idx', 'w', 'h', 'orient', 'up_ms', 'up_cpu_ms', 'zx_ms', 'zx_cpu_ms', 'nfound', 'thr'])  # thr: 0 워커, 1 보조 스레드(E11 11d)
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
            ra = [g for g in roi if len(g) > 9 and g[9] == 1]
            row += [ms_(sum(g[4] for g in ra)), ms_(sum(g[5] for g in ra)), ms_(sum(g[6] for g in ra)), ms_(sum(g[7] for g in ra)), len(ra)]
            wf.writerow(row)
            for kind, grp in (('tile', tile), ('roi', roi)):
                for i, g in enumerate(grp):
                    wr.writerow([pr['k'], pr['wid'], kind, i, g[1], g[2], g[3], ms_(g[4]), ms_(g[5]), ms_(g[6]), ms_(g[7]), g[8], g[9] if len(g) > 9 else 0])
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
    e20_manager = None
    if args.e20:
        from e21_aux import E21Aux
        e20_manager = E21Aux(args.e20, args.e20_offset, args.model, first, W, H, N, out, args.e21_queue)
        e20_manager.prepare()
    tracker = Tracker(W=W, H=H) if args.track else None
    if args.e15:   # E15 15a: 잠금 대기·쥔 시간을 적는 같은 모양의 잠금. 입력·움직임·sysfs 기록 담는 곳
        import resource

        import e15_io
        lock = e15_io.InstLock()
        e15_in, e15_mot, e15_workers = [], {}, []
        samp = e15_io.SysfsSampler()
        e15_env = e15_io.static_env()
    else:
        lock = threading.Lock()
        e15_workers = []
    unique, rows, frames, read_ms = {}, [], {}, []
    cnt = dict(job_drop=0, qmax=0, audit_n=0, audit_bad=0, audit_noread=0, audit_partial=0, jobs=0, decode_calls=0)
    jobs_lat, state = [], dict(n=0)
    profrows = []  # --prof: worker_prof 가 job 마다 하나씩 넣는다(list.append 는 스레드 안전)
    e15_worker_tids = out / 'e15_worker_tids.csv'
    e15_worker_tids_lock = threading.Lock()
    if args.e15_workers:
        with e15_worker_tids.open('w', newline='') as f_:
            csv.writer(f_).writerow(['tid'])

    def e15_note_worker():
        if args.e15_workers:
            with e15_worker_tids_lock, e15_worker_tids.open('a', newline='') as f_:
                csv.writer(f_).writerow([threading.get_native_id()])
                f_.flush()

    e17_warm_barrier = threading.Barrier(args.workers + 1) if args.e17 and ndp is not None and ndp.fb and args.workers else None

    ov = {}  # --dump-overlay: 프레임 번호 → [{box, codes, tid, tried}]
    obs = {}  # --dump-obs: 텍스트 → [[프레임, cx, cy]]
    obs_rank = {}  # async k=2: fallback selection order decides duplicate-frame center, independent of completion order
    mot_ms, mot_rows = [], []  # --motion thread: 프레임당 이동량 계산 시간, (k, dx, dy, resp, cum)
    mot_cy = []  # E13 13e: 프레임별 누적 y 이동량(dy 를 따로 누적). motion.csv 에는 쓰지 않는다. mot_rows 보다 먼저 채운다(워커가 mot_rows[k] 를 보면 mot_cy[k] 도 있다)
    judge_q, cur_k, judge_ms, jstat = queue.SimpleQueue(), [-1], [], dict(errors=0)  # --live-judge: (k, text, cx) 큐, 메인 루프가 처리한 최신 k, 처리 시간(ms), 전송 오류 수
    judge = None

    # ---- 입력: 카메라 흉내(스레드). 처리가 느리면 최신 프레임만 남기고 나머지는 건너뜀 ----
    cond, slot, done_flag = threading.Condition(), [None], [False]
    T0 = [0.0]
    e17_boundary = {}

    def mot_step(k, f, prev, cum):  # 화면 이동량 한 프레임(--motion thread|post 가 같은 코드를 쓴다). (새 prev, 새 cum) 을 돌려준다
        a = perf()
        if args.e15:
            c0_ = time.thread_time()
        g = gray480(f)
        dx = dy = resp = 0.0
        if prev is not None:
            (dx, dy), resp = cv2.phaseCorrelate(prev, g, WIN)
            dx, dy = dx * 4, dy * 4  # 원본 해상도 px (dump_cache.py 의 dx 와 같은 단위)
            cum += dx
        mot_ms.append(ms(a))
        if args.e15:
            e15_mot[k] = (a, perf(), time.thread_time() - c0_)
        mot_cy.append((mot_cy[-1] if mot_cy else 0.0) + dy)
        mot_rows.append((k, dx, dy, resp, cum))
        return g, cum

    def cum_of(k_):  # 판정 스레드가 부른다. post 모드에서는 그 프레임의 이동량이 워커보다 늦게 생길 수 있어 생길 때까지 기다린다(해독 경로에는 영향 없음)
        if len(mot_rows) <= k_:
            jstat['mot_waits'] = jstat.get('mot_waits', 0) + 1  # 기다린 횟수(판정 스레드 1개만 부르므로 경쟁 없음)
            t_ = perf()
            while len(mot_rows) <= k_:
                if perf() - t_ > 5:
                    jstat['mot_timeouts'] = jstat.get('mot_timeouts', 0) + 1  # 5초 제한에 걸린 횟수. 아래 예외는 judge_exceptions 에도 센다
                    raise TimeoutError(f'이동량 k={k_} 이 5초 안에 생기지 않았다')
                time.sleep(0.0005)
            jstat['mot_wait_max_ms'] = max(jstat.get('mot_wait_max_ms', 0.0), ms(t_))
        return mot_rows[k_][4]

    def reader():
        c = cv2.VideoCapture(VIDEO)
        T0[0] = perf()
        if e20_manager is not None:
            e20_manager.mark_start()
        prev, cum = None, 0.0
        for k in range(N):
            if args.e17 and k == 0:
                e17_boundary['cpu_start'] = resource.getrusage(resource.RUSAGE_SELF)
                e17_boundary['wall_start'] = perf()
            a = perf()
            if args.e21_queue is not None:
                e20_manager.record_read_start(k, a)
            if args.e15:
                c0_ = time.thread_time()
            okk, f = c.read()
            read_end = perf()
            if args.e21_queue is not None:
                e20_manager.record_read_end(k, read_end)
            read_ms.append(ms(a))
            if args.e15:
                rd_end, rd_cpu = perf(), time.thread_time() - c0_
            if not okk:
                break
            d = T0[0] + k / args.fps - perf()
            if d > 0:
                time.sleep(d)
            tcap = perf()  # 카메라 도착 시각(속도 맞추기 직후). thread 모드의 이동량 계산은 이 뒤라서 지연(lag)에 포함된다
            if args.e21_queue is not None:
                e20_manager.record_tcap(k, tcap, T0[0] + k / args.fps)
            if e20_manager is not None:
                e20_manager.submit(k, tcap, f)
            if args.motion == 'thread':
                prev, cum = mot_step(k, f, prev, cum)
            with cond:
                slot[0] = (k, tcap, f)
                cond.notify()
            if args.e21_queue is not None:
                e20_manager.record_slot(k, perf())
            if args.e15:
                e15_in.append((k, a, rd_end, rd_cpu, T0[0] + k / args.fps, tcap, perf()))   # 읽기 시작·끝·CPU, 30 fps 예정 시각, tcap, slot 에 넣은 시각
            if args.motion == 'post':  # E11 A2: 프레임을 넘기고 워커를 깨운 뒤에 같은 계산(값은 thread 와 같다). 워커는 이 프레임을 이동량 시간만큼 일찍 받는다
                prev, cum = mot_step(k, f, prev, cum)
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

    def record(codes, k, now, retro=False):  # lock 안에서 호출
        for c in codes:
            e = unique.setdefault((c['format'], c['text']), dict(first_k=k, t=now - T0[0], variants=set()))
            if retro:
                e['first_k'] = min(e['first_k'], k)
            e['variants'].update(c['variants'])

    def put_obs(k, text, center, rank):
        key = (text, k)
        values = obs.setdefault(text, [])
        pos = next((i for i, v in enumerate(values) if v[0] == k), None)
        if pos is None:
            values.append([k, center[0], center[1]])
            obs_rank[key] = rank
        elif rank >= obs_rank.get(key, (-1,)):
            values[pos] = [k, center[0], center[1]]
            obs_rank[key] = rank

    def finalize(j, codes, now, dec_ms, qwait=0.0, extra=None):
        e20_base = None
        with lock:
            cnt['decode_calls'] += 1
            record(codes, j['k'], now)
            if args.dump_obs:
                for c in codes:
                    if c.get('c') is not None:
                        if ndp is not None and ndp.fbasync:
                            put_obs(j['k'], c['text'], [round(c['c'][0], 1), round(c['c'][1], 1)], (0, j.get('fbjob', 0), 0))
                        else:
                            obs.setdefault(c['text'], []).append([j['k'], round(c['c'][0], 1), round(c['c'][1], 1)])
                        if args.live_judge:
                            judge_q.put((j['k'], c['text'], round(c['c'][0], 1)))  # 판정 계산은 판정 스레드에서(여기서는 넣기만)
            for e in extra or ():   # E14 14d: ·c 를 지난 대체 해독 관측(이번 프레임 것 + 소급되는 먼저 온 것). 원래 프레임·위치로 내보내고 확정 시각(now = 거르기가 끝난 시각)을 적는다
                record([dict(format=e['fmt'], text=e['text'], variants=['nd'], c=e['c'])], e['k'], now)
                if args.dump_obs and e['c'] is not None and not any(o_[0] == e['k'] for o_ in obs.get(e['text'], ())):    # 같은 프레임·문자열은 한 번(합치기와 같다)
                    obs.setdefault(e['text'], []).append([e['k'], e['c'][0], e['c'][1]])
                    if args.live_judge:
                        judge_q.put((e['k'], e['text'], e['c'][0]))
                fr_ = frames.get(e['k'])
                fbc_rows.append(dict(e, t_conf=round(now - T0[0], 4), wait_ms=round((now - fr_['tcap']) * 1000, 2) if fr_ else None, retro=e['k'] != j['k']))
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
                if ndp is not None and ndp.fb:
                    fr['base_done_n'] += 1
                    if fr['base_done_n'] == fr['base_expected']:
                        fr['base_done'] = perf()
            if e20_manager is not None:
                points = [(c['text'], [float(c['c'][0]), float(c['c'][1])]) for c in codes if c.get('c') is not None]
                record_done = perf()
                if fr is not None:
                    fr['base_record_done'] = record_done
                e20_base = (j['k'], j['tcap'], points, record_done)
        if e20_base is not None:
            e20_manager.base_done(*e20_base)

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
        e15_note_worker()
        while True:
            j = jobq.get()
            if j is None:
                return
            a = perf()
            codes = decoder(j['crop'])
            b = perf()
            if args.e15_workers:
                e15_workers.append((j['k'], threading.get_native_id(), a, b))
            finalize(j, codes, b, (b - a) * 1000, (a - j['tq']) * 1000)

    def worker_prof(wid):  # --prof 전용. worker() 와 같은 순서(decoder 호출 직후의 시각 b 를 finalize 에 넘김)에 스레드 CPU 와 단계 기록만 더한다. worker() 는 건드리지 않았다
        e15_note_worker()
        while True:
            j = jobq.get()
            if j is None:
                return
            if use_fb:     # E15 15a 0단계: 계측 경로도 해독 직전에 프레임 번호를 넘긴다(randf 선택·기록이 worker_fb 와 같아지게)
                ndp.set_frame(j['k'])
            c0 = time.thread_time()
            a = perf()
            codes = decoder(j['crop'])
            b = perf()
            if args.e15 or args.e15_workers:
                e15_workers.append((j['k'], threading.get_native_id(), a, b))
            c1 = time.thread_time()
            rec = ndp.take_prof()
            f0 = perf()
            finalize(j, codes, b, (b - a) * 1000, (a - j['tq']) * 1000)
            f1 = perf()
            profrows.append(dict(k=j['k'], wid=wid, tq=j['tq'], t0=a, t1=b, dec_cpu=c1 - c0, fin_ms=(f1 - f0) * 1000, rec=rec))

    def worker_fb():  # E13 13e 전용. worker() 와 같은 순서에 해독 직전 프레임 번호만 넘긴다(대체 해독이 자리 기억·기록에 쓴다). 옵션이 꺼져 있으면 쓰지 않는다
        if e17_warm_barrier is not None:
            try:
                if ndp.e17 in ('G', 'S'):
                    ndp.e17_prepare(first)
                decoder(first)
                e17_warm_barrier.wait()
            except BaseException:
                e17_warm_barrier.abort()
                raise
        e15_note_worker()
        while True:
            j = jobq.get()
            if j is None:
                return
            a = perf()
            ndp.set_frame(j['k'], j['tcap'], j.get('fbjob', 0))
            codes = decoder(j['crop'])
            if cf is not None:      # E14 14d: 대체 해독 원 출력을 ·c 로 거른다. 프레임 지연 끝 시각 b 는 거르기가 끝난 뒤(8-14절 14d 지시 4번)
                conf = cf.add(ndp.take_fb())
                b = perf()
                if args.e15 or args.e15_workers:
                    e15_workers.append((j['k'], threading.get_native_id(), a, b))
                finalize(j, codes, b, (b - a) * 1000, (a - j['tq']) * 1000, extra=conf)
                continue
            b = perf()
            if args.e15 or args.e15_workers:
                e15_workers.append((j['k'], threading.get_native_id(), a, b))
            finalize(j, codes, b, (b - a) * 1000, (a - j['tq']) * 1000)

    def fb_motion(k_):  # E13 13e lru: 프레임 k_ 의 누적 이동량 (x, y, 예측했는가). 아직 계산 전이면 직전 프레임 속도로 예측한다
        n_ = len(mot_rows)
        if n_ > k_:
            return mot_rows[k_][4], mot_cy[k_], False
        if n_ == 0:
            return 0.0, 0.0, True
        lk = n_ - 1
        return mot_rows[lk][4] + mot_rows[lk][1] * (k_ - lk), mot_cy[lk] + mot_rows[lk][2] * (k_ - lk), True

    use_fb = ndp is not None and bool(ndp.fb)
    cf = None           # E14 14d: 실시간 ·c 거르기(nd 옵션 fbc=1 일 때만)
    fbc_rows = []       # ·c 를 지난 관측(fb_obs_c.jsonl)
    fb_async_rows = []  # E15 L2: 요청별 완료/지연 기록(원 프레임 기준)

    def collect_fb_async(done_rows):
        for d in done_rows:
            now = d['done']
            latency = None if d['tcap'] is None or d['dropped'] else (now - d['tcap']) * 1000
            collector_get = perf() if args.e17 else None
            merge_start = perf()
            row = dict(k=d['k'], seqkey=tuple(d['seq']), roi=d['roi'], tcap=d['tcap'], enqueued=d['enqueued'], started=d['started'], done=now,
                       merged=None,
                       decode_latency_ms=latency, latency_ms=None, service_s=d['service_s'], dropped=d['dropped'], error=d['error'], outputs=d['outputs'])
            if args.e17:
                row.update(queue_put=d.get('queue_put', now), collector_get=collector_get, merge_start=merge_start,
                           queue_wait_ms=(merge_start - d.get('queue_put', now)) * 1000, merge_ms=None)
            for e in d['outputs']:
                code = dict(format=e['fmt'], text=e['text'], variants=['nd'], c=e['c'])
                with lock:
                    record([code], e['k'], now, retro=True)
                    if args.dump_obs and e['c'] is not None:
                        put_obs(e['k'], e['text'], e['c'], (1, *tuple(d['seq'])))
                        if args.live_judge:
                            judge_q.put((e['k'], e['text'], e['c'][0]))
            row['merged'] = perf()
            if args.e17:
                row['merge_ms'] = (row['merged'] - merge_start) * 1000
            fb_async_rows.append(row)
    e17_merge_stop = object()
    e17_merge_thread = None
    e17_merge_errors = []
    if args.e17_immediate_merge:
        def e17_merge_loop():
            while True:
                d = ndp._fb_async_done.get()
                if d is e17_merge_stop:
                    return
                try:
                    collect_fb_async([d])
                except BaseException as e:
                    e17_merge_errors.append(e)
                    return
        e17_merge_thread = threading.Thread(target=e17_merge_loop, daemon=True, name='e17-fb-merge')
    if use_fb:
        assert args.workers, 'fb 는 --workers 가 필요하다'
        assert ndp.fbsel != 'lru' or args.motion in ('thread', 'post'), 'fbsel=lru 는 --motion thread|post 가 필요하다'
        ndp.fb_reset()  # 반복(rep)마다 자리 기억·무작위·기록을 처음으로
        ndp.set_motion(fb_motion)
        if ndp.fbc:
            import e14_cfilter
            cf = e14_cfilter.LiveConsensus(fb_motion)
    workers = [threading.Thread(target=worker_prof, args=(i,), daemon=True) for i in range(args.workers)] if args.prof else \
              [threading.Thread(target=worker_fb, daemon=True) for _ in range(args.workers)] if use_fb else \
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
                    if ndp.fb:
                        j['fbjob'] = 0
                        frames[k].update(base_expected=1, base_done_n=0, base_done=None)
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
            if ndp is not None and ndp.fb:
                frames[k].update(base_expected=len(jobs), base_done_n=0, base_done=None)
            for fbjob, j in enumerate(jobs):
                if ndp is not None and ndp.fbasync:
                    j['fbjob'] = fbjob
                enqueue(j)
            if ndp is not None and ndp.fb and not jobs:
                frames[k]['base_done'] = perf()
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
        judge = live_judge.LiveJudge(CAT, cum_of, sink if sock else None)
        jt = threading.Thread(target=judge_loop, daemon=True)
        jt.start()
    if e17_warm_barrier is not None:
        for w in workers:
            w.start()
        e17_warm_barrier.wait()
        ndp.fb_reset()
        ndp.set_motion(fb_motion)
        ndp.stats.update(frames=0, regions=0)
        if ndp.e17trace:
            ndp.e17_rows.clear()
    if e17_merge_thread is not None:
        e17_merge_thread.start()
    sensors.start()
    if args.e15:
        samp.start()
        ru0, tk0 = resource.getrusage(resource.RUSAGE_SELF), e15_io.proc_cpu()
    threading.Thread(target=reader, daemon=True).start()
    if e17_warm_barrier is None:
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
        if ndp is not None and ndp.fbasync and not args.e17_immediate_merge:
            collect_fb_async(ndp.take_fb_async())
    for _ in workers:
        jobq.put(None)
    for w in workers:
        w.join()
    t_end = perf()
    if ndp is not None and ndp.fbasync:
        ndp.fb_async_close()
        if e17_merge_thread is not None:
            ndp._fb_async_done.put(e17_merge_stop)
            e17_merge_thread.join()
            if e17_merge_errors:
                raise RuntimeError('E17 immediate merge thread failed') from e17_merge_errors[0]
        else:
            collect_fb_async(ndp.take_fb_async())
    e20_summary = e20_manager.finish() if e20_manager is not None else None
    full_end = perf()
    if args.e17:
        e17_boundary['wall_end'] = full_end
        e17_boundary['cpu_end'] = resource.getrusage(resource.RUSAGE_SELF)
    fb_merge_summary = None
    fb_request_audit = None
    if ndp is not None and ndp.fb:
        seq_map, seq_counts = {}, {}
        for s_ in sorted(ndp.fb_sel_log, key=lambda d: (d['k'], d.get('job', 0), d.get('pick', 0))):
            key = (s_['k'], s_.get('job', 0), s_.get('pick', 0))
            s_['seq'] = seq_counts.get(s_['k'], 0)
            seq_map[key] = s_['seq']
            seq_counts[s_['k']] = s_['seq'] + 1
        frame_final_ms, unresolved, merge_rows = [], 0, []
        if ndp.fbasync:
            by_frame = {}
            for row in fb_async_rows:
                row['seq'] = seq_map.get((row['k'], *row['seqkey']))
                for e in row['outputs']:
                    e['seq'] = seq_map.get((e['k'], *tuple(e['seq'])))
                by_frame.setdefault(row['k'], []).append(row)
            if args.e17:
                fb_request_audit = e17_merge_audit(ndp.fb_sel_log, fb_async_rows)
            for k_, fr in frames.items():
                reqs = by_frame.get(k_, [])
                base_done = fr.get('base_done')
                req_expected = seq_counts.get(k_, 0)
                complete = base_done is not None and len(reqs) == req_expected and all(r['merged'] is not None for r in reqs)
                if not complete:
                    unresolved += 1
                    merge_rows.append(dict(k=k_, tcap=fr['tcap'], base_record=None if base_done is None else base_done,
                                           final=None, requests_expected=req_expected, requests_merged=len(reqs), requests=[dict(seq=r['seq'], merged=r['merged']) for r in reqs]))
                    continue
                for r in reqs:
                    r['latency_ms'] = (max(base_done, r['merged']) - r['tcap']) * 1000
                end_ = max([base_done] + [r['merged'] for r in reqs])
                fr['merge_done'] = end_
                frame_final_ms.append((end_ - fr['tcap']) * 1000)
                merge_rows.append(dict(k=k_, tcap=fr['tcap'], base_record=base_done, final=end_, requests_expected=req_expected,
                                       requests_merged=len(reqs), requests=[dict(seq=r['seq'], merged=r['merged']) for r in reqs]))
        else:
            for k_, fr in frames.items():
                end_ = fr.get('base_done')
                if end_ is None:
                    unresolved += 1
                    merge_rows.append(dict(k=k_, tcap=fr['tcap'], base_record=None, final=None, requests_expected=seq_counts.get(k_, 0), requests_merged=None, requests=[]))
                    continue
                fr['merge_done'] = end_
                frame_final_ms.append((end_ - fr['tcap']) * 1000)
                merge_rows.append(dict(k=k_, tcap=fr['tcap'], base_record=end_, final=end_, requests_expected=seq_counts.get(k_, 0), requests_merged=None, requests=[]))
        fb_merge_summary = dict(mode='async' if ndp.fbasync else 'sync', frames=len(frames), frame_final_latency_count=len(frame_final_ms),
                                frame_final_latency_p95_ms=pct(frame_final_ms, 95) if frame_final_ms else None,
                                frame_final_latency_max_ms=max(frame_final_ms) if frame_final_ms else None, unresolved_frames=unresolved,
                                requests_expected=sum(seq_counts.values()), requests_merged=len(fb_async_rows) if ndp.fbasync else None,
                                end_s=full_end - T0[0], drain_s=full_end - t_end)
        if args.e17:
            fb_merge_summary['request_audit'] = fb_request_audit
    pt1 = time.process_time() if args.prof else 0.0
    if args.e15:
        ru1, tk1 = resource.getrusage(resource.RUSAGE_SELF), e15_io.proc_cpu()
        samp.stop()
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
    fb_async_summary = None
    if ndp is not None and ndp.fbasync:
        merged_lat = [r['latency_ms'] for r in fb_async_rows if r['latency_ms'] is not None]
        decode_lat = [r['decode_latency_ms'] for r in fb_async_rows if r['decode_latency_ms'] is not None]
        accepted_lat = [r['latency_ms'] for r in fb_async_rows if r['outputs'] and r['latency_ms'] is not None]
        accepted_decode_lat = [r['decode_latency_ms'] for r in fb_async_rows if r['outputs'] and r['decode_latency_ms'] is not None]
        st_ = ndp.fb_stats
        fb_async_summary = dict(requests=st_['tries'], merged=len(fb_async_rows), completed=st_['fb_async_done'], dropped=st_['fb_drop'], errors=st_['fb_async_errors'],
                                qmax=st_['fb_async_qmax'], threads=ndp.fbthreads, queue_limit=ndp.fbq,
                                latency_p95_ms=pct(merged_lat, 95) if merged_lat else None,
                                accepted_latency_p95_ms=pct(accepted_lat, 95) if accepted_lat else None,
                                decode_latency_p95_ms=pct(decode_lat, 95) if decode_lat else None,
                                accepted_decode_latency_p95_ms=pct(accepted_decode_lat, 95) if accepted_decode_lat else None,
                                end_s=full_end - T0[0], drain_s=full_end - t_end,
                                request_rate_per_busy_s=st_['fb_async_done'] / st_['fb_async_service_s'] if st_['fb_async_service_s'] else None)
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
        judge_mot_timeouts=jstat.get('mot_timeouts', 0) if judge is not None else None, judge_mot_waits=jstat.get('mot_waits', 0) if judge is not None else None,
        judge_mot_wait_max_ms=jstat.get('mot_wait_max_ms', 0.0) if judge is not None else None,
        judge_late_obs=judge.stats['late_obs'] if judge is not None else None, judge_late_new_books=judge.stats['late_new_books'] if judge is not None else None,
        audit_checked=cnt['audit_n'], audit_mismatch=cnt['audit_bad'], audit_partial=cnt['audit_partial'], audit_noread=cnt['audit_noread'],
        fb_async=fb_async_summary, fb_merge=fb_merge_summary, **hw)
    if e20_summary is not None:
        summary['e21' if args.e21_queue is not None else 'e20'] = e20_summary
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    if args.dump_overlay:
        (out / 'overlay.jsonl').write_text('\n'.join(json.dumps(dict(k=r['k'], t=round(r['tcap'] - T0[0], 3), items=ov.get(r['k'], []))) for r in rows) + '\n')
    (out / 'codes.json').write_text(json.dumps([dict(format=f, text=t, first_frame=e['first_k'], first_t=round(e['t'], 3), weak=is_weak(f, t),
                                                     variants=sorted(e['variants'])) for (f, t), e in sorted(unique.items(), key=lambda kv: kv[1]['t'])], ensure_ascii=False))
    if args.dump_obs:
        (out / 'obs.json').write_text(json.dumps({t: sorted(v) for t, v in obs.items()}, ensure_ascii=False))
        if e20_manager is not None:
            base_obs = {t: sorted([list(v) for v in values]) for t, values in obs.items()}
            final_obs = {t: [list(v) for v in values] for t, values in base_obs.items()}
            for item in e20_manager.accepted:
                final_obs.setdefault(item['text'], []).append([item['k'], round(item['c'][0], 1), round(item['c'][1], 1)])
            for values in final_obs.values():
                values.sort(key=lambda v: (int(v[0]), float(v[1]), float(v[2])))
            (out / 'base_obs.json').write_text(json.dumps(base_obs, ensure_ascii=False))
            (out / ('e21_final_obs.json' if args.e21_queue is not None else 'e20_final_obs.json')).write_text(json.dumps(final_obs, ensure_ascii=False))
    if judge is not None:
        (out / 'events.jsonl').write_text('\n'.join(judge.lines) + '\n')
        (out / 'judge_ms.json').write_text(json.dumps([round(v, 4) for v in judge_ms]))
    if args.prof:
        from nd import MAX_ROIS
        write_prof(out, profrows, T0[0], dict(max_rois=MAX_ROIS, process_cpu_s=pt1 - pt0, run_s=t_end - t_start, mean_cores=(pt1 - pt0) / (t_end - t_start), nd_spec=args.nd, workers=args.workers, fpar=ndp.fpar, rsplit=ndp.rsplit, motion=args.motion,
                                              note='process_cpu_s = time.process_time() 차이(전 스레드 합, 센서·입력·이동량 스레드 포함). 시각 열은 입력 스레드 시작 T0 기준 ms'))
    if args.prof and use_fb:   # E15 15a: 대체 해독 단계(프레임당 fb_frames.csv, 호출당 fb_prof.csv)
        import e15_io as _e15io
        _e15io.write_fb(out, profrows)
    if args.e15:   # E15 15a: 입력 스레드·잠금·프로세스 CPU·sysfs 기록. 시각은 입력 스레드 시작(T0) 기준 ms
        t0_ = T0[0]
        with open(out / 'e15_input.csv', 'w', newline='') as f_:
            w_ = csv.writer(f_)
            w_.writerow(['k', 'rd_start_ms', 'rd_end_ms', 'rd_ms', 'rd_cpu_ms', 'sched_ms', 'tcap_ms', 'deliver_ms', 'deliver_late_ms', 'mot_start_ms', 'mot_end_ms', 'mot_ms', 'mot_cpu_ms'])
            for k_, a_, re_, rc_, sc_, tc_, dl_ in e15_in:
                m_ = e15_mot.get(k_)
                w_.writerow([k_, round((a_ - t0_) * 1000, 3), round((re_ - t0_) * 1000, 3), round((re_ - a_) * 1000, 3), round(rc_ * 1000, 3), round((sc_ - t0_) * 1000, 3), round((tc_ - t0_) * 1000, 3),
                             round((dl_ - t0_) * 1000, 3), round((dl_ - sc_) * 1000, 3)] + ([round((m_[0] - t0_) * 1000, 3), round((m_[1] - t0_) * 1000, 3), round((m_[1] - m_[0]) * 1000, 3), round(m_[2] * 1000, 3)] if m_ else ['', '', '', '']))
        with open(out / 'e15_lock.csv', 'w', newline='') as f_:
            w_ = csv.writer(f_)
            w_.writerow(['thread', 't_ms', 'wait_ms', 'hold_ms'])
            w_.writerows([[n_, round((t_ - t0_) * 1000, 3), round(wt_ * 1000, 4), round(hd_ * 1000, 4)] for n_, t_, wt_, hd_ in lock.rows])
        samp.write(out / 'e15_sysfs.csv', t0_)
        dt_ = {tid: (tk1[tid][0], round(tk1[tid][1] - tk0.get(tid, (tk1[tid][0], 0.0))[1], 3)) for tid in tk1}
        cpu_s = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
        (out / 'e15_proc.json').write_text(json.dumps(dict(
            run_s=t_end - t_start, run_s_through_merge=full_end - t_start, process_cpu_s=cpu_s,
            process_cpu_s_per_video_s=cpu_s / (N / args.fps),
            rusage=dict(utime_s=ru1.ru_utime - ru0.ru_utime, stime_s=ru1.ru_stime - ru0.ru_stime, nvcsw=ru1.ru_nvcsw - ru0.ru_nvcsw, nivcsw=ru1.ru_nivcsw - ru0.ru_nivcsw,
                                               minflt=ru1.ru_minflt - ru0.ru_minflt, majflt=ru1.ru_majflt - ru0.ru_majflt, maxrss_kb=ru1.ru_maxrss),
            threads_cpu_s={str(t_): dict(name=n_, cpu_s=c_) for t_, (n_, c_) in dt_.items()}, env=e15_env, sysfs_samples=len(samp.rows), sysfs_period_s=samp.period,
            note='rusage = 입력 준비 뒤부터 모든 기본 워커와 비동기 병합이 끝난 뒤까지의 프로세스 전체 CPU(끝난 스레드 포함). run_s_through_merge 는 입력 루프부터 최종 병합까지의 벽시계 시간.'), ensure_ascii=False, indent=1))
    if args.e17:
        a_, b_ = e17_boundary['cpu_start'], e17_boundary['cpu_end']
        cpu_user, cpu_sys = b_.ru_utime - a_.ru_utime, b_.ru_stime - a_.ru_stime
        (out / 'e17_cpu.json').write_text(json.dumps(dict(
            boundary='reader immediately before first cap.read through just after full_end final merge',
            wall_start=e17_boundary['wall_start'], wall_end=e17_boundary['wall_end'],
            user_cpu_s=cpu_user, system_cpu_s=cpu_sys, process_cpu_s=cpu_user + cpu_sys,
            video_s=N / args.fps, cpu_s_per_video_s=(cpu_user + cpu_sys) / (N / args.fps)), ensure_ascii=False, indent=1))
        if ndp is not None and ndp.e17trace:
            times = ('tile_start', 'tile_end', 'roi_submit', 'roi_start', 'roi_end', 'boxes_ready')
            trace = []
            for r_ in sorted(ndp.e17_rows, key=lambda q: q['k'] if q['k'] is not None else -1):
                row_ = {k_: v_ for k_, v_ in r_.items() if k_ not in times}
                row_.update({f'{k_}_ms': round((r_[k_] - T0[0]) * 1000, 3) for k_ in times})
                trace.append(row_)
            (out / 'e17_roi.jsonl').write_text('\n'.join(json.dumps(r_, ensure_ascii=False) for r_ in trace) + ('\n' if trace else ''))
    if e20_manager is not None and e20_manager.errors:
        raise RuntimeError('E20 sidecar errors: ' + '; '.join(e20_manager.errors))
    if args.e15 or args.e15_workers:
        t0_ = T0[0]
        with open(out / 'e15_workers.csv', 'w', newline='') as f_:
            w_ = csv.writer(f_)
            w_.writerow(['k', 'tid', 'start_ms', 'end_ms', 'start_mono_ns', 'end_mono_ns'])
            w_.writerows([[k_, tid_, round((a_ - t0_) * 1000, 3), round((b_ - t0_) * 1000, 3), int(a_ * 1e9), int(b_ * 1e9)] for k_, tid_, a_, b_ in e15_workers])
    if use_fb:  # E13 13e: 고른 ROI(선점 시각), 받아들인 대체 해독 출력, 요약. 시각은 입력 스레드 시작(T0) 기준 초
        sel_ = sorted(ndp.fb_sel_log, key=lambda d: (d['k'], d.get('seq', d['t'])))
        obs_ = sorted(ndp.fb_obs, key=lambda d: (d['k'], tuple(d['seq']) if isinstance(d.get('seq'), list) else (), d['t']))
        obs_out = []
        for d in obs_:
            d_ = dict(d, t=round(d['t'] - T0[0], 4))
            if isinstance(d.get('seq'), list):
                d_['seq'] = seq_map.get((d['k'], *d['seq']))
            obs_out.append(d_)
        (out / 'fb_sel.jsonl').write_text('\n'.join(json.dumps(dict(d, t=round(d['t'] - T0[0], 4))) for d in sel_) + '\n')
        (out / 'fb_obs.jsonl').write_text('\n'.join(json.dumps(d) for d in obs_out) + '\n')
        if ndp.fb:
            merge_out = [dict(r, tcap=round(r['tcap'] - T0[0], 4),
                              base_record=None if r['base_record'] is None else round(r['base_record'] - T0[0], 4),
                              final=None if r['final'] is None else round(r['final'] - T0[0], 4),
                              requests=[dict(q, merged=None if q['merged'] is None else round(q['merged'] - T0[0], 4)) for q in r['requests']])
                      for r in sorted(merge_rows, key=lambda d: d['k'])]
            (out / 'fb_merge.jsonl').write_text('\n'.join(json.dumps(r) for r in merge_out) + ('\n' if merge_out else ''))
        (out / 'fb_stats.json').write_text(json.dumps(dict(ndp.fb_stats, fb=ndp.fb, fbk=ndp.fbk, fbsel=ndp.fbsel, sel_lines=len(sel_), obs_lines=len(obs_), sites=int(ndp._sites.ns) if ndp.fbsel == 'lru' else None,
                                                           new_sites=int(ndp._sites.new_sites) if ndp.fbsel == 'lru' else None), indent=1))
        if ndp.fbasync:
            rows_out = []
            for r in fb_async_rows:
                d_ = {k: v for k, v in r.items() if k != 'seqkey'}
                d_['tcap'] = None if r['tcap'] is None else round(r['tcap'] - T0[0], 4)
                d_['enqueued'] = round(r['enqueued'] - T0[0], 4)
                d_['started'] = None if r['started'] is None else round(r['started'] - T0[0], 4)
                d_['done'] = round(r['done'] - T0[0], 4)
                d_['merged'] = None if r['merged'] is None else round(r['merged'] - T0[0], 4)
                if args.e17:
                    d_['queue_put'] = round(r['queue_put'] - T0[0], 4)
                    d_['collector_get'] = round(r['collector_get'] - T0[0], 4)
                    d_['merge_start'] = round(r['merge_start'] - T0[0], 4)
                rows_out.append(d_)
            (out / 'fb_async.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False, default=str) for r in rows_out) + ('\n' if rows_out else ''))
    if cf is not None:  # E14 14d: ·c 를 지난 관측(확정 시각 순), 거르기 통계(합의 대기는 판정에 쓰지 않는다)
        (out / 'fb_obs_c.jsonl').write_text('\n'.join(json.dumps(r_) for r_ in fbc_rows) + ('\n' if fbc_rows else ''))
        wa = [r_['wait_ms'] for r_ in fbc_rows if r_['wait_ms'] is not None]
        wr = [r_['wait_ms'] for r_ in fbc_rows if r_['wait_ms'] is not None and r_['retro']]
        st_ = lambda v: dict(n=len(v), median=float(np.median(v)) if v else None, p95=pct(v, 95) if v else None, max=float(max(v)) if v else None)
        pend_pos, pend_nopos = cf.pending()
        (out / 'fbc_stats.json').write_text(json.dumps(dict(
            raw_in=cf.n_in, raw_nopos=cf.n_nopos, kept=cf.n_out, pending_pos=pend_pos, pending_nopos=pend_nopos, pairs_checked=cf.pairs_checked, pred_pairs=cf.pred_pairs,
            retro_kept=sum(1 for r_ in fbc_rows if r_['retro']), filter_ms=dict(st_(cf.add_ms), mean=float(np.mean(cf.add_ms)) if cf.add_ms else None, total=float(np.sum(cf.add_ms)) if cf.add_ms else 0.0),
            wait_ms_all=st_(wa), wait_ms_retro=st_(wr), motion_ms_mean=float(np.mean(mot_ms)) if mot_ms else None, motion_ms_p95=pct(mot_ms, 95) if mot_ms else None,
            note='wait_ms = 확정 시각(거르기가 끝난 시각) - 그 관측 프레임의 캡처 시각. retro = 먼저 온 관측이 나중 프레임의 거르기에서 확정된 것. 판정에 쓰지 않는다(8-14절 14d 지시 4번)'), indent=1))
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
