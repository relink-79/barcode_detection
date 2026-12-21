#!/usr/bin/env python3
"""E15 15a ② 파이프라인 밖 확장성 시험 (계획서 plans/E15_cpu_relief_gpu_20261218.md 15a ②, H1 판별 입력). 단계 0 을 지난 뒤 큐가 부른다(시간을 재는 실행).
같은 입력(영상 50프레임의 ROI 200개, 타일 50장, 실패 ROI 200개, 시드 20261802)으로 아래 워크로드를 스레드 1·2·3개에서 동시에 돌려 처리량이 스레드 수에 비례하는지 본다.
  tile_zx  : 타일 50장 해독(NDPipeline._decode_region, 타일 사슬)
  roi_zx   : ROI 200개 해독(ROI 사슬 up2 + zxing)
  roi_find : ROI 찾기(NDPipeline._rois_cpu) 50프레임
  motion   : 움직임(gray480 + cv2.phaseCorrelate, 프레임 쌍 149개, expbench 와 같은 정의)
  read_mjpg: 영상 읽기(스레드마다 자기 VideoCapture 로 앞 150프레임, 속도 맞추기 없음)
  zr       : Zr 대체 해독(NDPipeline._fb_one: 준비 → ×4 → CLAHE → zxing) 실패 ROI 200개
각 스레드가 같은 목록 전체를 돈다(스레드 n개 = 일 n배). 처리량 = n × 목록 길이 / 벽시계. cvt(cv2 스레드 수)는 1 과 2 로 각각. 회마다 첫 회는 예열로 버리고 5회 중앙값을 쓴다.
부가: ROI 찾기 안 박스 단계의 닫힘(morphologyEx) 대 연결 요소(connectedComponentsWithStats) 시간 몫(한 스레드, G2 의 몫 추정).
출력: results/e15/scale.json, scale.md. 이 스크립트는 판정을 하지 않는다(문턱 비교는 보고서에서).
"""
import json
import resource
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e11_offline as E  # noqa: E402
import e13_identity as I  # noqa: E402
from nd import NDPipeline, _fb_edge  # noqa: E402

import os
OUT = Path(os.environ.get('E15_SCALE_OUT', ROOT / 'results/e15'))   # 점검용으로만 바꾼다(스모크)
REPS = int(os.environ.get('E15_SCALE_REPS', '5'))
pc = time.perf_counter


def build(p):
    rng = np.random.default_rng(20261802)
    ks = sorted(int(k) for k in rng.choice(E.NFR, 50, replace=False))
    cap = cv2.VideoCapture(E.VIDEO)
    grays = []
    for k in ks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, f = cap.read()
        assert ok
        grays.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    tiles = [t for g in grays[:25] for t in p._tiles(g)]
    rois, fails = [], []
    for g in grays:
        for x1, y1, x2, y2, o in p._rois_cpu(g):
            it = (g[y1:y2, x1:x2], o, p.rchains, x1, y1)
            rois.append(it)
            if not p._decode_region(it) and not _fb_edge([x1, y1, x2, y2]):
                fails.append((g, it))
    return ks, grays, tiles, rois[:200], fails[:200], len(rois), len(fails)


def workloads(p, grays, tiles, rois, fails):
    return {
        'tile_zx': (lambda it: p._decode_region(it), tiles),
        'roi_zx': (lambda it: p._decode_region(it), rois),
        'roi_find': (lambda g: p._rois_cpu(g), grays),
        'zr': (lambda gi: p._fb_one(gi[0], gi[1]), fails),
    }   # 영상 읽기·움직임은 main 에서 따로 더한다


WIN = cv2.createHanningWindow((480, 270), cv2.CV_32F)
gray480 = lambda f: cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)   # expbench.py 와 같은 정의


def read_frames(n=200):
    cap = cv2.VideoCapture(E.VIDEO)
    out = []
    for _ in range(n):
        ok, f = cap.read()
        assert ok
        out.append(f)
    return out


def motion_pair(fp):
    a, b = gray480(fp[0]), gray480(fp[1])
    return cv2.phaseCorrelate(a, b, WIN)


def run_read(n, frames=150):
    """n 개 스레드가 각자 VideoCapture 로 영상 앞 `frames` 프레임을 읽는다(디코드만, 속도 맞추기 없음). 기록은 run_n 과 같은 모양."""
    bar, tcpu, end = threading.Barrier(n + 1), [0.0] * n, [0.0] * n

    def th(i):
        c = cv2.VideoCapture(E.VIDEO)
        bar.wait()
        c0 = time.thread_time()
        for _ in range(frames):
            c.read()
        tcpu[i] = time.thread_time() - c0
        end[i] = pc()
    ts = [threading.Thread(target=th, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    bar.wait()
    t0 = pc()
    for t in ts:
        t.join()
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    return max(end) - t0, (r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime), sum(tcpu)


def run_n(fn, items, n):
    """n 개 스레드가 같은 목록 전체를 동시에 돈다. (벽시계 s, 프로세스 CPU s, 스레드 CPU 합 s)"""
    bar, tcpu, end = threading.Barrier(n + 1), [0.0] * n, [0.0] * n

    def th(i):
        bar.wait()
        c0 = time.thread_time()
        for x in items:
            fn(x)
        tcpu[i] = time.thread_time() - c0
        end[i] = pc()
    ts = [threading.Thread(target=th, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    bar.wait()
    t0 = pc()
    for t in ts:
        t.join()
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    return max(end) - t0, (r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime), sum(tcpu)


def box_split(p, grays):
    """ROI 찾기 안 닫힘 / 연결 요소 / 전체 시간(한 스레드, 50프레임). nd.py 의 호출을 시간 재는 껍데기로 감싼다(결과는 그대로)."""
    acc = dict(close=0.0, ccl=0.0)
    o_m, o_c = cv2.morphologyEx, cv2.connectedComponentsWithStats

    def m(*a, **k):
        t = pc()
        r = o_m(*a, **k)
        acc['close'] += pc() - t
        return r

    def c(*a, **k):
        t = pc()
        r = o_c(*a, **k)
        acc['ccl'] += pc() - t
        return r
    cv2.morphologyEx, cv2.connectedComponentsWithStats = m, c
    try:
        t0 = pc()
        for g in grays:
            p._rois_cpu(g)
        tot = pc() - t0
    finally:
        cv2.morphologyEx, cv2.connectedComponentsWithStats = o_m, o_c
    return dict(find_total_ms=tot / len(grays) * 1000, close_ms=acc['close'] / len(grays) * 1000, ccl_ms=acc['ccl'] / len(grays) * 1000)


def main():
    res = dict(date=time.strftime('%F %T'), reps=REPS, spec=f'{I.E13B};cvt=<1|2>;fb=zr;fbk=2;fbsel=randf', cv2_threads_default=cv2.getNumThreads(), rows=[], box=[])
    for cvt in (1, 2):
        p = NDPipeline(f'{I.E13B};cvt={cvt};fb=zr;fbk=2;fbsel=randf', 1920, 1080)   # R 와 같은 설정(Zr 경로가 Gallo 를 불러오도록 fb=zr 을 켠다). cvt 만 1, 2
        assert cv2.getNumThreads() == cvt, (cv2.getNumThreads(), cvt)
        ks, grays, tiles, rois, fails, n_roi_all, n_fail_all = build(p)
        grays_bgr = read_frames(150)
        if cvt == 1:
            res['inputs'] = dict(frames=ks, tiles=len(tiles), rois=len(rois), zr_requests=len(fails), rois_found_total=n_roi_all, failed_total=n_fail_all)
        W = workloads(p, grays, tiles, rois, fails)
        W['motion'] = (motion_pair, [(grays_bgr[i], grays_bgr[i + 1]) for i in range(len(grays_bgr) - 1)])
        res['box'].append(dict(cvt=cvt, **box_split(p, grays)))
        base = None
        for n in (1, 2, 3):
            runs = [run_read(n) for _ in range(REPS + 1)][1:]
            wall, cpu, tcpu = (float(np.median([r[i] for r in runs])) for i in range(3))
            thr = n * 150 / wall
            base = base or thr
            res['rows'].append(dict(cvt=cvt, workload='read_mjpg', threads=n, items=150, wall_s=wall, wall_all=[r[0] for r in runs], proc_cpu_s=cpu, thread_cpu_s=tcpu, throughput_per_s=thr,
                                    scale_vs_1=thr / base, cores_used=cpu / wall, per_item_ms_1thread=1000 * (wall / 150) if n == 1 else None))
            print(f'cvt={cvt} read_mjpg n={n}: wall {wall:.3f}s thr {thr:.1f}/s x{thr / base:.2f} cores {cpu / wall:.2f}', flush=True)
        for name, (fn, items) in W.items():
            for x in items[:20]:   # 예열
                fn(x)
            base = None
            for n in (1, 2, 3):
                runs = [run_n(fn, items, n) for _ in range(REPS + 1)][1:]
                wall = float(np.median([r[0] for r in runs]))
                cpu = float(np.median([r[1] for r in runs]))
                tcpu = float(np.median([r[2] for r in runs]))
                thr = n * len(items) / wall
                base = base or thr
                res['rows'].append(dict(cvt=cvt, workload=name, threads=n, items=len(items), wall_s=wall, wall_all=[r[0] for r in runs], proc_cpu_s=cpu, thread_cpu_s=tcpu, throughput_per_s=thr,
                                        scale_vs_1=thr / base, cores_used=cpu / wall, per_item_ms_1thread=1000 * (wall / len(items)) if n == 1 else None))
                print(f'cvt={cvt} {name} n={n}: wall {wall:.3f}s thr {thr:.1f}/s x{thr / base:.2f} cores {cpu / wall:.2f}', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'scale.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    L = ['# E15 15a ② 파이프라인 밖 확장성 시험 (같은 입력, 스레드 1·2·3개 동시)', '',
         f'`exp/e15_scale.py`, 실행 {res["date"]}. 입력: 영상 50프레임(시드 20261802), 타일 {res["inputs"]["tiles"]}장, ROI {res["inputs"]["rois"]}개(찾은 ROI 전체 {res["inputs"]["rois_found_total"]}개 중 앞 200), 실패 ROI(대체 해독 요청) {res["inputs"]["zr_requests"]}개(전체 {res["inputs"]["failed_total"]}개, 테두리 제외). '
         f'각 스레드가 목록 전체를 돈다(스레드 n개 = 일 n배). {REPS}회 중앙값(첫 회 예열 제외). cv2 스레드 수 cvt = 1, 2. 처리량 비 = n개 처리량 / 1개 처리량(이상적이면 n). H1 의 확장성 조건(스레드 3개가 1개의 1.5배 미만)은 보고서에서 비교한다.', '',
         '| cvt | 워크로드 | 스레드 | 항목 수(스레드당) | 벽시계 s | 처리량 /s | 처리량 비 (n=1 기준) | 사용 코어(프로세스 CPU/벽시계) | 스레드 CPU 합 s |', '|---|---|---|---|---|---|---|---|---|']
    L += [f'| {r["cvt"]} | {r["workload"]} | {r["threads"]} | {r["items"]} | {r["wall_s"]:.3f} | {r["throughput_per_s"]:.1f} | {r["scale_vs_1"]:.2f} | {r["cores_used"]:.2f} | {r["thread_cpu_s"]:.3f} |' for r in res['rows']]
    L += ['', '## ROI 찾기 안 박스 단계(한 스레드, 프레임당 ms)', '', '| cvt | ROI 찾기 전체 | 닫힘(morphologyEx) | 연결 요소 | 닫힘 몫 |', '|---|---|---|---|---|']
    L += [f'| {b["cvt"]} | {b["find_total_ms"]:.2f} | {b["close_ms"]:.2f} | {b["ccl_ms"]:.2f} | {b["close_ms"] / b["find_total_ms"] * 100:.0f}% |' for b in res['box']]
    (OUT / 'scale.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L[-12:]))


if __name__ == '__main__':
    main()
