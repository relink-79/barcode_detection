#!/usr/bin/env python3
"""E9 9c 오프라인 점검 (계획서 plans/E9_profile_nd9_20261214.md 단계 3). 보드 시간 측정이 아니라 코드 점검이다.

영상의 한 구간(기본 앞 600프레임)을 한 스레드에서 NDPipeline(= e9_off 와 같은 nd9 설정)에 넣어 prof 꺼짐/켜짐을 비교한다.
  (a) 프레임마다 결과 목록(format, text, c)이 같다                        → 통과 = 불일치 프레임 0
  (b) 켜짐에서 (단계 합 / dec)의 프레임 평균이 0.95 이상이다                → 단계 합 = gray+tile+roi_find+skipcov+roi_dec, dec = ndp(frame) 호출 벽시계
  (c) 켜짐 − 꺼짐 총 시간 차이가 2% 이하다                               → 꺼짐·켜짐을 번갈아 2회씩(off,on,off,on) 재서 평균
추가(기준 아님, 같은 세 가지를 다른 구간에서 한 번 더): 앞 600프레임은 바코드가 거의 없는 구간이라 ROI 해독이 많은 구간(기본 3800~4099)에서도 본다.

사용: venv-lab/bin/python exp/e9_offline_check.py [--start 0 --n 600] [--extra-start 3800 --extra-n 300] [--out results/e9/e9_offline_check.txt]
측정 중인 보드 작업이 없을 때만 돌린다(CPU 를 쓴다).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matrix  # noqa: E402
from nd import NDPipeline  # noqa: E402

VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
TOP = ['gray', 'tile', 'roi_find', 'skipcov', 'roi_dec']
THR_SUM, THR_OVH = 0.95, 2.0

ap = argparse.ArgumentParser()
ap.add_argument('--start', type=int, default=0)
ap.add_argument('--n', type=int, default=600)
ap.add_argument('--extra-start', type=int, default=3800)
ap.add_argument('--extra-n', type=int, default=300)
ap.add_argument('--out', default=str(HERE.parent / 'results/e9/e9_offline_check.txt'))
args = ap.parse_args()

a_ = matrix.E['e9_off'][1]
SPEC = a_[a_.index('--nd') + 1]
cap0 = cv2.VideoCapture(VIDEO)
ok, first = cap0.read()
H, W = first.shape[:2]
log = []


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def read_frames(start, n):
    """start 프레임부터 n개를 차례로 돌려준다(읽는 시간은 재지 않는다). 구간 시작은 순차 디코딩으로 맞춘다(탐색은 쓰지 않는다)."""
    c = cv2.VideoCapture(VIDEO)
    for _ in range(start):
        c.grab()
    for _ in range(n):
        ok_, f = c.read()
        if not ok_:
            return
        yield f


def make(prof):
    p = NDPipeline(SPEC, W, H, prof=prof)
    for _ in range(3):
        p(first)
    p.stats.update(frames=0, regions=0)
    if prof:
        p.take_prof()
    return p


def same(x, y):
    return len(x) == len(y) and all(a['format'] == b['format'] and a['text'] == b['text'] and a['c'] == b['c'] for a, b in zip(x, y))


def check_window(start, n, title):
    P(f'\n## {title}: 프레임 {start}~{start + n - 1} ({n}개)\n')
    off, on = make(False), make(True)
    # (a)+(b): 같은 프레임을 꺼짐·켜짐에 차례로 넣는다(프레임마다 순서를 번갈아 한쪽이 항상 먼저 도는 편향을 없앤다)
    n_diff, ratios, dec_on, dec_off, rows = 0, [], [], [], []
    found_n, max_rois = 0, 0
    first_diff = None
    for i, f in enumerate(read_frames(start, n)):
        order = (False, True) if i % 2 == 0 else (True, False)
        res = {}
        for pr in order:
            p_ = on if pr else off
            t = time.perf_counter()
            res[pr] = p_(f)
            d = (time.perf_counter() - t) * 1000
            (dec_on if pr else dec_off).append(d)
        if not same(res[False], res[True]):
            n_diff += 1
            first_diff = first_diff if first_diff is not None else start + i
        rec = on.take_prof()
        st = {s: rec.get(s, (0.0, 0.0))[0] * 1000 for s in TOP}
        ratios.append(sum(st.values()) / dec_on[-1])
        rows.append((st, rec.get('call', (0, 0))[0] * 1000, rec.get('n_cand', 0), rec.get('n_roi_raw', 0), rec.get('n_roi_dec', 0), len(rec['regions'])))
        found_n += len(res[False])
        max_rois += int(rec.get('n_cand', 0) > 40)
    ratios = np.array(ratios)
    ok_a = n_diff == 0
    ok_b = ratios.mean() >= THR_SUM
    P(f'(a) 결과 목록(format, text, c)이 다른 프레임: {n_diff}개 / {n} → {"통과" if ok_a else "실패(첫 불일치 프레임 " + str(first_diff) + ")"}   (읽힌 코드 합계 {found_n}개)')
    P(f'(b) 단계 합 / dec 의 프레임 평균: {ratios.mean():.4f} (최솟값 {ratios.min():.4f}, 5% 분위 {np.percentile(ratios, 5):.4f}; 합의 비 {sum(sum(r[0].values()) for r in rows) / sum(dec_on):.4f}) → {"통과" if ok_b else "실패"} (기준 >= {THR_SUM})')
    P(f'    __call__ 내부 전체 / dec: {np.mean([r[1] / d for r, d in zip(rows, dec_on)]):.4f}  (dec 는 ndp(frame) 호출 바깥 벽시계; 차이는 호출·반환 비용)')
    P('    단계별 평균 ms: ' + ', '.join(f'{s} {np.mean([r[0][s] for r in rows]):.2f}' for s in TOP) + f'; dec(켜짐) 평균 {np.mean(dec_on):.2f}, dec(꺼짐) 평균 {np.mean(dec_off):.2f}')
    P(f'    프레임당 ROI 후보(n_cand) 평균 {np.mean([r[2] for r in rows]):.1f}, 해독한 ROI(n_roi_dec) 평균 {np.mean([r[4] for r in rows]):.1f}, 영역 기록 수 평균 {np.mean([r[5] for r in rows]):.1f}, MAX_ROIS(40) 초과 후보 프레임 {max_rois}개')
    # (c) 오버헤드: off,on,off,on 로 번갈아 총 시간을 잰다(읽는 시간 제외, ndp 호출만)
    tot = {False: [], True: []}
    pipes = {False: off, True: on}
    for pr in (False, True, False, True):
        p_ = pipes[pr]
        s = 0.0
        for f in read_frames(start, n):
            t = time.perf_counter()
            p_(f)
            s += time.perf_counter() - t
            if pr:
                p_.take_prof()
        tot[pr].append(s)
    m_off, m_on = np.mean(tot[False]), np.mean(tot[True])
    ovh = (m_on - m_off) / m_off * 100
    ok_c = ovh <= THR_OVH
    P(f'(c) 총 시간(해독 호출만, 초): 꺼짐 {tot[False][0]:.2f}, {tot[False][1]:.2f} / 켜짐 {tot[True][0]:.2f}, {tot[True][1]:.2f} → 평균 꺼짐 {m_off:.2f}, 켜짐 {m_on:.2f}, 오버헤드 {ovh:+.2f}% → {"통과" if ok_c else "실패"} (기준 <= {THR_OVH}%)')
    P(f'    프레임당 평균 ms: 꺼짐 {m_off / n * 1000:.2f}, 켜짐 {m_on / n * 1000:.2f} (차이 {(m_on - m_off) / n * 1000:+.3f} ms)')
    return ok_a, ok_b, ok_c


P(f'# E9 9c 오프라인 점검 {time.strftime("%Y-%m-%d %H:%M:%S")}')
P(f'설정(e9_off 와 같은 --nd): {SPEC}')
P(f'영상 {VIDEO} ({W}x{H}); 한 스레드, OpenCV 스레드 수 {cv2.getNumThreads()}; 워커·큐·이동량 없음(해독기 단독)')
ra = check_window(args.start, args.n, '계획서 기준 구간')
rb = check_window(args.extra_start, args.extra_n, '추가 구간(기준 아님: ROI 해독이 많은 곳)') if args.extra_n else (True, True, True)
P('\n## 결과 요약\n')
P(f'- 계획서 기준 구간: (a) {"통과" if ra[0] else "실패"}, (b) {"통과" if ra[1] else "실패"}, (c) {"통과" if ra[2] else "실패"}')
P(f'- 추가 구간(참고): (a) {"통과" if rb[0] else "실패"}, (b) {"통과" if rb[1] else "실패"}, (c) {"통과" if rb[2] else "실패"}')
P(f'- 9d 진행 가능: {"예(계획서 기준 구간 셋 다 통과)" if all(ra) else "아니오 → 계획 세션에 보고하고 기다린다"}')
Path(args.out).write_text('\n'.join(log) + '\n', encoding='utf-8')
print('wrote', args.out)
