"""E7 회귀 확인 (계획서 plans/E7_nd9_order_20261211.md §5 단계 1)
  r1  바꾼 nd.py 와 백업 원본(results/e7/backup/nd_orig.py)이 영상 앞 N프레임에서 프레임별로 같은 코드 목록(형식, 텍스트)을 내는가. 통과 조건: 완전히 같음
  r3  중심 좌표 검증: 같은 프레임에서 nd 와 E0 캐시(YOLO own 코드)가 같은 코드를 읽은 경우 nd 중심 x 와 YOLO 박스 중심 x 의 차이.
      띠(타일) 단계와 ROI 단계를 따로 집계(÷2 배율 오류를 잡기 위해). 통과 조건: 각 단계에서 |차이| 중앙값 ≤ 10px, 95백분위 ≤ 30px
      단계 분리는 NDPipeline.__call__ 과 같은 호출(_tiles/_run, _rois_cpu/_run)을 단계별로 직접 한다(skipcov 로 ROI 를 거르지 않음 → ROI 단계 표본이 충분해진다).
사용: venv-lab/bin/python exp/e7_regress.py r1 [--frames 300]
      venv-lab/bin/python exp/e7_regress.py r3 --cache results/slot_cache/<video> [--step 6]
"""
import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matrix  # noqa: E402
from nd import NDPipeline  # noqa: E402

VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
E7 = matrix.E['e7_base'][1]
SPEC = E7[E7.index('--nd') + 1]
ap = argparse.ArgumentParser()
ap.add_argument('cmd', choices=['r1', 'r3'])
ap.add_argument('--frames', type=int, default=300)
ap.add_argument('--start', type=int, default=0, help='r1: 시작 프레임(앞 300프레임에는 코드가 없어서 코드가 있는 구간을 따로 본다)')
ap.add_argument('--cache')
ap.add_argument('--step', type=int, default=6)
args = ap.parse_args()
OWN_TOL = 5

cap = cv2.VideoCapture(VIDEO)
ok, first = cap.read()
H, W = first.shape[:2]
new = NDPipeline(SPEC, W, H)

if args.cmd == 'r1':
    spec = importlib.util.spec_from_file_location('nd_orig', HERE.parent / 'results/e7/backup/nd_orig.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old = mod.NDPipeline(SPEC, W, H)
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    bad, ncodes, nctr, frames_with = 0, 0, 0, 0
    for k in range(args.start, args.start + args.frames):
        ok, f = cap.read()
        a = [(c['format'], c['text']) for c in old(f)]
        out = new(f)
        b = [(c['format'], c['text']) for c in out]
        bad += a != b  # 순서까지 같아야 함(같은 입력·한 스레드라 결정적)
        ncodes += len(b); nctr += sum(c['c'] is not None for c in out); frames_with += bool(b)
        if a != b:
            print(f'  프레임 {k} 불일치: 원본 {sorted(set(a) - set(b))} 새 {sorted(set(b) - set(a))}')
    print(f'R1: 프레임 {args.start}~{args.start + args.frames - 1}, 코드가 있는 프레임 {frames_with}개, 코드 {ncodes}개 (중심 좌표가 있는 것 {nctr}개) | 프레임별 목록이 다른 프레임 {bad}개 → {"통과" if bad == 0 else "실패"}')
    sys.exit(0 if bad == 0 else 1)

# ---- r3
assert args.cache
SHELF_SKIP = None
yolo = {}  # k → {텍스트: (박스 중심 x, y, 폴리곤 중심 x, y)}
for line in open(Path(args.cache) / 'frames.jsonl'):
    r = json.loads(line)
    if r['k'] % args.step:
        continue
    d = {}
    for b in r['boxes']:
        if 'v' not in b:
            continue
        x1, y1, x2, y2 = b['b']
        own = {}
        for v in b['v'].values():
            for t, _, pl in v['r']:
                px, py = sum(pl[0::2]) / 4, sum(pl[1::2]) / 4
                if x1 - OWN_TOL <= px <= x2 + OWN_TOL and y1 - OWN_TOL <= py <= y2 + OWN_TOL:
                    own[t] = (px, py)
        if len(own) == 1:
            t, (px, py) = next(iter(own.items()))
            d[t] = ((x1 + x2) / 2, (y1 + y2) / 2, px, py)
    yolo[r['k']] = d
res = {'띠(타일)': defaultdict(list), 'ROI': defaultdict(list)}
cap = cv2.VideoCapture(VIDEO)
for k in range(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1):
    ok, f = cap.read()
    if not ok:
        break
    if k % args.step:
        continue
    gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    stages = {'띠(타일)': new._run(new._tiles(gray))}
    boxes = new._rois_cpu(gray)
    stages['ROI'] = new._run([(gray[y1:y2, x1:x2], o, new.rchains, x1, y1) for x1, y1, x2, y2, o in boxes])
    for name, found in stages.items():
        for (fmt, t), ctr in found.items():
            if ctr is None or t not in yolo.get(k, {}):
                continue
            bx, by, px, py = yolo[k][t]
            res[name]['dx'].append(ctr[0] - bx); res[name]['dy'].append(ctr[1] - by); res[name]['dxp'].append(ctr[0] - px)
    if k % 600 == 0:
        print(f'  frame {k}  띠 {len(res["띠(타일)"]["dx"])}쌍  ROI {len(res["ROI"]["dx"])}쌍', flush=True)
allok = True
for name, d in res.items():
    if not d['dx']:
        print(f'R3 {name}: 비교할 쌍이 없음 → 실패'); allok = False; continue
    ax, ay, axp = np.abs(d['dx']), np.abs(d['dy']), np.abs(d['dxp'])
    ok_ = np.median(ax) <= 10 and np.percentile(ax, 95) <= 30
    allok &= bool(ok_)
    print(f'R3 {name}: {len(ax)}쌍 | nd 중심 x - YOLO 박스 중심 x: |차이| 중앙값 {np.median(ax):.1f}px, 95백분위 {np.percentile(ax, 95):.1f}px, 최대 {ax.max():.0f}px, 부호 있는 중앙값 {np.median(d["dx"]):+.1f}px '
          f'| y |차이| 중앙값 {np.median(ay):.1f}px | (참고) 폴리곤 중심 대비 x |차이| 중앙값 {np.median(axp):.1f}px → {"통과" if ok_ else "실패"}')
print('R3 전체:', '통과' if allok else '실패')
sys.exit(0 if allok else 1)
