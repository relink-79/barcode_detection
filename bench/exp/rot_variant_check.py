"""E5 소각도 회전 변형 점검: 기존 7변형이 못 읽는 책(A-4 의 0395095/0390028/0395348)이 4배 확대 + 약간 회전(-4~-12도)에서만 읽힌다는 것을 확인했다.
이 변형을 영상 전체의 모든 YOLO 박스에 적용해 (1) 기존 결과에 더해 정답책이 몇 권 늘고 (2) 목록 밖 7자리 코드(오탐 후보)가 생기는지 (3) 박스당 시간이 얼마인지 잰다.
기존 결과는 E0 캐시(dump_cache.py)의 7변형 해독을 그대로 쓰고, 새 변형만 영상에서 다시 자른 박스에 적용한다(YOLO 는 다시 돌리지 않음, 박스 여백 20px 은 캐시와 같음).
'자기 코드' 판정과 가장자리 제외(10px)는 order_eval.py·shelf_assign.py 와 같다.
사용: venv-lab/bin/python exp/rot_variant_check.py --cache results/slot_cache/<video> --angles -8,8 [--out results/slot_live/rot_variant_check.json]
"""
import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import zxingcpp
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--cache', required=True)
ap.add_argument('--angles', default='-8,8', help='쉼표로 구분한 회전 각도(도). 각 각도를 따로 집계')
ap.add_argument('--margin', type=int, default=20)
ap.add_argument('--out', default='')
args = ap.parse_args()
ANG = [float(a) for a in args.angles.split(',')]
meta = json.load(open(Path(args.cache) / 'meta.json'))
GT = json.load(open(HERE / 'gt_books.json'))['gt']
BOOK, SHELF = re.compile(r'\d{7}'), re.compile(r'[0-9]+F(?:-[A-Z0-9]+){2,}', re.I)
cat = {str(r[1]).strip() for r in load_workbook(HERE.parent.parent / 'barcode-reader/csv/4층 책 리스트.xlsx', read_only=True, data_only=True).worksheets[0].iter_rows(min_row=2, values_only=True) if r[1]}
OWN_TOL, EDGE = 5, 10
LA = zxingcpp.Binarizer.LocalAverage
FMT = zxingcpp.BarcodeFormat.LinearCodes
base_own = set()                       # 기존 7변형이 자기 코드로 읽은 코드
new_own = {a: defaultdict(int) for a in ANG}  # 각도별: 코드 → 읽은 박스 수
ms = {a: 0.0 for a in ANG}
nbox = 0
cap = cv2.VideoCapture(meta['video'])
t0 = time.time()
for line in open(Path(args.cache) / 'frames.jsonl'):
    r = json.loads(line)
    ok, frame = cap.read()
    if not ok:
        break
    gray = None
    for b in r['boxes']:
        if 'v' not in b:
            continue
        x1, y1, x2, y2 = b['b']
        edge = x1 < EDGE or x2 > 1920 - EDGE
        own = set()
        for v in b['v'].values():
            for t, _, pl in v['r']:
                px, py = sum(pl[0::2]) / 4, sum(pl[1::2]) / 4
                if x1 - OWN_TOL <= px <= x2 + OWN_TOL and y1 - OWN_TOL <= py <= y2 + OWN_TOL:
                    own.add(t)
        if len(own) == 1 and not edge:
            base_own.add(next(iter(own)))
        if edge:
            continue
        nbox += 1
        if gray is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        m = args.margin
        cx1, cy1 = max(0, int(x1) - m), max(0, int(y1) - m)
        crop = gray[cy1:int(y2) + m, cx1:int(x2) + m]
        if crop.size == 0:
            continue
        big = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        h, w = big.shape
        for a in ANG:
            s = time.perf_counter()
            M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
            img = cv2.warpAffine(big, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            res = [c for c in zxingcpp.read_barcodes(np.ascontiguousarray(img), formats=FMT, binarizer=LA, try_rotate=True, try_downscale=True, try_invert=True, return_errors=False)
                   if c.valid and c.text]
            ms[a] += (time.perf_counter() - s) * 1000
            # 자기 코드: 회전된 이미지 좌표의 폴리곤 중심이 박스(회전 전 크기의 크롭) 안에 있는지는 역변환이 필요하므로, 박스 안에서 읽힌 코드가 1개일 때만 센다
            texts = {c.text for c in res}
            if len(texts) == 1:
                new_own[a][next(iter(texts))] += 1
    if r['k'] % 500 == 0:
        print(f'  frame {r["k"]} / {meta["frames_total"]}  {time.time() - t0:.0f}s', flush=True)


def kinds(codes):
    return dict(gt=sorted(c for c in codes if c in GT), unlisted=sorted(c for c in codes if BOOK.fullmatch(c) and c not in cat),
                other=sorted(c for c in codes if not BOOK.fullmatch(c) and not SHELF.fullmatch(c)))


base = kinds(base_own)
print(f'\n박스 {nbox}개 | 기존 7변형: 정답책 {len(base["gt"])}권, 목록 밖 7자리 {len(base["unlisted"])}개 {base["unlisted"]}')
rep = dict(boxes=nbox, base_gt=len(base['gt']), base_unlisted=base['unlisted'], angles={})
allnew = set()
for a in ANG:
    k = kinds(set(new_own[a]))
    gain = sorted(set(k['gt']) - set(base['gt']))
    spurious = sorted((set(k['unlisted']) - set(base['unlisted'])))
    allnew |= set(new_own[a])
    rep['angles'][a] = dict(gt=len(k['gt']), gain=gain, new_unlisted=spurious, other_n=len(k['other']), ms_per_box=ms[a] / max(nbox, 1))
    print(f'각도 {a:+.0f}도: 단독 정답책 {len(k["gt"])}권 | 기존에 없던 정답책 {len(gain)}권 {gain} | 기존에 없던 목록 밖 7자리 {len(spurious)}개 {spurious} | 박스당 {ms[a] / max(nbox, 1):.1f} ms')
k = kinds(allnew | base_own)
print(f'기존 + 모든 각도 합: 정답책 {len(k["gt"])}권 (기존 {len(base["gt"])}권), 목록 밖 7자리 {len(k["unlisted"])}개')
rep['union_gt'] = len(k['gt']); rep['union_unlisted'] = k['unlisted']
if args.out:
    Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
    print('saved', args.out)
