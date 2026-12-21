#!/usr/bin/env python3
"""E13 13a-2: YOLO crop 목록, nd9 ROI 기록, 약한 라벨(평가에만 씀), 위치 규칙. E14 도 쓴다. 계획서 plans/E13_gallo_structure_decode_20261216.md

  tracks   E0 캐시 YOLO 박스를 트랙으로 잇고 약한 라벨을 붙인다 -> results/e13/tracks.json
  e5       E5 회전 변형(-8°)을 모든 YOLO 박스에 적용해 기울어진 3권의 라벨 박스를 찾는다 -> results/e13/e5_tilt_reads.json
  rois     B0(nd9 + dsc=0)로 영상 전체를 한 번 돌려 ROI 기록 + 바코드다운 점수 -> results/e13/nd9_rois.jsonl
  montage  무작위 100개 트랙(시드 고정)의 crop 판 -> results/e13/label_check/

**약한 라벨은 평가(위치 확인, 사전 점검 상한)에만 쓴다. 해독 경로, τ, k, 순위 선택에는 쓰지 않는다(계획서 7절).**
규약
- 캐시의 dx, dy = 직전 프레임 대비 화면 내용 이동량(px). 박스는 k-1 에서 k 로 (+dx_k, +dy_k) 옮겨진다(12-16 실측: 같은 책 중심 이동과 dx 의 상관 0.97, 중앙값 오차 1.6 px).
- '자기 읽기' = 읽힌 사각형 중심이 그 YOLO 박스(±5 px) 안에 드는 읽기(rot_variant_check·order_eval·shelf_assign 과 같은 규약).
- 라벨은 트랙 안 자기 읽기 중 7자리 숫자 또는 서가 라벨 문자열이 한 종류뿐일 때만 준다. 두 종류 이상이면 충돌이다.
"""
import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import recall  # noqa: E402

CACHE = ROOT / 'results/slot_cache/camera-20261126-204150-617198/frames.jsonl'
VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
OUT = ROOT / 'results/e13'
BOOK = re.compile(r'\d{7}')
SHELF = recall.SHELF
OWN_TOL = 5
IOU_MIN, MAX_GAP, SHIFT_MAX = 0.3, 3, 3  # 트랙 잇기: IoU >= 0.3, 3프레임까지 끊겨도 잇는다. 박스 없는 프레임은 앞뒤 3프레임 이내 박스를 옮겨 쓴다
C4B = ['0081421', '0343454', '0191833', '0250937', '0250932', '0125775', '0212787']  # 해독 강도 부족 7권 (E10 보충 분류 C4b)
ROT3 = ['0390028', '0395348', '0395095']  # 소각도 회전 3권 (A-4)
TARGET10 = C4B + ROT3
C1 = ['0395094', '0395349', '0248921', '0149088']  # E10 "위치(ROI 없음)" 4권. E13 10-4절: 참고 행
A6 = ['0810195', '0810196', '0810197']  # 영상에 없음
B0_SPEC = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;dsc=0'  # nd9 + dsc=0 (E11 R0S + dsc=0)


def J(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def is_label_text(t):
    return bool(BOOK.fullmatch(t) or recall.SHELF.fullmatch(t))


# ------------------------------------------------------------------ (a) E0 캐시
def load_cache():
    """k -> dict(dx, dy, boxes=[dict(b, crop, reads=[(text, fmt, quad8, variant)])]). 읽기는 7변형 전체(같은 문자열이 변형마다 중복될 수 있음)"""
    fr = {}
    for ln in open(CACHE, encoding='utf-8'):
        d = json.loads(ln)
        boxes = []
        for bx in d['boxes']:
            reads = [(t, f, pl, name) for name, v in bx['v'].items() for t, f, pl in v['r']]
            boxes.append(dict(b=bx['b'], crop=bx['crop'], reads=reads))
        fr[d['k']] = dict(dx=d['dx'], dy=d['dy'], boxes=boxes)
    return fr


def own_reads(box):
    x1, y1, x2, y2 = box['b']
    out = []
    for t, f, pl, name in box['reads']:
        px, py = sum(pl[0::2]) / 4, sum(pl[1::2]) / 4
        if x1 - OWN_TOL <= px <= x2 + OWN_TOL and y1 - OWN_TOL <= py <= y2 + OWN_TOL:
            out.append((t, f, pl, name))
    return out


def _iou(a, b):
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


# ------------------------------------------------------------------ (c) 트랙과 약한 라벨
def build_tracks(fr):
    ks = sorted(fr)
    PX = {ks[0]: 0.0}
    PY = {ks[0]: 0.0}
    for a, b in zip(ks, ks[1:]):
        PX[b], PY[b] = PX[a] + fr[b]['dx'], PY[a] + fr[b]['dy']
    tracks = []
    active = []  # 마지막으로 박스가 있던 프레임이 k - (MAX_GAP + 1) 이내인 트랙
    for k in ks:
        active = [t for t in active if k - t['last_k'] <= MAX_GAP + 1]
        dets = fr[k]['boxes']
        pairs = []
        for ti, t in enumerate(active):
            sx, sy = PX[k] - PX[t['last_k']], PY[k] - PY[t['last_k']]
            pred = [t['last_box'][0] + sx, t['last_box'][1] + sy, t['last_box'][2] + sx, t['last_box'][3] + sy]
            for di, d in enumerate(dets):
                v = _iou(pred, d['b'])
                if v >= IOU_MIN:
                    pairs.append((v, ti, di))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for v, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t = active[ti]
            t['dets'][k] = (dets[di]['b'], di)
            t['last_k'], t['last_box'] = k, dets[di]['b']
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            t = dict(id=len(tracks), dets={k: (d['b'], di)}, last_k=k, last_box=d['b'])
            tracks.append(t)
            active.append(t)
    # 라벨
    for t in tracks:
        cnt = defaultdict(set)  # 문자열 -> 읽힌 프레임 집합
        for k, (b, di) in t['dets'].items():
            for text, f, pl, name in own_reads(fr[k]['boxes'][di]):
                if is_label_text(text):
                    cnt[text].add(k)
        t['reads'] = {s: sorted(v) for s, v in cnt.items()}
        if len(cnt) == 1:
            s = next(iter(cnt))
            t.update(label=s, label_frames=len(cnt[s]), one=len(cnt[s]) == 1, conflict=False, src='cache7')
        elif len(cnt) >= 2:
            t.update(label=None, label_frames=0, one=False, conflict=True, src='cache7')
        else:
            t.update(label=None, label_frames=0, one=False, conflict=False, src=None)
    return tracks, PX, PY


def attach_e5(tracks, e5):
    """E5 회전 변형으로 읽은 기울어진 3권: 라벨이 없는 트랙에만 라벨을 준다. 출처 'E5'. e5 = [(k, box_idx, text)]"""
    by = {}
    for t in tracks:
        for k, (b, di) in t['dets'].items():
            by[(k, di)] = t
    hits = defaultdict(lambda: defaultdict(set))
    for k, di, text in e5:
        t = by.get((k, di))
        if t is not None:
            hits[t['id']][text].add(k)
    n = 0
    for tid, d in hits.items():
        t = tracks[tid]
        if t['label'] is None and not t['conflict'] and len(d) == 1:
            s = next(iter(d))
            t.update(label=s, label_frames=len(d[s]), one=len(d[s]) == 1, src='E5')
            t['reads'] = {s: sorted(d[s])}
            n += 1
        elif t['label'] is None and not t['conflict'] and len(d) > 1:
            t.update(conflict=True, src='E5')
        elif t['label'] is not None and t['label'] not in d and t['src'] == 'cache7':
            pass  # 캐시 라벨이 이미 있으면 E5 는 보지 않는다
    return n


def save_tracks(tracks, path):
    rows = []
    for t in tracks:
        rows.append(dict(id=t['id'], label=t['label'], label_frames=t['label_frames'], one=t['one'], conflict=t['conflict'], src=t['src'], reads=t['reads'],
                         dets=[[k, *[round(float(x), 1) for x in b], di] for k, (b, di) in sorted(t['dets'].items())]))
    Path(path).write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')


def load_tracks(path=None):
    rows = J(path or OUT / 'tracks.json')
    tracks = []
    for r in rows:
        r['dets'] = {d[0]: (d[1:5], d[5]) for d in r['dets']}
        tracks.append(r)
    return tracks


# ------------------------------------------------------------------ (d) 위치 규칙
class LocIndex:
    """프레임 f 에서 트랙의 라벨 박스: 박스가 있으면 그것, 없으면 앞뒤 3프레임 이내 박스를 dx·dy 로 옮긴 박스"""

    def __init__(self, tracks, fr):
        ks = sorted(fr)
        self.PX, self.PY = {ks[0]: 0.0}, {ks[0]: 0.0}
        for a, b in zip(ks, ks[1:]):
            self.PX[b], self.PY[b] = self.PX[a] + fr[b]['dx'], self.PY[a] + fr[b]['dy']
        self.tracks = tracks
        self.idx = defaultdict(list)  # f -> [(tid, box, 'det'|'shift')]
        for t in tracks:
            dk = sorted(t['dets'])
            have = set(dk)
            for k in dk:
                self.idx[k].append((t['id'], t['dets'][k][0], 'det'))
            for k0 in dk:
                for f in range(k0 - SHIFT_MAX, k0 + SHIFT_MAX + 1):
                    if f in have or f not in self.PX:
                        continue
                    # f 에서 가장 가까운 박스 프레임(동률이면 앞)만 쓴다
                    best = min((abs(f - k), k) for k in dk if abs(f - k) <= SHIFT_MAX)[1]
                    if best != k0:
                        continue
                    b = t['dets'][k0][0]
                    sx, sy = self.PX[f] - self.PX[k0], self.PY[f] - self.PY[k0]
                    self.idx[f].append((t['id'], [b[0] + sx, b[1] + sy, b[2] + sx, b[3] + sy], 'shift'))

    def owners(self, f, p):
        return [(tid, b) for tid, b, src in self.idx.get(f, []) if b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]]

    def place(self, f, p, text):
        """-> (판정, 트랙 id 또는 None). 판정 = 맞음 | 다름 | 확인 불가(없음) | 확인 불가(복수) | 확인 불가(충돌) | 확인 불가(라벨 없음)"""
        ow = self.owners(f, p)
        if not ow:
            return '확인 불가(없음)', None
        if len(ow) > 1:
            return '확인 불가(복수)', None
        t = self.tracks[ow[0][0]]
        if t['conflict']:
            return '확인 불가(충돌)', t['id']
        if t['label'] is None:
            return '확인 불가(라벨 없음)', t['id']
        return ('맞음' if t['label'] == text else '다름'), t['id']

    def covers(self, f, roi, label_text):
        """ROI(x1,y1,x2,y2)가 라벨이 label_text 인 책을 '덮는가': 그 책 라벨 박스의 중심이 ROI 안"""
        for tid, b, src in self.idx.get(f, []):
            if self.tracks[tid]['label'] == label_text:
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                if roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]:
                    return True
        return False

    def same_spot(self, f, p, q):
        """G1c: 두 중심이 같은 트랙에 속하거나, 둘 다 트랙이 없으면 dx·dy 로 옮긴 두 중심 거리가 25 px 이하(f 프레임 기준 p, q 가 이미 같은 프레임 좌표)"""
        a, b = {t for t, _ in self.owners(f, p)}, {t for t, _ in self.owners(f, q)}
        if a or b:
            return bool(a & b)
        return float(np.hypot(p[0] - q[0], p[1] - q[1])) <= 25.0


# ------------------------------------------------------------------ 바코드다운 점수 (13d 순위, 13a-3 사전 점검)
def bar_score(g):
    """ROI 그레이 crop 안 Sobel 기울기의 방향 치우침 = 한쪽 방향 에너지 ÷ 전체 = max(Σ|gx|, Σ|gy|) / (Σ|gx| + Σ|gy|). 정답과 이전 결과는 쓰지 않는다. 0.5(치우침 없음)~1"""
    gx = cv2.Sobel(g, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_16S, 0, 1, ksize=3)
    sx, sy = float(np.abs(gx).sum()), float(np.abs(gy).sum())
    return max(sx, sy) / (sx + sy + 1e-9)


# ------------------------------------------------------------------ (b) nd9 ROI 기록
def cmd_rois(a):
    from nd import NDPipeline

    class Rec(NDPipeline):
        def __init__(self, *aa, **kk):
            super().__init__(*aa, **kk)
            self._kind, self.cur = None, None

        def _run(self, regions, kind=None):
            self._kind = kind
            return super()._run(regions, kind)

        def _decode_region(self, item):
            res = super()._decode_region(item)
            g0, orient, chains, ox, oy = item
            if self._kind == 1:
                self.cur['rois'].append([int(ox), int(oy), int(ox + g0.shape[1]), int(oy + g0.shape[0]), -1 if orient is None else int(orient), round(bar_score(g0), 4),
                                         [[t, None if c is None else round(c[0], 1), None if c is None else round(c[1], 1)] for (f, t), c in res.items()]])
            else:
                self.cur['tiles'] += [[t, None if c is None else round(c[0], 1), None if c is None else round(c[1], 1)] for (f, t), c in res.items()]
            return res

    pipe = Rec(B0_SPEC, 1920, 1080)
    assert pipe.hybrid and not pipe.fpar and not pipe.prof and pipe.par <= 1 and pipe.rotmode == 'try'
    cap = cv2.VideoCapture(VIDEO)
    OUT.mkdir(parents=True, exist_ok=True)
    texts, t0 = set(), time.time()
    with open(OUT / 'nd9_rois.jsonl', 'w', encoding='utf-8') as fh:
        for k in range(4337):
            ok, f = cap.read()
            assert ok, k
            pipe.cur = dict(k=k, tiles=[], rois=[])
            pipe(f)
            for t in [x[0] for x in pipe.cur['tiles']] + [y[0] for r in pipe.cur['rois'] for y in r[6]]:
                texts.add(t)
            fh.write(json.dumps(pipe.cur, ensure_ascii=False) + '\n')
            if k % 1000 == 0:
                print(f'  k={k} {time.time() - t0:.0f}s', flush=True)
    r0 = J(ROOT / 'results/e12/offline/R0.json')
    same = texts == set(r0['texts'])
    print(f'ROI 기록 끝: 읽은 문자열 {len(texts)}개, E12 R0 과 같음 {same} ({len(r0["texts"])}개), {time.time() - t0:.0f}s')
    if not same:
        print('  차이:', sorted(texts ^ set(r0['texts']))[:20])
        sys.exit(6)


# ------------------------------------------------------------------ E5 회전 변형
def cmd_e5(a):
    import zxingcpp
    fr = load_cache()
    LA, FMT = zxingcpp.Binarizer.LocalAverage, zxingcpp.BarcodeFormat.LinearCodes
    cap = cv2.VideoCapture(VIDEO)
    hits, n, t0 = [], 0, time.time()
    for k in sorted(fr):
        ok, frame = cap.read()
        assert ok
        gray = None
        for di, bx in enumerate(fr[k]['boxes']):
            x1, y1, x2, y2 = bx['b']
            if x1 < 10 or x2 > 1920 - 10:  # 가장자리 제외(E5 와 같음)
                continue
            if gray is None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            m = 20
            crop = gray[max(0, int(y1) - m):int(y2) + m, max(0, int(x1) - m):int(x2) + m]
            if crop.size == 0:
                continue
            n += 1
            big = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
            h, w = big.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), -8.0, 1.0)  # E5: -8°가 기울어진 3권을 읽는 각도
            img = cv2.warpAffine(big, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            res = {c.text for c in zxingcpp.read_barcodes(np.ascontiguousarray(img), formats=FMT, binarizer=LA, try_rotate=True, try_downscale=True, try_invert=True, return_errors=False)
                   if c.valid and c.text}
            if len(res) == 1:  # E5 와 같은 규약: 박스에서 읽힌 코드가 하나일 때만
                s = next(iter(res))
                if s in ROT3:
                    hits.append([k, di, s])
        if k % 1000 == 0:
            print(f'  k={k} {time.time() - t0:.0f}s', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'e5_tilt_reads.json').write_text(json.dumps(dict(boxes=n, hits=hits), ensure_ascii=False), encoding='utf-8')
    c = Counter(h[2] for h in hits)
    print(f'E5 변형 {n}박스, 기울어진 3권 읽기 {len(hits)}회: {dict(c)}, {time.time() - t0:.0f}s')


def cmd_tracks(a):
    fr = load_cache()
    tracks, PX, PY = build_tracks(fr)
    e5p = OUT / 'e5_tilt_reads.json'
    n5 = attach_e5(tracks, [tuple(h) for h in J(e5p)['hits']]) if e5p.exists() else 0
    OUT.mkdir(parents=True, exist_ok=True)
    save_tracks(tracks, OUT / 'tracks.json')
    lab = [t for t in tracks if t['label']]
    print(f'박스 {sum(len(f["boxes"]) for f in fr.values())}개 -> 트랙 {len(tracks)}개 (E5 라벨 {n5}개 붙임)')
    print(f'  라벨 있음 {len(lab)} (1회 라벨 {sum(t["one"] for t in lab)}), 충돌 {sum(t["conflict"] for t in tracks)}, 라벨 없음 {sum(1 for t in tracks if t["label"] is None and not t["conflict"])}')
    print(f'  라벨 종류: 책 7자리 {sum(1 for t in lab if BOOK.fullmatch(t["label"]))}, 서가 라벨 {sum(1 for t in lab if not BOOK.fullmatch(t["label"]))}')
    for name, bks in (('목표 10권', TARGET10), ('C1 4권', C1), ('A-6 3권', A6)):
        for b in bks:
            ts = [t for t in tracks if t['label'] == b]
            print(f'  {name} {b}: 트랙 {len(ts)}개, 박스 프레임 {sum(len(t["dets"]) for t in ts)}개, 라벨 근거 프레임 {sum(t["label_frames"] for t in ts)}개 {[t["src"] for t in ts]}')


def cmd_montage(a):
    tracks = load_tracks()
    lab = [t for t in tracks if t['label'] and BOOK.fullmatch(t['label'])]
    rng = np.random.default_rng(20261216)  # 시드 고정
    pick = [lab[i] for i in sorted(rng.choice(len(lab), size=100, replace=False))]
    od = OUT / 'label_check'
    od.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO)
    rows = []
    for t in pick:
        ks = sorted(t['dets'])
        rd = sorted(t['reads'][t['label']])
        k = rd[len(rd) // 2]  # 라벨을 읽은 프레임 중 가운데
        b = t['dets'][k][0]
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, f = cap.read()
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        crop = f[max(0, y1 - 6):y2 + 6, max(0, x1 - 6):x2 + 6]
        rows.append((t, k, crop))
    # 20장씩 5장의 판. 각 crop 은 높이 230 으로 맞춘다(가로 비율 유지), 아래에 번호와 라벨을 적는다
    for pi in range(5):
        tiles = []
        for t, k, crop in rows[pi * 20:(pi + 1) * 20]:
            h = 230
            w = max(60, int(crop.shape[1] * h / max(crop.shape[0], 1)))
            im = cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC)
            canvas = np.full((h + 34, 128, 3), 255, np.uint8)
            im = im[:, :128] if im.shape[1] >= 128 else cv2.copyMakeBorder(im, 0, 0, 0, 128 - im.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
            canvas[:h] = im
            cv2.putText(canvas, f'#{rows.index((t, k, crop)):02d} {t["label"]}', (2, h + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1, cv2.LINE_AA)
            cv2.putText(canvas, f'k{k} n{t["label_frames"]}{" 1x" if t["one"] else ""}', (2, h + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
            tiles.append(canvas)
        row1, row2 = np.hstack(tiles[:10]), np.hstack(tiles[10:])
        cv2.imwrite(str(od / f'montage_{pi + 1}.png'), np.vstack([row1, row2]))
    (od / 'picked.json').write_text(json.dumps([[t['id'], t['label'], k, t['label_frames'], t['one']] for t, k, _ in rows], ensure_ascii=False), encoding='utf-8')
    print('판 5장 저장:', od)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['tracks', 'e5', 'rois', 'montage'])
    a = ap.parse_args()
    {'tracks': cmd_tracks, 'e5': cmd_e5, 'rois': cmd_rois, 'montage': cmd_montage}[a.cmd](a)
