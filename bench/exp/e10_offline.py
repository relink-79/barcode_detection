#!/usr/bin/env python3
"""E10 10c: 영상 전체 오프라인 평가 (한 스레드, 프레임 버림 없음). 계획서 plans/E10_zharkov_roi_20261214.md 5-4절·6절 10c, 12-4절.
  boxes  : 10c-1 박스 품질. Q2(10b)를 통과한 (가중치, 입력 폭)마다 4,337프레임 전체에서 zharkov ROI 의 박스 재현율을 nd9 ROI 와 같은 기준으로 잰다.
           박스 재현율 = 캐시에서 정답 책을 읽은 YOLO 박스 중, 중심이 ROI(MAX_ROIS 로 자른 뒤, 여백 포함) 안에 드는 비율. 가장 높은 조합 하나를 고른다(1%p 안이면 프레임당 ROI 적은 쪽).
  runs   : 10c-2 안 R0, S1, S1u, Z1, Z2, Z2u, R0b(드리프트) 를 NDPipeline 으로 4,337프레임 전체에 돌린다.
  report : results/e10/offline.md (5-4절 관문 (가)~(마))
사용: venv-lab/bin/python exp/e10_offline.py boxes | runs [--z "zw=zharkov_640_0;zin=960;zbk=cpu"] [--only R0,S1] | report
"""
import argparse
import collections
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import nd  # noqa: E402
from nd import NDPipeline, parse_spec  # noqa: E402
import recall  # noqa: E402

VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
CACHE = ROOT / 'results/slot_cache/camera-20261126-204150-617198/frames.jsonl'
OUT = ROOT / 'results/e10'
NFR = 4337
BASE = 'grid=2x1;ov=15;fmt=code128;hybrid=1;skipcov=1;rm=10'
E8_SPEC = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10'  # e8_mot/e9_off 의 --nd = nd9
RPRE = {'R0': 'up2', 'R0b': 'up2', 'R0c': 'up2', 'S1': 'up2|clahe,up4', 'S1u': 'up2|up4,clahe', 'Z1': 'up2', 'Z2': 'up2|clahe,up4', 'Z2u': 'up2|up4,clahe', 'U1': 'up2', 'U2': 'up2'}
ZPRE = {'U1': 'up2', 'U2': 'up2|up4,clahe'}  # 합집합 안에서 zharkov ROI 를 해독하는 사슬(nd9 ROI 는 RPRE)
ORDER = ['R0', 'S1', 'S1u', 'Z1', 'Z2', 'Z2u', 'R0b']  # 12-4절 순서(R0b = 끝의 R0, 드리프트 확인)
ORDER2 = ['U1', 'U2', 'R0c']  # 12-6절(계획 수정 2): 위가 끝난 뒤 단계 0 을 다시 확인하고 돌린다. R0c = 드리프트 확인
ORDER_ALL = ORDER + ORDER2
ADDED = {'S1u', 'Z2u'}  # 10a 뒤 계획 수정(12-4절)으로 추가된 안
ADDED2 = {'U1', 'U2'}  # 10b 뒤 계획 수정 2(12-6절)로 추가된 안
GROUP_A, GROUP_B = {'S1', 'S1u', 'Z1', 'Z2', 'Z2u'}, {'U1', 'U2'}  # 시간 기준선: A = R0·R0b 의 평균(앞뒤로 끼움), B = R0b·R0c 의 평균
J = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))


def spec_of(v, z=None):
    if v in ZPRE:  # 합집합: nd9 ROI(roi=sobel) + zharkov ROI(zadd=1)
        return f'{BASE};roi=sobel;ck=15x3;zadd=1;{z};rpre={RPRE[v]};zpre={ZPRE[v]}'
    roi = 'roi=sobel;ck=15x3' if v[0] in 'RS' else f'roi=zharkov;{z}'
    return f'{BASE};{roi};rpre={RPRE[v]}'


def gt_boxes():
    """캐시에서 정답 책(301권)을 읽은 YOLO 박스: {k: [(cx, cy, code)]} 와 전체 박스 {k: [b]}"""
    g, allb = {}, {}
    with open(CACHE) as fh:
        for line in fh:
            d = json.loads(line)
            allb[d['k']] = [bx['b'] for bx in d['boxes']]
            for bx in d['boxes']:
                codes = {r[0] for v in bx['v'].values() for r in v['r']} & set(recall.GT)
                if codes:
                    g.setdefault(d['k'], []).append(((bx['b'][0] + bx['b'][2]) / 2, (bx['b'][1] + bx['b'][3]) / 2, sorted(codes)[0]))
    return g, allb


# ---------------------------------------------------------------- 10c-1
def cmd_boxes(a):
    from zharkov import ZharkovROI
    zb = J(OUT / 'zbench.json')
    cands = {}  # (가중치, 입력 폭) → Q2 와 백엔드 일치를 모두 통과한 백엔드 목록
    for key, r in zb['combos'].items():
        name, zin = key.split('@')
        for bk, b in r['backends'].items():
            if b.get('q2_pass') and r['iou'].get(bk, {}).get('pass_', True):
                cands.setdefault((name, int(zin)), []).append((bk, b['total_ms']['p50']))
    if not cands:
        print('Q2 후보 없음: Z1·Z2 는 돌지 않는다(계획서 6절 10b-5)')
        (OUT / 'boxes.json').write_text(json.dumps(dict(cands={}, chosen=None), ensure_ascii=False, indent=1), encoding='utf-8')
        return
    gtb, allb = gt_boxes()
    diag = list(csv.DictReader(open(OUT / 'diag_11.csv', encoding='utf-8')))
    # 박스 계산용 백엔드: 일치를 통과한 것 중 cuda > trt > cpu (결과는 같고 빠르다). 속도 비교와 무관
    bkfor = {k: next((b for b in ('cuda', 'trt', 'cpu') if b in {x[0] for x in v}), v[0][0]) for k, v in cands.items()}
    Z = {k: ZharkovROI(zin=k[1], zbk=bkfor[k], zw=k[0]) for k in cands}
    pipe = NDPipeline(E8_SPEC, 1920, 1080)
    meths = ['nd9'] + [f'{k[0]}@{k[1]}' for k in cands]
    cov = {m: [0, 0] for m in meths}  # [덮은 GT 박스, 전체 GT 박스]
    nroi = {m: [] for m in meths}
    book_cov = {m: {} for m in meths}  # 11권: (book, k) → 덮임
    dk = {(r['book'], int(r['k'])): r for r in diag}
    cache_boxes = {}
    with open(CACHE) as fh:
        for line in fh:
            d = json.loads(line)
            if any(int(r['k']) == d['k'] for r in diag):
                cache_boxes[d['k']] = d['boxes']
    cap = cv2.VideoCapture(VIDEO)
    t0 = time.time()
    for k in range(NFR):
        ok, f = cap.read()
        assert ok
        rois = {'nd9': pipe._rois_cpu(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))}
        for kk, z in Z.items():
            rois[f'{kk[0]}@{kk[1]}'] = z(f)
        for m, rs in rois.items():
            nroi[m].append(len(rs))
            for cx, cy, code in gtb.get(k, []):
                cov[m][1] += 1
                cov[m][0] += any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in rs)
        for (book, kk2), r in dk.items():
            if kk2 == k:
                b = cache_boxes[k][int(r['box'])]['b']
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                for m, rs in rois.items():
                    book_cov[m][(book, k)] = any(x[0] <= cx <= x[2] and x[1] <= cy <= x[3] for x in rs)
        if k % 500 == 0:
            print(f'k={k} {time.time() - t0:.0f}s', flush=True)
    res = dict(cands={f'{k[0]}@{k[1]}': v for k, v in cands.items()}, bk_used={f'{k[0]}@{k[1]}': v for k, v in bkfor.items()}, methods={})
    for m in meths:
        n = np.array(nroi[m])
        bc = {}
        for (book, k), v in book_cov[m].items():
            bc.setdefault(book, []).append(v)
        res['methods'][m] = dict(recall=cov[m][0] / cov[m][1], covered=cov[m][0], total=cov[m][1], rois_mean=float(n.mean()), rois_p95=float(np.percentile(n, 95)),
                                 pct_at_max=float(100 * (n >= nd.MAX_ROIS).mean()), pct_zero=float(100 * (n == 0).mean()), books={b: [sum(v), len(v)] for b, v in bc.items()})
    zm = [m for m in meths if m != 'nd9']
    best = max(res['methods'][m]['recall'] for m in zm)
    near = [m for m in zm if best - res['methods'][m]['recall'] <= 0.01]  # 1%p 안이면 프레임당 ROI 가 적은 쪽
    chosen = min(near, key=lambda m: res['methods'][m]['rois_mean']) if len(near) > 1 else max(zm, key=lambda m: res['methods'][m]['recall'])
    # 같은 조합에서 Q2 를 통과한 백엔드가 여럿이면 cpu(전력 유리, 계획서 11절)를 우선하고, 없으면 한 스레드 P50 이 가장 낮은 것
    bks = dict((b, p) for b, p in cands[(chosen.split('@')[0], int(chosen.split('@')[1]))])
    res['chosen'] = dict(combo=chosen, backend='cpu' if 'cpu' in bks else min(bks, key=bks.get), candidates_near=near)
    (OUT / 'boxes.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(res['chosen'], ensure_ascii=False), flush=True)


# ---------------------------------------------------------------- 10c-2
def cmd_runs(a):
    only = a.only.split(',') if a.only else ORDER
    z = a.z
    if any(v[0] in 'ZU' for v in only) and not z:
        bj = J(OUT / 'boxes.json')
        if not bj.get('chosen'):
            only = [v for v in only if v[0] not in 'ZU']
            print('Z·U 안 제외(Q2 후보 없음)')
        else:
            c = bj['chosen']
            z = f'zin={c["combo"].split("@")[1]};zbk={c["backend"]};zw={c["combo"].split("@")[0]}'
    assert parse_spec(spec_of('R0')) == parse_spec(E8_SPEC), 'R0 설정이 nd9(e8_mot)와 다르다'
    (OUT / 'offline').mkdir(exist_ok=True)
    for v in only:
        fn = OUT / 'offline' / f'{v}.json'
        if fn.exists() and not a.force:
            print(f'건너뜀(이미 있음): {v}')
            continue
        sp = spec_of(v, z)
        print(f'### {v}: {sp}', flush=True)
        pipe = NDPipeline(sp, 1920, 1080)
        cap = cv2.VideoCapture(VIDEO)
        ok, f0 = cap.read()
        for _ in range(3):  # 워밍업(모델·엔진 로딩, 첫 호출 비용은 측정에서 뺀다)
            pipe(f0)
        cap = cv2.VideoCapture(VIDEO)  # 워밍업 뒤 영상을 다시 열어 처음부터 순서대로 읽는다(seek 없음)
        first, ms, nreg, texts = {}, [], [], set()
        z0, o0 = pipe.stats['z_dec'], pipe.stats['z_ovl']  # 합집합 안의 zharkov 박스 수·nd9 박스와 겹친 수(워밍업 제외)
        t0 = time.time()
        for k in range(NFR):
            ok, f = cap.read()
            assert ok
            r0 = pipe.stats['regions']
            t = time.perf_counter()
            out = pipe(f)
            ms.append((time.perf_counter() - t) * 1e3)
            nreg.append(pipe.stats['regions'] - r0)
            for c in out:
                first.setdefault(c['text'], k)
                texts.add(c['text'])
            if k % 1000 == 0:
                print(f'  k={k} {time.time() - t0:.0f}s 평균 {np.mean(ms):.1f} ms', flush=True)
        sc = recall.score(texts)
        shelves = sorted(t for t in texts if recall.SHELF.fullmatch(t))
        res = dict(name=v, spec=sp, tp=sc['tp'], other=sc['other'], false=sc['false'], missed=sc['missed'], texts=sorted(texts), labels=shelves,
                   dec_mean=float(np.mean(ms)), dec_p50=float(np.percentile(ms, 50)), dec_p95=float(np.percentile(ms, 95)), roi_dec_mean=float(np.mean(nreg) - 2),
                   z_dec_mean=(pipe.stats['z_dec'] - z0) / NFR, z_ovl_mean=(pipe.stats['z_ovl'] - o0) / NFR,
                   first_frame=first, elapsed_s=round(time.time() - t0))
        fn.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
        np.save(OUT / 'offline' / f'{v}_frame_ms.npy', np.array(ms, dtype=np.float32))
        print(f'  {v}: 정답 책 {sc["tp"]}/301 목록 밖 {sc["false"]} 라벨 {len(shelves)} dec 평균 {res["dec_mean"]:.1f} P95 {res["dec_p95"]:.1f} ms 해독 ROI/프레임 {res["roi_dec_mean"]:.1f} ({res["elapsed_s"]} 초)', flush=True)
        if v == 'R0':  # 회귀 확인(계획서 6절 10c-2): R0 의 코드 집합이 e8_mot 와 다르면 멈추고 보고한다
            e8 = [set(c['text'] for c in json.load(open(p))) for p in sorted((ROOT / 'results/exp/e8_mot').glob('rep*/codes.json'))]
            same = [set(texts) == s for s in e8]
            print(f'  회귀 확인: R0 코드 집합 = e8_mot {len(e8)}회와 같은가: {same}', flush=True)
            if not all(same):
                print(f'  !!! 회귀 실패: R0 만 {sorted(set(texts) - e8[0])}, e8_mot 만 {sorted(e8[0] - set(texts))}. 멈춘다(계획서 6절)', flush=True)
                sys.exit(6)


# ---------------------------------------------------------------- 보고
def cmd_report(a):
    R = {}
    for v in ORDER_ALL:
        fn = OUT / 'offline' / f'{v}.json'
        if fn.exists():
            R[v] = J(fn)
    allowed = set()
    for p in sorted((ROOT / 'results/exp/nd9_hyb_row2_rm10_w3').glob('rep*/codes.json')):
        allowed |= {c['text'] for c in json.load(open(p)) if isinstance(c, dict)}
    allowed_false = {t for t in allowed if t not in recall.GT and t not in set(recall._GT['catalog_other']) and not recall.SHELF.fullmatch(t)}  # nd9 기존 실행이 읽은 목록 밖 코드
    e8 = [set(c['text'] for c in json.load(open(p))) for p in sorted((ROOT / 'results/exp/e8_mot').glob('rep*/codes.json'))]
    gt_labels = {s.upper() for s in recall._GT['gt_shelves']}  # 서가 라벨 12개
    L = ['# E10 10c: 영상 전체 오프라인 평가', '']
    # 10c-1
    bj = OUT / 'boxes.json'
    if bj.exists():
        B = J(bj)
        L += ['## 10c-1 박스 품질 (Q3)', '',
              '박스 재현율 = 캐시에서 정답 책을 읽은 YOLO 박스 중 중심이 ROI(자른 뒤, 여백 포함) 안에 드는 비율. 프레임 4,337개 전체.', '',
              '| 방법 | 박스 재현율 | 덮은/전체 | ROI/프레임 평균 | P95 | 40개(MAX_ROIS)에 걸린 프레임 % | ROI 0개 프레임 % | 사용 백엔드 |', '|---|---|---|---|---|---|---|---|']
        for m, v in B.get('methods', {}).items():
            L.append(f'| {m} | **{100 * v["recall"]:.2f}%** | {v["covered"]}/{v["total"]} | {v["rois_mean"]:.1f} | {v["rois_p95"]:.0f} | {v["pct_at_max"]:.1f} | {v["pct_zero"]:.1f} | {B["bk_used"].get(m, "cpu(nd9 ROI)")} |')
        L += ['', f'- 10c-2에 쓸 조합(Q3 규칙: 가장 높은 것, 차이 1%p 안이면 ROI 가 적은 쪽): **{B["chosen"]["combo"]}, 백엔드 {B["chosen"]["backend"]}** (1%p 안의 후보: {B["chosen"]["candidates_near"]})' if B.get('chosen') else '- Q2 후보가 없어 Z1·Z2·Z2u 는 돌지 않았다.', '',
              '### 11권(10a)의 프레임에서 ROI 가 YOLO 박스 중심을 덮은 프레임 수', '']
        books = sorted({b for v in B.get('methods', {}).values() for b in v['books']})
        if books:
            ms_ = list(B['methods'])
            L += ['| 책 | ' + ' | '.join(ms_) + ' |', '|---|' + '---|' * len(ms_)]
            for b in books:
                L.append(f'| {b} | ' + ' | '.join(f'{B["methods"][m]["books"][b][0]}/{B["methods"][m]["books"][b][1]}' for m in ms_) + ' |')
        L.append('')
    # 10c-2
    if R:
        def base_of(v):
            """시간 기준선: 그룹 A 는 R0·R0b 의 평균(앞뒤로 끼움), 그룹 B(U 안)는 R0b·R0c 의 평균. 두 값의 차이가 3% 를 넘으면 시간 비교 보류."""
            pair = ('R0', 'R0b') if v in GROUP_A else ('R0b', 'R0c')
            xs = [R[q] for q in pair if q in R]
            ok = len(xs) == 2 and abs(xs[1]['dec_mean'] - xs[0]['dec_mean']) / xs[0]['dec_mean'] <= 0.03
            return (float(np.mean([x['dec_mean'] for x in xs])) if len(xs) == 2 else None), ok, pair

        def drift(p0, p1):
            if p0 in R and p1 in R:
                return f'{p0} → {p1}: {R[p0]["dec_mean"]:.2f} → {R[p1]["dec_mean"]:.2f} ms ({100 * abs(R[p1]["dec_mean"] - R[p0]["dec_mean"]) / R[p0]["dec_mean"]:.1f}%, 3% 초과면 시간 비교 보류)'
            return f'{p1} 가 아직 없다'
        L += ['## 10c-2 안 비교 (영상 전체 4,337프레임, 한 스레드, 프레임 버림 없음)', '',
              '- 회귀: R0 의 코드 집합 = e8_mot 3회의 코드 집합과 같은가: ' + (', '.join(str(set(R["R0"]["texts"]) == s_) for s_ in e8) if 'R0' in R else '-'),
              '- 드리프트(그룹 A: S1·S1u·Z1·Z2·Z2u 의 기준선 = R0·R0b 평균): ' + drift('R0', 'R0b'),
              '- 드리프트(그룹 B: U1·U2 의 기준선 = R0b·R0c 평균): ' + drift('R0b', 'R0c'), '']
        L += ['| 안 | 정답 책 | 놓친 책 수 | 목록 밖 코드 | 서가 라벨 | dec 평균 ms | dec P95 ms | 해독 ROI/프레임 | zharkov 박스/프레임(그중 nd9 박스와 겹침) | 비고 |', '|---|---|---|---|---|---|---|---|---|---|']
        for v in ORDER_ALL:
            if v in R:
                x = R[v]
                zc = f'{x.get("z_dec_mean", 0):.2f} ({x.get("z_ovl_mean", 0):.2f})' if v in ZPRE else '-'
                note = '10a 뒤 계획 수정(12-4절)으로 추가된 안' if v in ADDED else '10b 뒤 계획 수정 2(12-6절)로 추가된 안' if v in ADDED2 else ''
                L.append(f'| {v} | **{x["tp"]}**/301 | {len(x["missed"])} | {x["false"]} | {len(x["labels"])} | {x["dec_mean"]:.1f} | {x["dec_p95"]:.1f} | {x["roi_dec_mean"]:.1f} | {zc} | {note} |')
        L += ['', '### 안마다 실제로 쓴 `--nd` 문자열 (R0 = nd9 `nd9_hyb_row2_rm10_w3` 의 `--nd` 와 같음. 다른 안은 ROI 찾기·사슬 부분만 다름)', '']
        L += [f'- {v}: `{R[v]["spec"]}`' for v in ORDER_ALL if v in R]
        L += ['', '### 5-4절 관문', '', '(가) R0 이 읽은 정답 책을 하나도 잃지 않음 / (나) 목록 밖 코드는 nd9 기존 실행(rep1~3 codes.json 합집합)에 있던 것만 / (다) 서가 라벨 12개 모두 / (라) 정답 책 ≥ R0+1 이고 dec ≤ 기준선 + 5 ms / (마) 정답 책 = R0 이고 dec ≤ 기준선 − 10 ms', '',
              '| 안 | (가) | (나) | (다) | (라) | (마) | 읽은 책 증감(R0 대비) | 판정 |', '|---|---|---|---|---|---|---|---|']
        pass_ra, pass_ma = [], []
        if 'R0' in R:
            base_read = set(R['R0']['texts']) & set(recall.GT)
            for v in ORDER_ALL:
                if v in ('R0', 'R0b', 'R0c') or v not in R:
                    continue
                x = R[v]
                dec0, drift_ok, pair = base_of(v)
                rd = set(x['texts']) & set(recall.GT)
                ga = base_read <= rd
                nb = {t for t in x['texts'] if t not in recall.GT and t not in set(recall._GT['catalog_other']) and not recall.SHELF.fullmatch(t)} <= allowed_false
                dd = len({t.upper() for t in x['labels']} & gt_labels) == len(gt_labels)
                la = len(rd) >= len(base_read) + 1 and (dec0 is not None and drift_ok and x['dec_mean'] <= dec0 + 5)
                ma = len(rd) == len(base_read) and (dec0 is not None and drift_ok and x['dec_mean'] <= dec0 - 10)
                note = '' if drift_ok else f'시간 비교 보류({pair[1]} 없음 또는 드리프트 3% 초과)'
                verdict = '10d 후보(라)' if ga and nb and dd and la else '10d 후보(마)' if ga and nb and dd and ma else ('관문 탈락(시간만)' if ga and nb and dd and len(rd) > len(base_read) else '관문 탈락')
                if ga and nb and dd and la:
                    pass_ra.append((v, len(rd), x['dec_mean']))
                if ga and nb and dd and ma:
                    pass_ma.append((v, x['dec_mean']))
                tag = ' (추가 안)' if v in ADDED else ' (추가 안 2)' if v in ADDED2 else ''
                L.append(f'| {v}{tag} | {"O" if ga else "X"} | {"O" if nb else "X"} | {"O" if dd else "X"} | {"O" if la else "X"} | {"O" if ma else "X"} | {len(rd) - len(base_read):+d} (잃음 {sorted(base_read - rd)}, 얻음 {sorted(rd - base_read)}) | {verdict} {note} |')
        sel = []
        if pass_ra:
            sel.append(max(pass_ra, key=lambda t: (t[1], -t[2]))[0])
        if pass_ma:
            sel.append(min(pass_ma, key=lambda t: t[1])[0])
        L += ['', f'**10d 후보(최대 2개): {sel if sel else "없음"}**'
              + (''.join(f'  (※ {s_} 은 10a 뒤 계획 수정(12-4절)으로 추가된 안)' for s_ in sel if s_ in ADDED))
              + (''.join(f'  (※ {s_} 은 10b 뒤 계획 수정 2(12-6절)로 추가된 안)' for s_ in sel if s_ in ADDED2))]
        # 11권을 안마다 읽었는지(계획서 12-6절 6번)
        dg = list(csv.DictReader(open(OUT / 'diag_11.csv', encoding='utf-8')))
        books11, vd = [], {}
        for r_ in dg:
            if r_['book'] not in books11:
                books11.append(r_['book'])
            vd.setdefault(r_['book'], []).append(r_['cls'])
        vs = [v for v in ORDER_ALL if v in R]
        L += ['', '## nd9 가 놓친 11권을 안마다 읽었나 (O = 영상 전체에서 한 번이라도 읽음)', '', '| 책 | 10a 판정(사전 등록) | ' + ' | '.join(vs) + ' |', '|---|---|' + '---|' * len(vs)]
        for b in books11:
            top = collections.Counter(vd[b]).most_common(1)[0][0]
            L.append(f'| {b} | {top} | ' + ' | '.join('O' if b in R[v]['texts'] else 'X' for v in vs) + ' |')
        L.append(f'| 합계(11권 중) | | ' + ' | '.join(str(sum(b in R[v]['texts'] for b in books11)) for v in vs) + ' |')
    (OUT / 'offline.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('boxes')
    r = sub.add_parser('runs')
    r.add_argument('--z', default='')
    r.add_argument('--only', default='')
    r.add_argument('--force', action='store_true')
    sub.add_parser('report')
    a = ap.parse_args()
    {'boxes': cmd_boxes, 'runs': cmd_runs, 'report': cmd_report}[a.cmd](a)
