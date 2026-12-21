#!/usr/bin/env python3
"""E10 10a: nd9(nd9_hyb_row2_rm10_w3)가 매번 놓치는 원인 미상의 11권의 원인 진단 (오프라인, 시간 측정 없음).
계획서 plans/E10_zharkov_roi_20261214.md 3절(원인 분류)·6절(10a)대로다. 기존 코드는 고치지 않는다(nd.MAX_ROIS 를 이 프로세스 안에서만 잠시 바꾼다).

대상: 11권(E0 캐시가 읽은 프레임마다) + 대조군 A-4 기울어진 3권(k 1380~1386 의 프레임).
프레임마다 한 스레드에서 nd9 단계를 따로 돌린다.
  타일 해독 → ROI 후보 전체(MAX_ROIS 로 자르기 전) → 자른 뒤 → skipcov 뒤 → ROI 해독
  해독 시험: (i) 덮는 nd9 ROI + up2, (ii) 캐시 YOLO crop + up2, (iii) YOLO crop + clahe,up4, (iv) 덮는 nd9 ROI + clahe,up4
분류(책의 프레임 하나마다): C0 오프라인 nd9 가 읽음 / C1 후보 없음 / C2 MAX_ROIS 에서 잘림 / C3 skipcov 로 건너뜀 /
  C4a ROI 를 해독했지만 못 읽음, YOLO crop+up2 는 읽음 / C4b crop+up2 도 못 읽고 crop+clahe,up4 는 읽음 / C5 어느 것으로도 못 읽음.
사용: venv-lab/bin/python exp/e10_diag.py   (결과: results/e10/diag_11.{csv,md})
"""
import collections
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import nd  # noqa: E402
from nd import NDPipeline  # noqa: E402

VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
CACHE = ROOT / 'results/slot_cache/camera-20261126-204150-617198/frames.jsonl'
OUT = ROOT / 'results/e10'
SPEC = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10'  # = e8_mot/e9_off 의 --nd (nd9)
MAXR = nd.MAX_ROIS
BOOKS = {'0081421': 'B-1', '0125775': 'B-1', '0191833': 'B-1', '0212787': 'B-1', '0248921': 'B-1', '0250932': 'B-1', '0250937': 'B-1',
         '0343454': 'B-1', '0149088': 'B-2', '0395094': 'A-4', '0395349': 'A-4'}
CTRL = ['0390028', '0395095', '0395348']  # A-4 기울어진 3권(대조군)
CTRL_FRAMES = range(1380, 1387)
UP2, C4 = [['up2']], [['clahe', 'up4']]
UP4C = [['up4', 'clahe']]  # 보충(12-4절): 캐시 clahe_4x 와 같은 순서(4배 확대 뒤 CLAHE). 기록용이며 3절 분류와 12-2절 판정은 바꾸지 않는다


def load_targets():
    """캐시에서 (프레임 k → 대상 책 → 그 책을 읽은 박스 중 변형 수가 가장 많은 박스)와 대조군 프레임의 모든 박스, 프레임별 sharp 를 모은다."""
    targets, sharp = {}, {}
    with open(CACHE) as fh:
        for line in fh:
            d = json.loads(line)
            k = d['k']
            rec = {}
            for j, bx in enumerate(d['boxes']):
                cnt = collections.Counter(r[0] for v in bx['v'].values() for r in v['r'])
                for code in BOOKS:
                    if cnt.get(code):
                        if code not in rec or cnt[code] > rec[code][1]:
                            rec[code] = (j, cnt[code], bx['b'], bx['crop'])
            ctrl_boxes = d['boxes'] if k in CTRL_FRAMES else None
            if rec or ctrl_boxes is not None:
                targets[k] = dict(books=rec, ctrl=ctrl_boxes)
                sharp[k] = d['sharp']
    return targets, sharp


def dec(pipe, gray, box, chains):
    """gray 의 box(x1,y1,x2,y2) 를 chains 로 해독 → 읽은 텍스트 집합."""
    x1, y1, x2, y2 = (int(v) for v in box[:4])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(gray.shape[1], x2), min(gray.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return set()
    res = pipe._decode_region((gray[y1:y2, x1:x2], None, chains, x1, y1))
    return {t for (_, t) in res}


def stages(pipe, gray):
    """nd9 의 __call__ 단계(hybrid)를 따로 돌린다. 계산 순서와 값은 NDPipeline.__call__ 과 같다."""
    tiles_found = pipe._run(pipe._tiles(gray), 0)
    nd.MAX_ROIS = 10 ** 6  # 자르기 전 후보 전체(정렬은 같아서 앞 40개 = 실제 사용되는 ROI)
    allb = pipe._rois_cpu(gray)
    nd.MAX_ROIS = MAXR
    cut = allb[:MAXR]
    ctrs = [v for v in tiles_found.values() if v]
    kept = [b for b in cut if not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for cx, cy in ctrs)]
    roi_found = pipe._run([(gray[y1:y2, x1:x2], o, pipe.rchains, x1, y1) for x1, y1, x2, y2, o in kept], 1)
    found = dict(tiles_found)
    found.update(roi_found)
    return dict(tiles={t for (_, t) in tiles_found}, rois_read={t for (_, t) in roi_found}, texts={t for (_, t) in found}, allb=allb, cut=cut, kept=kept)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    targets, sharp = load_targets()
    ks = sorted(targets)
    print(f'대상 프레임 {len(ks)}개 (k {ks[0]}~{ks[-1]})', flush=True)
    pipe = NDPipeline(SPEC, 1920, 1080)
    cap = cv2.VideoCapture(VIDEO)
    rows, ctrl_rows, sharp_chk, recon_bad = [], [], [], []
    k = -1
    for kt in ks:
        while k < kt:  # 영상을 처음부터 순서대로 읽는다(seek 없음)
            ok = cap.grab()
            k += 1
            if not ok:
                raise SystemExit(f'영상이 k={k} 에서 끝남')
        ok, frame = cap.retrieve()
        assert ok
        if len(sharp_chk) < 12:  # 캐시의 sharp 와 같은지(같은 프레임인지) 확인
            g = cv2.cvtColor(cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
            sharp_chk.append((kt, round(float(cv2.Laplacian(g, cv2.CV_32F).var()), 1), sharp[kt]))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        S = stages(pipe, gray)
        live = {c['text'] for c in pipe(frame)}  # 실제 __call__ 결과와 단계별 재구성이 같은지(결정성) 확인
        recon_ok = live == S['texts']
        if not recon_ok:
            recon_bad.append((kt, sorted(live ^ S['texts'])))
        T = targets[kt]
        for code, (j, nvar, b, crop) in T['books'].items():
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            inb = lambda r: r[0] <= cx <= r[2] and r[1] <= cy <= r[3]
            cov_all, cov_cut, cov_kept = [r for r in S['allb'] if inb(r)], [r for r in S['cut'] if inb(r)], [r for r in S['kept'] if inb(r)]
            t_i = None if not cov_cut else any(code in dec(pipe, gray, r, UP2) for r in cov_cut)
            t_iv = None if not cov_cut else any(code in dec(pipe, gray, r, C4) for r in cov_cut)
            t_ii = code in dec(pipe, gray, crop, UP2)
            t_iii = code in dec(pipe, gray, crop, C4)
            # 보충(12-4절): (v) YOLO crop + up4,clahe, (vi) 덮는 nd9 ROI + up4,clahe, YOLO 박스가 후보 ROI(자르기 전 전체)에 덮이는 최대 비율
            t_v = code in dec(pipe, gray, crop, UP4C)
            t_vi = None if not cov_cut else any(code in dec(pipe, gray, r, UP4C) for r in cov_cut)
            area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
            max_cov = max([max(0.0, min(b[2], r[2]) - max(b[0], r[0])) * max(0.0, min(b[3], r[3]) - max(b[1], r[1])) / area_b for r in S['allb']] or [0.0])
            if code in S['texts']:
                cls = 'C0'
            elif not cov_all:
                cls = 'C1'
            elif not cov_cut:
                cls = 'C2'
            elif not cov_kept:
                cls = 'C3'
            elif t_ii:
                cls = 'C4a'
            elif t_iii:
                cls = 'C4b'
            else:
                cls = 'C5'
            cls_sup = cls if cls in ('C0', 'C1', 'C2', 'C3', 'C4a') else ('C4b' if t_v else 'C5')  # 보충 분류: C4b 판단만 t_iii 대신 t_v
            rows.append(dict(book=code, shelf=BOOKS[code], k=kt, box=j, cache_variants=nvar, cls=cls, cls_sup=cls_sup, n_cand_all=len(S['allb']), n_cut=len(S['cut']),
                             n_kept=len(S['kept']), cov_all=len(cov_all), cov_cut=len(cov_cut), cov_kept=len(cov_kept),
                             nd9_read=code in S['texts'], t_i_roi_up2=t_i, t_ii_crop_up2=t_ii, t_iii_crop_clahe_up4=t_iii, t_iv_roi_clahe_up4=t_iv,
                             t_v_crop_up4_clahe=t_v, t_vi_roi_up4_clahe=t_vi, max_cov=round(max_cov, 3), recon_ok=recon_ok))
        if T['ctrl'] is not None:
            for code in CTRL:
                ii = iii = False
                for bx in T['ctrl']:
                    ii |= code in dec(pipe, gray, bx['crop'], UP2)
                    iii |= code in dec(pipe, gray, bx['crop'], C4)
                ctrl_rows.append(dict(book=code, k=kt, n_yolo_boxes=len(T['ctrl']), nd9_read=code in S['texts'], any_crop_up2=ii, any_crop_clahe_up4=iii))
        print(f'k={kt} 책 {len(T["books"])}권 cand={len(S["allb"])} cut={len(S["cut"])} kept={len(S["kept"])} recon_ok={recon_ok}', flush=True)
    write(rows, ctrl_rows, sharp_chk, recon_bad)


def write(rows, ctrl_rows, sharp_chk, recon_bad):
    with open(OUT / 'diag_11.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / 'diag_ctrl.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(ctrl_rows[0]))
        w.writeheader()
        w.writerows(ctrl_rows)
    by = collections.defaultdict(list)
    for r in rows:
        by[r['book']].append(r)
    L = ['# E10 10a: nd9가 놓친 11권의 원인 진단 (오프라인, 시간 측정 아님)', '',
         f'- 설정: `{SPEC}` (nd9, 계획서 4절). 프레임 {len({r["k"] for r in rows})}개를 영상 처음부터 순서대로 읽어 한 스레드로 돌렸다.',
         f'- 프레임 확인: 캐시 `sharp`와 다시 계산한 값(앞 {len(sharp_chk)}프레임)이 모두 같다: {all(abs(a - b) < 0.11 for _, a, b in sharp_chk)}. 예: {sharp_chk[:3]}',
         f'- 단계별 재구성과 `pipe(frame)` 결과가 같지 않은 프레임: {len(recon_bad)}개 {recon_bad[:5]}', '',
         '## 책별 판정 (그 책을 캐시가 읽은 프레임마다 분류, 가장 많이 나온 분류)', '',
         '| 책 | 서가 | 프레임 수 | 판정 | 분류별 프레임 수 | ROI+up2 | crop+up2 | crop+clahe,up4 | ROI+clahe,up4 | 평균 후보/잘린 뒤/skipcov 뒤 | (보충) crop+up4,clahe | (보충) ROI+up4,clahe |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|']
    verdict = {}
    for code, rs in by.items():
        cnt = collections.Counter(r['cls'] for r in rs)
        top = max(cnt.values())
        v = '/'.join(sorted(c for c, n in cnt.items() if n == top))
        verdict[code] = v
        f = lambda key: f'{sum(1 for r in rs if r[key])}/{sum(1 for r in rs if r[key] is not None)}'
        L.append(f'| {code} | {rs[0]["shelf"]} | {len(rs)} | **{v}** | {dict(sorted(cnt.items()))} | {f("t_i_roi_up2")} | {f("t_ii_crop_up2")} | {f("t_iii_crop_clahe_up4")} | '
                 f'{f("t_iv_roi_clahe_up4")} | {np.mean([r["n_cand_all"] for r in rs]):.1f}/{np.mean([r["n_cut"] for r in rs]):.1f}/{np.mean([r["n_kept"] for r in rs]):.1f} | '
                 f'{f("t_v_crop_up4_clahe")} | {f("t_vi_roi_up4_clahe")} |')
    pos = [c for c, v in verdict.items() if any(x in ('C1', 'C2', 'C3') for x in v.split('/'))]
    c4b = [c for c, v in verdict.items() if 'C4b' in v.split('/')]
    c0 = [c for c, v in verdict.items() if 'C0' in v.split('/')]
    any_c0 = sorted({r['book'] for r in rows if r['cls'] == 'C0'})
    L += ['', '## Q1 규칙 적용 (계획서 3절)', '',
          f'- 위치 원인(C1+C2+C3) 책 {len(pos)}권 {pos}: ' + ('3권 이상이므로 "zharkov로 되찾을 여지가 있다"' if len(pos) >= 3 else '3권 미만'),
          f'- 해독 강도(C4b) 책 {len(c4b)}권 {c4b}: ' + ('6권 이상이므로 "주된 원인은 해독 강도"' if len(c4b) >= 6 else '6권 미만'),
          f'- C0(오프라인에서는 nd9가 읽음)가 한 번이라도 나온 책: {any_c0 or "없음"} (판정이 C0인 책 {c0 or "없음"})',
          f'- 분류 전체 분포(책별 판정): {dict(collections.Counter(verdict.values()))}', '']
    # ---- 보충 (계획서 12-4절): 판정 규칙·위 판정은 그대로, 별도 열로만 기록 ----
    sverd = {}
    L += ['## 보충 분류 (계획서 12-4절: C4b 판단만 `clahe,up4` 대신 `up4,clahe` = 캐시 clahe_4x 와 같은 순서로 다시 센 것. 위 판정을 바꾸지 않는다)', '',
          '| 책 | 서가 | 판정(위, 사전 등록) | 보충 판정 | 보충 분류별 프레임 수 |', '|---|---|---|---|---|']
    for code, rs in by.items():
        cnt = collections.Counter(r['cls_sup'] for r in rs)
        top = max(cnt.values())
        sverd[code] = '/'.join(sorted(c for c, n in cnt.items() if n == top))
        L.append(f'| {code} | {rs[0]["shelf"]} | {verdict[code]} | **{sverd[code]}** | {dict(sorted(cnt.items()))} |')
    L += ['', f'- 보충 판정 분포: {dict(collections.Counter(sverd.values()))} (프레임 단위: {dict(collections.Counter(r["cls_sup"] for r in rows))})',
          f'- 보충 기준 C4b 책 {len([c for c, v in sverd.items() if "C4b" in v.split("/")])}권. 사전 등록 기준(위)은 {len(c4b)}권이다.', '']
    c1r = [r for r in rows if r['cls'] == 'C1']
    mc = np.array([float(r['max_cov']) for r in c1r]) if c1r else np.array([0.0])
    L += ['## C1 프레임에서 YOLO 박스가 후보 ROI(자르기 전 전체)에 덮이는 최대 비율 (보충, 기록용)', '',
          f'- C1 프레임 {len(c1r)}개: 비율 = 겹친 면적 / YOLO 박스 면적. 0 = 근처에 후보 없음, 1 = 완전히 덮임(그래도 박스 중심은 ROI 밖).',
          f'- 중앙값 {np.median(mc):.2f}, 0인 프레임 {int((mc == 0).sum())}개, 0 초과 0.5 미만 {int(((mc > 0) & (mc < 0.5)).sum())}개, 0.5 이상 {int((mc >= 0.5).sum())}개', '',
          '| 책 | C1 프레임 수 | 최대 비율 중앙값 | 최소~최대 |', '|---|---|---|---|']
    for code, rs in by.items():
        cr = [float(r['max_cov']) for r in rs if r['cls'] == 'C1']
        if cr:
            L.append(f'| {code} | {len(cr)} | {np.median(cr):.2f} | {min(cr):.2f}~{max(cr):.2f} |')
    L += ['',
          '## 대조군: A-4 기울어진 3권 (k 1380~1386, 프레임의 모든 YOLO 박스)', '', '| 책 | 프레임 수 | nd9가 읽은 프레임 | crop+up2로 읽은 프레임 | crop+clahe,up4로 읽은 프레임 |', '|---|---|---|---|---|']
    cb = collections.defaultdict(list)
    for r in ctrl_rows:
        cb[r['book']].append(r)
    for code, rs in cb.items():
        L.append(f'| {code} | {len(rs)} | {sum(r["nd9_read"] for r in rs)} | {sum(r["any_crop_up2"] for r in rs)} | {sum(r["any_crop_clahe_up4"] for r in rs)} |')
    L += ['', '(예상: 모두 0 = 회전 문제, E5. 이 표는 해석 없이 값만 적는다. 박스·ROI 대응은 책 위치를 몰라 프레임 전체의 박스로 본 것이다.)', '',
          '## 프레임별 원자료', '', '`diag_11.csv`(책 × 프레임), `diag_ctrl.csv`(대조군).',
          '',
          '## 메모', '',
          '- `clahe,up4`(사전 등록 사슬)는 nd.py 사슬 순서대로 CLAHE(2.0, 8x8)를 먼저 적용하고 `up4`(INTER_CUBIC 4배)를 쓴다. 캐시의 `clahe_4x`는 4배 확대 뒤 CLAHE라서 순서가 반대이며, 같은 변형은 nd.py의 `up4,clahe`다(계획 세션 확인, 계획서 12-3절). 이 문서의 사전 등록 판정은 `clahe,up4` 기준이고 `up4,clahe` 기준은 "보충"으로만 적었다.',
          '- ROI "덮음" = YOLO 박스 중심이 nd9 ROI(여백 rm=10 포함) 안에 드는 것이다. 한 책을 여러 박스가 읽은 프레임에서는 변형 수가 가장 많은 박스 하나를 썼다.',
          '- skipcov 는 같은 프레임 안에서 타일이 이미 읽은 바코드의 중심이 들어 있는 ROI 를 건너뛴다(nd.py 그대로).']
    (OUT / 'diag_11.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    main()
