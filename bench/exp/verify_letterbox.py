#!/usr/bin/env python3
"""Exp1 검증: YOLO 입력 크기를 바꿔도 검출 박스가 원본 프레임 좌표에 올바르게 대응하는지, 작은 바코드가 누락되는지.
같은 프레임들에서 입력 크기별 검출을 구해 1280 결과를 기준으로: 대응된 박스의 IoU·중심 오차(원본 픽셀), 누락된 박스(기준에만 있음)의 크기 분포를 본다.
좌표 변환(letterbox 패딩·리사이즈 역변환)이 틀렸다면 IoU가 낮거나 중심 오차가 체계적으로 한쪽으로 치우친다.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tracker import iou  # noqa: E402

VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
PT = '/home/jetson/cho/BarBeR_Models/Saved Models/yolom_640_0.pt'
cap = cv2.VideoCapture(VIDEO)
F = []
for i in np.linspace(900, 4200, 60).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    F.append(cap.read()[1])
H, W = F[0].shape[:2]
det = YOLO(PT, task='detect')
SIZES = (1280, 960, 640, 480, 320)
D = {}
for s in SIZES:
    det.predict(F[0], imgsz=s, conf=0.25, iou=0.7, rect=False, device='cuda', verbose=False)
    D[s] = []
    for f in F:
        r = det.predict(f, imgsz=s, conf=0.25, iou=0.7, rect=False, device='cuda', verbose=False)[0]
        D[s].append([b for b, c in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.cls.cpu().tolist()) if r.names[int(c)] == '1D'])
res = {}
print(f'프레임 {len(F)}장 · 기준 = 1280 입력의 1D 박스 {sum(len(x) for x in D[1280])}개 (원본 {W}x{H} 좌표)')
print(f'{"입력":>5s} {"박스수":>6s} {"기준 대응(IoU≥0.5)":>18s} {"누락":>5s} {"대응 박스 IoU 평균/p10":>22s} {"중심오차 평균 dx,dy(px)":>24s} {"|오차| p90(px)":>14s} {"누락 박스 폭 중앙값":>18s} {"대응 박스 폭 중앙값":>18s}')
for s in SIZES:
    ious, dxs, dys, miss_w, hit_w, n = [], [], [], [], [], 0
    for ref_boxes, boxes in zip(D[1280], D[s]):
        n += len(boxes)
        for rb in ref_boxes:
            best = max(boxes, key=lambda b: iou(rb, b), default=None)
            v = iou(rb, best) if best else 0
            w = rb[2] - rb[0]
            if v >= 0.5:
                ious.append(v); hit_w.append(w)
                dxs.append((best[0] + best[2]) / 2 - (rb[0] + rb[2]) / 2); dys.append((best[1] + best[3]) / 2 - (rb[1] + rb[3]) / 2)
            else:
                miss_w.append(w)
    tot = len(ious) + len(miss_w)
    err = np.hypot(dxs, dys) if dxs else np.array([np.nan])
    res[s] = dict(boxes=n, matched=len(ious), missed=len(miss_w), iou_mean=float(np.mean(ious)) if ious else None, iou_p10=float(np.percentile(ious, 10)) if ious else None,
                  dx_mean=float(np.mean(dxs)) if dxs else None, dy_mean=float(np.mean(dys)) if dys else None, err_p90=float(np.percentile(err, 90)),
                  miss_w_med=float(np.median(miss_w)) if miss_w else None, hit_w_med=float(np.median(hit_w)) if hit_w else None)
    r_ = res[s]
    print(f'{s:5d} {n:6d} {len(ious):6d}/{tot:<4d} ({len(ious) / max(tot, 1) * 100:3.0f}%) {len(miss_w):5d} {r_["iou_mean"] or 0:12.3f}/{r_["iou_p10"] or 0:.3f} '
          f'{r_["dx_mean"] or 0:+12.2f},{r_["dy_mean"] or 0:+.2f} {r_["err_p90"]:14.1f} {r_["miss_w_med"] or 0:18.0f} {r_["hit_w_med"] or 0:18.0f}')
out = HERE.parent / 'results' / 'exp' / 'verify_letterbox.json'
out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print('저장:', out)
