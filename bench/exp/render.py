#!/usr/bin/env python3
"""결과 영상: expbench.py --dump-overlay 가 남긴 overlay.jsonl + 원본 영상 → 박스·읽은 코드·누적 인식 수를 그린 mp4.
처리하지 못한(건너뛴) 프레임에는 직전 처리 프레임의 결과를 흐리게 유지해서, 실시간 조건에서 사용자가 실제로 보게 될 화면을 재현한다.
색: 초록=이 프레임에서 읽음, 주황=시도했지만 못 읽음, 파랑=이미 읽은 트랙(해독 생략), 회색=건너뛴 프레임(직전 결과). 색만으로 구분하지 않도록 범례 글자를 함께 쓴다.
사용: render.py <rep 폴더> <출력.mp4> [--scale 0.5]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument('run_dir')
ap.add_argument('out')
ap.add_argument('--scale', type=float, default=0.5)
args = ap.parse_args()
run = Path(args.run_dir)
cfg, summ = json.loads((run / 'config.json').read_text()), json.loads((run / 'summary.json').read_text())
codes = json.loads((run / 'codes.json').read_text())
ov = {r['k']: r for r in map(json.loads, (run / 'overlay.jsonl').read_text().splitlines())}
first128 = sorted(c['first_frame'] for c in codes if '128' in c['format'])
VIDEO = cfg.get('video') or '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
cap = cv2.VideoCapture(VIDEO)
N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30
S = args.scale
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * S), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * S)
F = lambda n: ImageFont.truetype('/usr/share/fonts/truetype/nanum/NanumGothic' + ('Bold' if n > 16 else '') + '.ttf', n)
f_big, f_mid, f_sm = F(20), F(14), F(13)
GREEN, ORANGE, BLUE, GRAY, WHITE, BLACK = (10, 172, 35), (244, 114, 48), (37, 125, 224), (156, 156, 156), (255, 255, 255), (20, 20, 20)
tmp = Path(args.out).with_suffix('.tmp.avi')
vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'MJPG'), fps, (W, H))
last, last_k, n_seen = [], -1, 0
title = cfg['name'].removeprefix('video_')
for k in range(N):
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
    processed = k in ov
    if processed:
        last, last_k = ov[k]['items'], k
    while n_seen < len(first128) and first128[n_seen] <= k:
        n_seen += 1
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img, 'RGBA')
    texts = []
    for it in last:
        if it['box'] is None:
            texts += it['codes']
            continue
        x1, y1, x2, y2 = [v * S for v in it['box']]
        col = GRAY if not processed else (GREEN if it['codes'] and it['tried'] else (BLUE if it['codes'] else ORANGE))
        d.rectangle([x1, y1, x2, y2], outline=col + (255 if processed else 140,), width=3 if processed else 2)
        if it['codes']:
            label = it['codes'][0] + (f' +{len(it["codes"]) - 1}' if len(it['codes']) > 1 else '')
            tw = d.textlength(label, font=f_sm)
            ty = max(0, y1 - 18)
            d.rectangle([x1, ty, x1 + tw + 8, ty + 17], fill=col + (230 if processed else 150,))
            d.text((x1 + 4, ty + 1), label, font=f_sm, fill=WHITE if col != GRAY else BLACK)
    if texts:  # 박스가 없는 방식(직접 해독): 읽은 값을 오른쪽에 나열
        for i, t in enumerate(texts[:12]):
            d.text((W - 190, 80 + 16 * i), t, font=f_sm, fill=GREEN + (255,))
    # HUD
    d.rectangle([0, 0, W, 62], fill=(0, 0, 0, 170))
    d.text((10, 6), title, font=f_big, fill=WHITE)
    d.text((10, 34), f'{k / fps:6.1f}초   누적 고유 Code128 {n_seen}개   (전체 {len(first128)}개 중, 이 실험 1회 결과)', font=f_mid, fill=WHITE)
    state = '처리함' if processed else f'건너뜀 (직전 처리 프레임 {k - last_k}장 전 결과)'
    sw = d.textlength(state, font=f_mid)
    d.ellipse([W - 10 - sw - 24, 10, W - 10 - sw - 8, 26], fill=(GREEN if processed else GRAY) + (255,))
    d.text((W - 10 - sw, 8), state, font=f_mid, fill=WHITE)
    stat = f'처리 {summ["proc_fps"]:.1f}fps · 전력 {summ["power_mean_w"]:.1f}W · 지연 p95 {summ["lag_p95_ms"]:.0f}ms'
    d.text((W - 10 - d.textlength(stat, font=f_sm), 34), stat, font=f_sm, fill=WHITE)
    # 범례(색만으로 구분하지 않도록 글자 포함)
    lx = 10
    for col, label in ((GREEN, '읽음'), (ORANGE, '못 읽음'), (BLUE, '이미 읽은 트랙'), (GRAY, '건너뜀(직전 결과)')):
        d.rectangle([lx, H - 24, lx + 14, H - 10], outline=col + (255,), width=3)
        d.text((lx + 20, H - 26), label, font=f_sm, fill=WHITE + (255,), stroke_width=2, stroke_fill=BLACK + (255,))
        lx += 24 + d.textlength(label, font=f_sm) + 18
    vw.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    if k % 600 == 0:
        print(f'{k}/{N}', flush=True)
vw.release()
cmd = ['gst-launch-1.0', '-q', 'filesrc', f'location={tmp}', '!', 'avidemux', '!', 'jpegdec', '!', 'videoconvert', '!',
       'x264enc', 'speed-preset=veryfast', 'bitrate=3500', 'key-int-max=30', '!', 'qtmux', '!', 'filesink', f'location={args.out}']
r = subprocess.run(cmd, capture_output=True, text=True)
if r.returncode != 0 or not Path(args.out).exists():
    sys.exit('인코딩 실패: ' + r.stderr[-400:])
tmp.unlink()
chk = cv2.VideoCapture(args.out)
print(f'완료: {args.out} ({Path(args.out).stat().st_size / 1e6:.0f}MB, {int(chk.get(cv2.CAP_PROP_FRAME_COUNT))}프레임 {chk.get(cv2.CAP_PROP_FPS):.0f}fps {int(chk.get(3))}x{int(chk.get(4))})')
