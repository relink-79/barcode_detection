"""E7 오프라인: 영상의 모든 프레임을 nd9 설정의 NDPipeline 에 순서대로(한 스레드, 드롭 없음) 넣어 바코드 관측을 모은다. 시간은 재지 않는다(측정 아님).
nd9 는 실시간에서도 프레임 드롭이 0% 라서 라이브와 같은 프레임 집합이다.
설정 문자열은 matrix.py 의 e7_base 에서 가져온다(= nd9_hyb_row2_rm10_w3 와 같음). --spec 으로 바꿀 수 있지만 E7 에서는 바꾸지 않는다.
출력(--out 폴더)
  obs.json    {텍스트: [[k, cx, cy], ...]}   프레임 좌표 중심 (expbench.py --dump-obs 와 같은 형식)
  codes.json  expbench.py 의 codes.json 과 같은 형식(format, text, first_frame, first_t=k/30, weak, variants) — 동일성 확인용
  meta.json   설정, 프레임 수, 걸린 시간
사용: venv-lab/bin/python exp/nd_obs.py --out results/e7/offline [--max-frames N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matrix  # noqa: E402
from nd import NDPipeline  # noqa: E402

VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
E7 = matrix.E['e7_base'][1]
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--spec', default=E7[E7.index('--nd') + 1])
ap.add_argument('--max-frames', type=int, default=0)
args = ap.parse_args()

cap = cv2.VideoCapture(VIDEO)
N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if args.max_frames:
    N = min(N, args.max_frames)
ok, first = cap.read()
H, W = first.shape[:2]
ndp = NDPipeline(args.spec, W, H)
cap.release()
cap = cv2.VideoCapture(VIDEO)
obs, first_k, n_obs = {}, {}, 0
t0 = time.time()
for k in range(N):
    ok, f = cap.read()
    if not ok:
        break
    for c in ndp(f):
        if c['c'] is not None:
            obs.setdefault(c['text'], []).append([k, round(c['c'][0], 1), round(c['c'][1], 1)])
            n_obs += 1
        first_k.setdefault((c['format'], c['text']), k)
    if k % 500 == 0:
        print(f'  frame {k}/{N}  {time.time() - t0:.0f}s  코드 {len(first_k)}개', flush=True)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / 'obs.json').write_text(json.dumps(obs, ensure_ascii=False))
(out / 'codes.json').write_text(json.dumps([dict(format=f, text=t, first_frame=k, first_t=round(k / 30, 3), weak=False, variants=['nd']) for (f, t), k in sorted(first_k.items(), key=lambda kv: kv[1])], ensure_ascii=False))
(out / 'meta.json').write_text(json.dumps(dict(spec=args.spec, frames=N, observations=n_obs, codes=len(first_k), seconds=round(time.time() - t0, 1), video=VIDEO), ensure_ascii=False, indent=1))
print(f'완료: 프레임 {N}, 코드 {len(first_k)}개, 관측 {n_obs}개, {time.time() - t0:.0f}초 → {out}')
