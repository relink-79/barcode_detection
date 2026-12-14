#!/usr/bin/env python3
"""trtexec 로 만든 엔진에 ultralytics 가 읽는 메타데이터 머리(4바이트 길이 + JSON)를 붙인다.
ultralytics 가 export 한 엔진 형식과 같게 만들어 AutoBackend 가 그대로 열 수 있게 한다.
사용: wrap_trt_meta.py <trtexec 엔진> <.pt (names 를 읽을 모델)> --imgsz 960 --out <출력 엔진>
"""
import argparse
import json

from ultralytics import RTDETR, YOLO

ap = argparse.ArgumentParser()
ap.add_argument('engine')
ap.add_argument('pt')
ap.add_argument('--imgsz', type=int, required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()

m = RTDETR(a.pt) if 'rtdetr' in a.pt.lower() else YOLO(a.pt, task='detect')
meta = {'description': 'trtexec engine + wrap_trt_meta.py', 'batch': 1, 'imgsz': [a.imgsz, a.imgsz], 'task': 'detect',
        'stride': 32, 'names': {int(k): v for k, v in m.names.items()}, 'channels': 3}
head = json.dumps(meta).encode()
with open(a.engine, 'rb') as f:
    body = f.read()
with open(a.out, 'wb') as f:
    f.write(len(head).to_bytes(4, 'little', signed=True) + head + body)
print(f'생성: {a.out}  (엔진 {len(body) / 2**20:.1f} MB, names={meta["names"]})')
