#!/usr/bin/env python3
"""E17 17a: compare the existing G1 Torch maps with the CPU ROI path."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e15_15b_g1 as G1  # noqa: E402
from nd import NDPipeline  # noqa: E402

VIDEO = Path('/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi')
OUT = ROOT / 'results/e17/identity'
NFR, SAMPLE_N, SEED = 4337, 500, 20261801
SPEC = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2'


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(memoryview(np.ascontiguousarray(a)))
    return h.hexdigest()


def cpu_maps(small):
    gx = cv2.Sobel(small, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_16S, 0, 1, ksize=3)
    ax, ay = cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy)
    return [cv2.blur(cv2.subtract(ax, ay), (9, 9)), cv2.blur(cv2.subtract(ay, ax), (9, 9))]


def main():
    cv2.setNumThreads(2)
    import torch
    assert torch.cuda.is_available(), 'CUDA unavailable'
    base, gpu = NDPipeline(SPEC, 1920, 1080), NDPipeline(SPEC + ';e17=G', 1920, 1080)
    cap = cv2.VideoCapture(str(VIDEO))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == NFR
    sample = set(np.random.default_rng(SEED).choice(NFR, SAMPLE_N, replace=False).tolist())
    OUT.mkdir(parents=True, exist_ok=True)
    counts = dict(frames=0, map_equal=0, binary_equal=0, boxes_equal=0, sample_500=0, g1_reference_equal=0)
    bad = []
    with open(OUT / 'cpu_gpu_frames.jsonl', 'w', encoding='utf-8') as out:
        for k in range(NFR):
            ok, frame = cap.read()
            assert ok, f'missing frame {k}'
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (960, 540), interpolation=cv2.INTER_AREA)
            cm, gm = cpu_maps(small), gpu._e17_cuda_maps(small)
            cb = [base._thresh(m) for m in cm]
            gb = [base._thresh(m) for m in gm]
            bm = all(np.array_equal(a, b) for a, b in zip(cm, gm))
            bb = all(np.array_equal(a, b) for a, b in zip(cb, gb))
            cbox, gbox = base._boxes_from_masks(cb), gpu._boxes_from_masks(gb)
            bx = cbox == gbox
            counts['frames'] += 1
            counts['map_equal'] += bm
            counts['binary_equal'] += bb
            counts['boxes_equal'] += bx
            if k in sample:
                ref = G1.masks_torch(small)
                sr = all(np.array_equal(a, b) for a, b in zip(cb, ref))
                counts['sample_500'] += 1
                counts['g1_reference_equal'] += sr
                if not sr and len(bad) < 20:
                    bad.append(dict(k=k, stage='existing G1 helper'))
            if not (bm and bb and bx) and len(bad) < 20:
                bad.append(dict(k=k, maps_equal=bm, binary_equal=bb, boxes_equal=bx,
                                cpu_boxes=cbox[:3], gpu_boxes=gbox[:3]))
            out.write(json.dumps(dict(k=k, map_sha256=digest(cm), binary_sha256=digest(cb),
                                      boxes_sha256=hashlib.sha256(json.dumps(cbox, separators=(',', ':')).encode()).hexdigest(),
                                      boxes=cbox), separators=(',', ':')) + '\n')
            if k % 500 == 0:
                print(f'E17 identity: {k}/{NFR}', flush=True)
    cap.release()
    result = dict(seed=SEED, sample_frames=SAMPLE_N, video_frames=NFR, opencv_threads=cv2.getNumThreads(), counts=counts,
                  passed=counts['frames'] == NFR and counts['map_equal'] == NFR and counts['binary_equal'] == NFR
                         and counts['boxes_equal'] == NFR and counts['sample_500'] == SAMPLE_N
                         and counts['g1_reference_equal'] == SAMPLE_N, first_mismatches=bad)
    (OUT / 'identity.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    print(json.dumps(result, indent=1), flush=True)
    if result['passed']:
        (OUT / 'identity.md').write_text('# E17a GPU mask identity\n\n'
            f'- Same maps: {counts["map_equal"]}/{NFR}; same Otsu masks: {counts["binary_equal"]}/{NFR}; same sorted boxes: {counts["boxes_equal"]}/{NFR}.\n'
            f'- Existing G1 Torch helper, fixed seed {SEED}: {counts["g1_reference_equal"]}/{SAMPLE_N}.\n'
            '- Full frame checks are streamed one at a time; per-frame hashes and CPU boxes are in `cpu_gpu_frames.jsonl`.\n'
            '**PASS**\n', encoding='utf-8')
    else:
        (OUT / 'identity.md').write_text('# E17a GPU mask identity\n\n**FAIL**\n\n'
            f'Counts: `{json.dumps(counts)}`\n\nFirst mismatches: `{json.dumps(bad)}`\n', encoding='utf-8')


if __name__ == '__main__':
    main()
