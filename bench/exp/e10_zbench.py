#!/usr/bin/env python3
"""E10 10b: zharkov 준비와 속도 (보드 측정). 계획서 plans/E10_zharkov_roi_20261214.md 6절 10b, 12절.
  1) 겹침 PNG: 캐시에서 정답 책이 읽힌 프레임들 중 균등 간격 5장(results/e10/zh_overlay_k*.png)
  2) 백엔드 일치: 영상 전체에서 고른 프레임 50장(속도용 300장 중 6장마다)의 이진 마스크 IoU. cpu 기준. 평균 >= 0.95 면 통과(최솟값 기록, 양쪽 모두 빈 마스크 = 1)
  3) 속도: 300장 + 워밍업 30장(앞 30장), 단계별(전처리·추론·박스 만들기·합계) P50·P95. 한 스레드. 조합마다 더 빠른 GPU 백엔드는 스레드 3개 동시 실행도 잰다
  Q2: 한 스레드 합계 P50 <= 17 ms 이고 P95 <= 25 ms 인 조합만 "nd9 ROI 찾기를 대신할 후보". 3스레드 값은 따로 기록(3스레드 P50 > 17 ms 면 표시만).
조합: zharkov_640_0 × 입력 폭 640, 960, 1280 / zharkov_480_0 × 480, 960. 백엔드: cpu(torch FP32), cuda(torch FP16), trt(FP16 엔진).
사용: venv-lab/bin/python exp/e10_zbench.py  (단계 0 통과 후. trtexec 엔진 변환 시간 포함)
"""
import json
import statistics
import sys
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from zharkov import ZharkovROI  # noqa: E402

VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
CACHE = ROOT / 'results/slot_cache/camera-20261126-204150-617198/frames.jsonl'
GT = json.load(open(ROOT / 'exp/gt_books.json', encoding='utf-8'))['gt']
OUT = ROOT / 'results/e10'
MM = Path('/tmp/claude-1000/s/772710888860/scratchpad/e10_frames.u8')  # 300장 원본 프레임(디스크 memmap, 약 1.9 GB). 측정이 끝나면 지운다
COMBOS = [('zharkov_640_0', 640), ('zharkov_640_0', 960), ('zharkov_640_0', 1280), ('zharkov_480_0', 480), ('zharkov_480_0', 960)]
BACKENDS = ['cpu', 'cuda', 'trt']
NF, WARM, W, H = 300, 30, 1920, 1080
Q2_P50, Q2_P95 = 17.0, 25.0


def pick_frames():
    sp = [int(v) for v in np.linspace(0, 4336, NF).round()]
    gt_frames = []
    with open(CACHE) as fh:
        for line in fh:
            d = json.loads(line)
            if any(r[0] in GT for bx in d['boxes'] for v in bx['v'].values() for r in v['r']):
                gt_frames.append(d['k'])
    ov = [gt_frames[int(i)] for i in np.linspace(0, len(gt_frames) - 1, 7).round()[1:-1]]
    return sp, ov, len(gt_frames)


def load_frames(sp, ov):
    """영상을 처음부터 순서대로 한 번 읽어 속도용 300장은 memmap 에, 겹침용 5장은 메모리에 둔다(seek 없음)."""
    mm = np.memmap(MM, dtype=np.uint8, mode='w+', shape=(NF, H, W, 3))
    pos = {k: i for i, k in enumerate(sp)}
    ovf = {}
    need = set(sp) | set(ov)
    cap = cv2.VideoCapture(VIDEO)
    for k in range(max(need) + 1):
        assert cap.grab(), k
        if k in need:
            ok, f = cap.retrieve()
            assert ok
            if k in pos:
                mm[pos[k]] = f
            if k in ov:
                ovf[k] = f.copy()
    mm.flush()
    return mm, ovf


def pct(a, p):
    return float(np.percentile(a, p))


def overlay(k, frame, zs):
    """frame + 캐시에서 정답 책을 읽은 YOLO 박스(초록) + zharkov 박스(zin 1280 빨강, 640 노랑) / 검출 확률 지도 / 1D 확률 지도."""
    cache_boxes = []
    with open(CACHE) as fh:
        for line in fh:
            d = json.loads(line)
            if d['k'] == k:
                for bx in d['boxes']:
                    codes = {r[0] for v in bx['v'].values() for r in v['r']}
                    if codes & set(GT):
                        cache_boxes.append((bx['b'], sorted(codes & set(GT))[0]))
                break
    s = 1280 / W
    base = cv2.resize(frame, (1280, int(H * s)))
    top = base.copy()
    for (x1, y1, x2, y2), code in cache_boxes:
        cv2.rectangle(top, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)), (0, 200, 0), 2)
        cv2.putText(top, code, (int(x1 * s), max(12, int(y1 * s) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1)
    for z, col in zs:
        for x1, y1, x2, y2, o in z(frame):
            cv2.rectangle(top, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)), col, 1)
    z = zs[0][0]  # zin 1280
    lg = z.logits(frame)
    det = 1 / (1 + np.exp(-lg[0]))
    p1 = 1 / (1 + np.exp(-(lg[1] - lg[2])))
    up = lambda m: cv2.resize((m * 255).astype(np.uint8), (1280, base.shape[0]), interpolation=cv2.INTER_NEAREST)
    mid = cv2.addWeighted(base, 0.5, cv2.applyColorMap(up(det), cv2.COLORMAP_JET), 0.5, 0)
    bot = cv2.addWeighted(base, 0.5, cv2.applyColorMap(up(p1 * (det > 0.5)), cv2.COLORMAP_JET), 0.5, 0)
    for img, t in ((top, f'k={k} green=YOLO(GT) red=zharkov zin1280 yellow=zin640'), (mid, 'detection prob (ch0 sigmoid)'), (bot, '1D prob (softmax ch1) where det>0.5')):
        cv2.putText(img, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.imwrite(str(OUT / f'zh_overlay_k{k}.png'), np.vstack([top, mid, bot]))


def run_bench(z, mm, n_warm=WARM):
    for i in range(n_warm):
        z.analyze(np.ascontiguousarray(mm[i % NF]))
    rec = []
    for i in range(NF):
        f = np.ascontiguousarray(mm[i])
        rec.append(z.analyze(f))
    return rec


def run_mt(z, mm, nthr=3, per=100):
    lat = [[] for _ in range(nthr)]
    bar = threading.Barrier(nthr)

    def work(t):
        idx = [(t * per + i) % NF for i in range(per)]
        for i in idx[:10]:
            z.analyze(np.ascontiguousarray(mm[i]))
        bar.wait()
        for i in idx:
            lat[t].append(z.analyze(np.ascontiguousarray(mm[i]))['total_ms'])
    th = [threading.Thread(target=work, args=(t,)) for t in range(nthr)]
    t0 = time.perf_counter()
    [x.start() for x in th]
    [x.join() for x in th]
    allv = [v for l in lat for v in l]
    return dict(p50=pct(allv, 50), p95=pct(allv, 95), mean=float(np.mean(allv)), wall_s=time.perf_counter() - t0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    sp, ov, n_gt_frames = pick_frames()
    print(f'속도용 {len(sp)}장, 겹침용 {ov} (정답 책이 읽힌 프레임 {n_gt_frames}개 중 균등 5장)', flush=True)
    mm, ovf = load_frames(sp, ov)
    print('프레임 적재 완료', flush=True)
    res = dict(overlay_frames=ov, combos={}, versions=dict(torch=torch.__version__, cv2=cv2.__version__))
    try:
        import tensorrt
        res['versions']['tensorrt'] = tensorrt.__version__
    except Exception:
        pass

    # 1) 겹침 PNG
    zs = [(ZharkovROI(zin=1280, zbk='cpu', zw='zharkov_640_0'), (0, 0, 255)), (ZharkovROI(zin=640, zbk='cpu', zw='zharkov_640_0'), (0, 255, 255))]
    for k in ov:
        overlay(k, ovf[k], zs)
    del zs
    print('겹침 PNG 저장', flush=True)

    # 2·3) 조합마다 백엔드 일치 + 속도
    iou_idx = list(range(0, NF, 6))  # 50장
    for name, zin in COMBOS:
        key = f'{name}@{zin}'
        r = res['combos'][key] = dict(backends={}, iou={})
        zr = {}
        for bk in BACKENDS:
            try:
                t0 = time.time()
                zr[bk] = ZharkovROI(zin=zin, zbk=bk, zw=name)
                r['backends'][bk] = dict(init_s=round(time.time() - t0, 1))
                print(f'[{key}] {bk} 준비 {time.time() - t0:.1f}s', flush=True)
            except Exception as e:
                r['backends'][bk] = dict(error=f'{type(e).__name__}: {e}')
                print(f'[{key}] {bk} 실패: {e}', flush=True)
                traceback.print_exc()
        # 백엔드 일치
        ref = {i: zr['cpu'].mask(zr['cpu'].logits(np.ascontiguousarray(mm[i]))) for i in iou_idx}
        for bk in ('cuda', 'trt'):
            if bk not in zr:
                continue
            ious = []
            for i in iou_idx:
                m = zr[bk].mask(zr[bk].logits(np.ascontiguousarray(mm[i])))
                u = np.logical_or(ref[i], m).sum()
                ious.append(1.0 if u == 0 else float(np.logical_and(ref[i], m).sum() / u))
            r['iou'][bk] = dict(mean=float(np.mean(ious)), min=float(np.min(ious)), pass_=bool(np.mean(ious) >= 0.95), n=len(ious))
            print(f'[{key}] IoU {bk} vs cpu: 평균 {np.mean(ious):.4f} 최소 {np.min(ious):.4f}', flush=True)
        # 속도 (한 스레드)
        for bk in BACKENDS:
            if bk not in zr:
                continue
            rec = run_bench(zr[bk], mm)
            st = {}
            for f_ in ('pre_ms', 'inf_ms', 'post_ms', 'total_ms'):
                a = [x[f_] for x in rec]
                st[f_] = dict(p50=pct(a, 50), p95=pct(a, 95), mean=float(np.mean(a)))
            st['n_boxes_mean'] = float(np.mean([len(x['boxes']) for x in rec]))
            st['n_boxes_p95'] = pct([len(x['boxes']) for x in rec], 95)
            st['frames_no_box_pct'] = 100.0 * float(np.mean([len(x['boxes']) == 0 for x in rec]))
            st['n_cont_mean'], st['n_2d_mean'], st['n_1d_mean'] = (float(np.mean([x[k_] for x in rec])) for k_ in ('n_cont', 'n_2d', 'n_1d'))
            st['q2_pass'] = bool(st['total_ms']['p50'] <= Q2_P50 and st['total_ms']['p95'] <= Q2_P95)
            r['backends'][bk].update(st)
            print(f'[{key}] {bk} 합계 P50 {st["total_ms"]["p50"]:.1f} P95 {st["total_ms"]["p95"]:.1f} ms (전처리 {st["pre_ms"]["p50"]:.1f} 추론 {st["inf_ms"]["p50"]:.1f} 후처리 {st["post_ms"]["p50"]:.1f}) 박스/프레임 {st["n_boxes_mean"]:.1f} Q2 {st["q2_pass"]}', flush=True)
        # 가장 빠른 GPU 백엔드의 3스레드
        gpu = [b for b in ('cuda', 'trt') if b in zr and 'total_ms' in r['backends'][b]]
        if gpu:
            best = min(gpu, key=lambda b: r['backends'][b]['total_ms']['p50'])
            r['mt3'] = dict(backend=best, **run_mt(zr[best], mm))
            print(f'[{key}] 3스레드 {best}: P50 {r["mt3"]["p50"]:.1f} P95 {r["mt3"]["p95"]:.1f} ms', flush=True)
        del zr
        torch.cuda.empty_cache()
    res['elapsed_s'] = round(time.time() - t_all)
    (OUT / 'zbench.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    write_md(res)


def write_md(res):
    L = ['# E10 10b: zharkov 준비와 속도 (보드 측정)', '',
         f'- 실행: `exp/e10_zbench.py`, 소요 {res["elapsed_s"]} 초. torch {res["versions"]["torch"]}, cv2 {res["versions"]["cv2"]}, TensorRT {res["versions"].get("tensorrt", "-")}.',
         '- 가중치: BarBeR 공개 가중치 분할 0번(`zharkov_640_0`, `zharkov_480_0`), 학습·미세조정 없음. 후처리는 원본 `detect()` 기본값(th 0.5, minArea 100, 1D 윤곽만). 전처리는 원본 추론 경로(BGR, 패딩 없음).',
         '- 속도 프레임: 영상 전체에서 고르게 300장(각 조합·백엔드마다 앞 30장으로 워밍업 후 300장 측정). 한 스레드 기준. cv2 내부 스레드는 기본값, 클럭 고정 안 함. 전처리 = INTER_CUBIC 리사이즈 + 채널 전치, 추론 = 모델 실행(GPU는 업로드·동기화·다운로드 포함), 박스 만들기 = 후처리.',
         '- **한 스레드와 E9 비교**: E9의 `roi_find` 17.09 ms 는 워커 3개 실시간 값이라, 한 스레드 값과 비교하면 zharkov 쪽에 조금 유리하다.',
         f'- 겹침 PNG: {", ".join(f"`results/e10/zh_overlay_k{k}.png`" for k in res["overlay_frames"])} (캐시에서 정답 책이 읽힌 프레임 중 균등 5장).', '',
         '## 속도 (ms, 한 스레드) 와 Q2', '',
         f'Q2: 합계 P50 ≤ {Q2_P50:.0f} ms 이고 P95 ≤ {Q2_P95:.0f} ms 인 조합 = "nd9 ROI 찾기를 대신할 후보".', '',
         '| 조합 | 백엔드 | 전처리 P50 | 추론 P50 | 박스 P50 | **합계 P50** | **합계 P95** | Q2 | 박스/프레임(평균, P95) | 박스 없는 프레임 % | 면적>100 윤곽/프레임(그중 2D로 버림, 1D 사용) |', '|---|---|---|---|---|---|---|---|---|---|---|']
    cands = []
    for key, r in res['combos'].items():
        for bk, b in r['backends'].items():
            if 'error' in b:
                L.append(f'| {key} | {bk} | 실패: {b["error"]} | | | | | | | | |')
                continue
            L.append(f'| {key} | {bk} | {b["pre_ms"]["p50"]:.1f} | {b["inf_ms"]["p50"]:.1f} | {b["post_ms"]["p50"]:.1f} | **{b["total_ms"]["p50"]:.1f}** | **{b["total_ms"]["p95"]:.1f}** | {"통과" if b["q2_pass"] else "탈락"} | '
                     f'{b["n_boxes_mean"]:.1f}, {b["n_boxes_p95"]:.0f} | {b["frames_no_box_pct"]:.1f} | {b["n_cont_mean"]:.1f} / {b["n_2d_mean"]:.2f} / {b["n_1d_mean"]:.1f} |')
            if b['q2_pass'] and r['iou'].get(bk, {}).get('pass_', True):  # 백엔드 일치에서 떨어진 백엔드는 후보에서 뺀다(cpu 는 기준이라 항상 대상)
                cands.append((key, bk))
    L += ['', f'**Q2 통과 조합(후보): {cands if cands else "없음"}**', '',
          '## 백엔드 일치 (마스크 IoU, cpu 기준, 프레임 50장; 평균 ≥ 0.95 통과, 최솟값 기록)', '', '| 조합 | 백엔드 | IoU 평균 | IoU 최솟값 | 통과 |', '|---|---|---|---|---|']
    for key, r in res['combos'].items():
        for bk, v in r['iou'].items():
            L.append(f'| {key} | {bk} | {v["mean"]:.4f} | {v["min"]:.4f} | {"통과" if v["pass_"] else "탈락(이 백엔드 제외)"} |')
    L += ['', '## 3스레드 동시 실행 (조합마다 더 빠른 GPU 백엔드, 스레드당 100프레임; 3스레드 P50 > 17 ms 면 표시만)', '', '| 조합 | 백엔드 | P50 | P95 | 평균 | 17 ms 초과 |', '|---|---|---|---|---|---|']
    for key, r in res['combos'].items():
        m = r.get('mt3')
        if m:
            L.append(f'| {key} | {m["backend"]} | {m["p50"]:.1f} | {m["p95"]:.1f} | {m["mean"]:.1f} | {"표시(초과)" if m["p50"] > Q2_P50 else "-"} |')
    (OUT / 'zbench.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    try:
        main()
    finally:
        if MM.exists():
            MM.unlink()
