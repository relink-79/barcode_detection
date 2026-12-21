#!/usr/bin/env python3
"""E15 15a: 책 하나가 화면에 머무는 시간(트랙 길이) 분포 (계획서 3절 L2 지연 500 ms 근거, 15a "적을 것"). 보드 측정이 아니라 오프라인 기록만 읽는다(시간 없음).
입력: results/e15/check/zr2c_off.json (Zr·randf·2 오프라인 한 스레드 4,337프레임 출력: 프레임별 [문자열, 중심]), results/e13/motion_full.npz (프레임별 누적 이동량).
방법: 책(읽힌 문자열) 하나마다 읽힌 프레임들의 "세계 좌표" w = 중심 x − PX[k] 를 구해 중앙값을 그 책의 위치로 삼고(화면 위치 = w + PX[k], e13_motion 정의),
      그 위치가 화면(0 ≤ x ≤ 1920)에 드는 프레임 구간 중 읽힌 프레임을 포함하는 연속 구간의 길이를 머문 시간으로 쓴다. 가로 이동만 본다(서가를 가로로 훑는 영상).
      읽힌 프레임 첫~끝 간격(읽기 기준 하한)도 함께 적는다. 책 = recall.GT 에 든 문자열(301권 목록)만, 전체 문자열도 같이.
출력: results/e15/tracks.md, tracks.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e13_motion  # noqa: E402
import recall  # noqa: E402

FPS = 30.0
W = 1920


def main():
    res = json.loads((ROOT / 'results/e15/check/zr2c_off.json').read_text(encoding='utf-8'))
    PX, _PY = e13_motion.load()
    frames = res['frames']
    reads = {}
    for k, fr in enumerate(frames):
        for text, c in fr:
            if c is not None:
                reads.setdefault(text, []).append((k, c[0]))
    n = len(PX)
    out = {}
    for text, rd in reads.items():
        w = float(np.median([x - PX[k] for k, x in rd]))
        x = w + PX
        vis = (x >= 0) & (x <= W)
        ks = np.array([k for k, _ in rd])
        # 읽힌 프레임을 포함하는 연속 화면 구간(들)을 합쳐 가장 긴 것
        best = 0
        i = 0
        while i < n:
            if vis[i]:
                j = i
                while j + 1 < n and vis[j + 1]:
                    j += 1
                if ((ks >= i) & (ks <= j)).any():
                    best = max(best, j - i + 1)
                i = j + 1
            else:
                i += 1
        out[text] = dict(reads=len(rd), first=int(ks.min()), last=int(ks.max()), read_span=int(ks.max() - ks.min() + 1), on_screen=int(best), w=w)
    gt = set(recall.GT)

    def summ(sel):
        v = np.array([out[t]['on_screen'] for t in sel]) / FPS * 1000
        r = np.array([out[t]['read_span'] for t in sel]) / FPS * 1000
        if len(v) == 0:
            return None
        return dict(n=len(v), screen_ms=dict(min=float(v.min()), p5=float(np.percentile(v, 5)), p25=float(np.percentile(v, 25)), median=float(np.median(v)), p75=float(np.percentile(v, 75)), max=float(v.max())),
                    read_span_ms=dict(min=float(r.min()), p5=float(np.percentile(r, 5)), median=float(np.median(r))),
                    under_500=int((v < 500).sum()), under_1000=int((v < 1000).sum()), read_span_under_500=int((r < 500).sum()))
    S = dict(books=summ([t for t in out if t in gt]), all=summ(list(out)), n_reads_texts=len(out), motion_frames=int(n))
    (ROOT / 'results/e15/tracks.json').write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding='utf-8')
    f = lambda d: f'{d["min"]:.0f} / {d["p5"]:.0f} / {d["p25"]:.0f} / {d["median"]:.0f} / {d["p75"]:.0f} / {d["max"]:.0f}'
    L = ['# E15 15a: 책 하나가 화면에 머무는 시간 (트랙 길이)', '',
         '`exp/e15_tracks.py`. 입력은 Zr·randf·2 오프라인 출력(`results/e15/check/zr2c_off.json`)과 누적 이동량(`results/e13/motion_full.npz`)이다. 보드 측정이 아니다. '
         '책마다 읽힌 위치를 세계 좌표(중심 x − 누적 이동량)로 바꿔 중앙값을 책 위치로 삼고, 그 위치가 화면(0~1920 px)에 드는 연속 구간(읽힌 프레임 포함) 중 가장 긴 것을 "머문 시간"으로 쓴다. '
         '가로 이동만 본다. 읽힌 첫~끝 프레임 간격(읽기 기준 하한)도 함께 적는다.', '',
         '| 대상 | 개수 | 머문 시간 ms (최소 / P5 / P25 / 중앙값 / P75 / 최대) | 500 ms 미만 | 1000 ms 미만 | 읽힌 첫~끝 간격 ms (최소 / P5 / 중앙값) | 읽힌 간격 500 ms 미만 |', '|---|---|---|---|---|---|---|']
    for nm, k_ in (('301권 목록에 든 책', 'books'), ('읽힌 전체 문자열', 'all')):
        d = S[k_]
        L.append(f'| {nm} | {d["n"]} | {f(d["screen_ms"])} | {d["under_500"]} | {d["under_1000"]} | {d["read_span_ms"]["min"]:.0f} / {d["read_span_ms"]["p5"]:.0f} / {d["read_span_ms"]["median"]:.0f} | {d["read_span_under_500"]} |')
    L += ['', '계획 3절의 500 ms(30 fps 15프레임) 근거: 위 책 목록 기준 머문 시간의 P5와 최소를 500 ms 와 견준다. 화면 가장자리에서 잘리는 책(영상 처음·끝)이 짧은 쪽을 만든다.']
    (ROOT / 'results/e15/tracks.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
