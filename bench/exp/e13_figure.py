#!/usr/bin/env python3
"""E13 13f 그림 한 장: 실시간에서도 되찾은 책(Zrlru_2 와 Zrrand_2 의 위치 확인 새 책 합집합)의 crop. 보드 측정 없음(영상을 다시 읽는 것뿐).
위 줄 = 영상 프레임에서 잘라 낸 원래 모습(그 책을 되찾은 프레임 k 의 ROI + 여백), 아래 줄 = Zr 해독이 실제로 본 crop(여백 12모듈 확장 + 방향 + 기울기 보정, zxing up4,clahe 의 입력).
계획 세션 지시(10-14절): Gallo(G1)는 이득이 없었으므로 Zr·rand 대조와 같은 crop 을 보이는 것으로 충분하다. 선택한 프레임 = 그 책의 첫 '위치 맞음' 출력(13d 위치 규칙). 값·판정은 offline.md / live.md 에 있다.
사용: venv-lab/bin/python exp/e13_figure.py → results/e13/figure_recovered_books_{ko,en}.png (+ 흑백 확인용 _bw.png)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

import e13_report as R  # noqa: E402
import roi_sets as RS  # noqa: E402
from e11_offline import R0S  # noqa: E402
from gallo import Gallo  # noqa: E402
from nd import NDPipeline  # noqa: E402

OUT = R.OUT
ARMS = ('Zrlru_2', 'Zrrand_2')
INK, INK2 = '#191919', '#555555'
avail = {f.name for f in font_manager.fontManager.ttflist}


def pick():
    """책 -> dict(arm=이 책을 처음 위치 확인한 안, k, roi, text, n={안: 위치 맞음 프레임 수}). 새 책 기준 = R0 이 못 읽은 정답 책"""
    arms = R.load_arms()
    cx = R.Ctx()
    verd = R.J(R.VERD)
    r0 = arms['R0']
    res = {}
    for a in ARMS:
        e = R.evaluate_arm(a, arms[a], r0, cx, verd)
        for b in e['new_books']:
            if not e['loc'][b]:
                continue
            first = min((o for o in e['outs'] if o['text'] == b and o['v'] == '맞음'), key=lambda o: o['k'])
            res.setdefault(b, dict(n={}))
            res[b]['n'][a] = len(e['loc'][b])
            if 'k' not in res[b]:
                res[b].update(arm=a, k=first['k'], roi=first['roi'], text=b)
    return res


def frame_at(cap, k):
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, f = cap.read()
    assert ok, k
    return f


def crops(res):
    cap = cv2.VideoCapture(RS.VIDEO)
    p = NDPipeline(R0S + ';dsc=0', 1920, 1080)
    out = {}
    for b, d in sorted(res.items()):
        f = frame_at(cap, d['k'])
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        x1, y1, x2, y2 = d['roi']
        m = 10
        orig = f[max(0, y1 - m):y2 + m, max(0, x1 - m):x2 + m][:, :, ::-1]
        o = p._orient(g[y1:y2, x1:x2])
        c, info = Gallo.prep_roi(g, (x1, y1, x2, y2), o)
        ang = Gallo.tilt_deg(c)
        if 0.3 <= abs(ang) <= 25:
            c, _ = Gallo.rotate(c, ang)
        out[b] = dict(orig=orig, prep=np.rot90(c, k=3), ang=ang, **{k: d[k] for k in ('k', 'arm', 'n')})
    return out


def fit(img, h):
    s = h / img.shape[0]
    return cv2.resize(img, (max(1, int(round(img.shape[1] * s))), h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def build(cr, lang):
    en = lang == 'en'
    font = next(n for n in (('DejaVu Sans',) if en else ('Noto Sans CJK KR', 'Noto Sans CJK JP', 'NanumGothic', 'DejaVu Sans')) if n in avail)
    plt.rcParams.update({'font.family': font, 'pdf.fonttype': 42, 'axes.unicode_minus': False, 'font.size': 6.4, 'text.color': INK})
    t = lambda ko, e: e if en else ko
    books = list(cr)
    n = len(books)
    H = 150
    fig, axs = plt.subplots(2, n, figsize=(7.2, 3.6), gridspec_kw=dict(hspace=0.42, wspace=0.12, height_ratios=[1, 1]))
    for j, b in enumerate(books):
        d = cr[b]
        for i, (key, im) in enumerate((('orig', d['orig']), ('prep', d['prep']))):
            ax = axs[i, j]
            img = fit(im, H)
            if img.ndim == 2:
                ax.imshow(img, cmap='gray', vmin=0, vmax=255)
            else:
                ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.5)
                s.set_color(INK2)
        nn = d['n']
        unit = t('프레임', ' fr.')
        lab = '\n'.join(f'{x} {nn[a]}{unit}' for x, a in (('S_lru', 'Zrlru_2'), ('S_rand', 'Zrrand_2')) if a in nn)
        axs[0, j].set_title(f'{b}\n' + t('f=', 'frame ') + f'{d["k"]}', fontsize=6.4, pad=2.5)      # 프레임 번호(이 연구에서 k 는 프레임당 대체 해독 수)
        axs[1, j].set_xlabel(lab, fontsize=5.8, labelpad=2)
    axs[0, 0].set_ylabel(t('프레임에서 잘라 냄', 'cut from frame'), fontsize=6.0)
    axs[1, 0].set_ylabel(t('Zr 가 본 crop', 'crop seen by Zr'), fontsize=6.0)
    fig.suptitle(t('실시간(cvt=2)에서도 되찾은 책: R0 이 못 읽고 Zr 대체 해독이 위치 확인하며 읽은 책', 'Books recovered by the Zr fallback in live runs (cvt=2; location-verified; R0 missed them)'), fontsize=6.9, y=0.985)
    fig.text(0.5, -0.05, t('S_lru = 정식 13e Zrlru_2, S_rand = 탐색 Zrrand_2(결과를 보고 고른 안, 판정 아님)  ·  f = 영상 프레임 번호  ·  아래 줄 = 위치가 맞은 프레임 수', 'S_lru = official 13e Zrlru_2, S_rand = exploratory Zrrand_2 (chosen after seeing results; not a verdict)  ·  f = video frame index  ·  bottom labels = number of location-verified frames'),
             ha='center', va='top', fontsize=5.6, color=INK2)
    return fig


def main():
    res = pick()
    print(json.dumps({b: dict(arm=d['arm'], k=d['k'], n=d['n']) for b, d in sorted(res.items())}, ensure_ascii=False))
    cr = crops(res)
    for lang in ('ko', 'en'):
        fig = build(cr, lang)
        p = OUT / f'figure_recovered_books_{lang}.png'
        fig.savefig(p, dpi=300, bbox_inches='tight')
        plt.close(fig)
        im = cv2.imread(str(p))
        cv2.imwrite(str(OUT / f'figure_recovered_books_{lang}_bw.png'), cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR))
        print(p, im.shape)


if __name__ == '__main__':
    main()
