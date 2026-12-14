"""논문용 그림 4개를 만든다(한국어 ko / 영어 en, PNG + PDF + SVG). 보드 측정 없음, 기존 결과와 영상에서만 그린다.

  fig1  전체 파이프라인 흐름도
  fig2  nd9 혼합 읽기(타일 + ROI): 영상의 실제 프레임 위에 타일 경계, ROI 박스, 읽힌 바코드 중심을 표시
  fig3  오배가 후보(LIS): E7 라이브 결과(e7_mot rep1)의 실제 관측으로 서가 두 곳의 '관측 위치 대 청구기호 순위'
  fig4  개선 경로: Recall 대 지연 P95 (목표 영역 표시)

사용: venv-lab/bin/python exp/make_figures.py [fig1 fig2 fig3 fig4] [--frame 4180] [--out results/figures]
fig3 의 청구기호 키 ckey 는 order_eval.py / shelf_assign.py 와 같은 규칙을 복사했다(그 파일들은 import 시 인자를 파싱한다).
복사본이 어긋나지 않도록 fig3 은 계산한 LIS 후보가 shelf.json 의 후보와 같은지 확인하고, 다르면 멈춘다.
색: dataviz 스킬의 기본 팔레트 슬롯 1~3(파랑 #257de0, 주황 #f47230, 청록 #00b894). 글자는 항상 본문 색을 쓴다.
"""
import argparse
import bisect
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
CATALOG = BENCH.parent / 'barcode-reader/csv/4층 책 리스트.xlsx'
LIVE = BENCH / 'results/e7/live/rep1-20261213-024402'
SPEC = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10'

INK, INK2, GRID = '#191919', '#666666', '#e3e3e3'
BLUE, ORANGE, AQUA, GRAY = '#257de0', '#f47230', '#00b894', '#8a8a8a'
BLUE_L, ORANGE_L, GRAY_L = '#e8f1fc', '#fdeee6', '#f4f4f4'

ap = argparse.ArgumentParser()
ap.add_argument('figs', nargs='*', default=['fig1', 'fig2', 'fig3', 'fig4'])
ap.add_argument('--frame', type=int, default=4180, help='fig2 에 쓸 영상 프레임 번호')
ap.add_argument('--out', default=str(BENCH / 'results/figures'))
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

avail = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(n for n in ('Noto Sans CJK KR', 'Noto Sans CJK JP', 'NanumGothic', 'DejaVu Sans') if n in avail)
plt.rcParams.update({'font.family': FONT, 'pdf.fonttype': 42, 'svg.fonttype': 'path', 'axes.unicode_minus': False,
                     'font.size': 8, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2})


def save(fig, name, lang):
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT / f'{name}_{lang}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('saved', OUT / f'{name}_{lang}.png')


# ------------------------------------------------------------------ fig1
BOX_FS = 7.4


def box(ax, x, y, w, h, text, fc, ec, fs=None, bold_first=True):
    fs = fs or BOX_FS
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec=ec, lw=1.0, zorder=2))
    lines = text.split('\n')
    n = len(lines)
    step = 2.7
    y0 = y + h / 2 + (n - 1) * step / 2
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y0 - i * step, ln, ha='center', va='center', fontsize=fs + (0.6 if i == 0 and bold_first else 0),
                fontweight='bold' if i == 0 and bold_first else 'normal', color=INK, zorder=3)


def arrow(ax, p, q, style='-|>', rad=0.0, ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, lw=1.0, color=INK2, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}', zorder=1, shrinkA=0, shrinkB=0))


def fig1(lang):
    global BOX_FS
    BOX_FS = 7.4 if lang == 'ko' else 6.7
    t = (lambda ko, en: ko) if lang == 'ko' else (lambda ko, en: en)
    fig, ax = plt.subplots(figsize=(7.2, 3.55))
    ax.set_xlim(0, 100), ax.set_ylim(0, 49), ax.axis('off'), ax.set_aspect('equal')
    ax.add_patch(FancyBboxPatch((0.3, 15.2), 99.4, 33.3, boxstyle='round,pad=0,rounding_size=1.5', fc='none', ec=GRID, lw=1.2, ls=(0, (4, 3))))
    ax.add_patch(FancyBboxPatch((0.3, 0.3), 99.4, 12.7, boxstyle='round,pad=0,rounding_size=1.5', fc='none', ec=GRID, lw=1.2, ls=(0, (4, 3))))
    ax.text(1.5, 47, t('실시간 구간 (Jetson Orin, 30 fps, 약 7.4 W)', 'Real-time stage (Jetson Orin, 30 fps, ~7.4 W)'), fontsize=7.6, color=INK2, va='center')
    ax.text(1.8, 6.6, t('후처리\n(오프라인 계산 가능)', 'Post-processing\n(can run offline)'), fontsize=7.6, color=INK2, va='center', linespacing=1.4)
    yA, hA = 30.0, 13.0
    box(ax, 1.5, yA, 13, hA, t('영상 입력\n30 fps\n1920×1080', 'Video input\n30 fps\n1920×1080'), BLUE_L, BLUE)
    box(ax, 18.5, yA, 17, hA, t('입력 스레드\n도착 시각 tcap\n최신 프레임 1장만', 'Input thread\narrival time tcap\nlatest frame only'), BLUE_L, BLUE)
    box(ax, 38.5, yA, 16, hA, t('작업 큐 (길이 4)\n가득 차면 가장\n오래된 작업 버림', 'Job queue (4)\ndrops the oldest\nwhen full'), BLUE_L, BLUE)
    box(ax, 57.5, yA, 20, hA, t('해독 워커 ×3\n타일 + ROI 읽기\n(Code128, YOLO 없음)', 'Decode workers ×3\ntile + ROI reading\n(Code128, no YOLO)'), BLUE_L, BLUE)
    box(ax, 81.5, yA, 17, hA, t('관측 기록\n코드, 프레임 k,\n중심 (cx, cy)', 'Observations\ncode, frame k,\ncentre (cx, cy)'), ORANGE_L, ORANGE)
    yM = 17.0
    box(ax, 18.5, yM, 17, 10.0, t('화면 이동량\n480×270 위상 상관\n누적 cum[k]', 'Camera motion\nphase corr. 480×270\ncumulative cum[k]'), ORANGE_L, ORANGE)
    yB, hB = 1.6, 8.0
    box(ax, 18.5, yB, 17, hB, t('world-x 변환\ncx − cum[k]', 'World-x\ncx − cum[k]'), GRAY_L, GRAY, bold_first=True)
    box(ax, 39.5, yB, 18, hB, t('서가 배정\n라벨 = 구간 시작점', 'Shelf assignment\nlabel = shelf start'), GRAY_L, GRAY)
    box(ax, 61.5, yB, 18, hB, t('순서 평가\n청구기호 순위 → LIS', 'Order check\ncall-no. rank → LIS'), GRAY_L, GRAY)
    box(ax, 83.5, yB, 15, hB, t('출력\n오배가 후보', 'Output\nmisplaced books'), GRAY_L, GRAY)
    for a, b in ((14.5, 18.5), (35.5, 38.5), (54.5, 57.5), (77.5, 81.5)):
        arrow(ax, (a, yA + hA / 2), (b, yA + hA / 2))
    arrow(ax, (27, yA), (27, yM + 10.0))                                   # 입력 스레드 → 이동량
    arrow(ax, (27, yM), (27, yB + hB))                                     # 이동량 → world-x
    ax.plot([90, 90], [yA, 14.1], color=INK2, lw=1.0, zorder=1), ax.plot([90, 32], [14.1, 14.1], color=INK2, lw=1.0, zorder=1)
    arrow(ax, (32, 14.1), (32, yB + hB))                                   # 관측 → world-x
    for a, b in ((35.5, 39.5), (57.5, 61.5), (79.5, 83.5)):
        arrow(ax, (a, yB + hB / 2), (b, yB + hB / 2))
    # 범례
    ly = 25.2
    for i, (fc, ec, lab) in enumerate(((BLUE_L, BLUE, t('기존 nd9', 'existing nd9')), (ORANGE_L, ORANGE, t('E7에서 추가', 'added in E7')),
                                       (GRAY_L, GRAY, t('후처리 (YOLO 경로와 같은 규칙)', 'post-processing (same rules as YOLO path)')))):
        yy = ly - i * 3.4
        ax.add_patch(Rectangle((42, yy - 1.0), 3.0, 2.0, fc=fc, ec=ec, lw=1.0))
        ax.text(46.5, yy, lab, fontsize=7.4, va='center')
    save(fig, 'fig1_pipeline', lang)


# ------------------------------------------------------------------ fig2
def fig2(lang):
    import cv2
    sys.path.insert(0, str(HERE))
    from nd import NDPipeline
    t = (lambda ko, en: ko) if lang == 'ko' else (lambda ko, en: en)
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    assert ok, f'프레임 {args.frame} 을 못 읽음'
    H, W = frame.shape[:2]
    pl = NDPipeline(SPEC, W, H)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    tiles = pl._grid(0, H, 0, W, pl.rows, pl.cols)
    ft = pl._run(pl._tiles(gray))
    boxes = pl._rois_cpu(gray)
    ctrs = [v for v in ft.values() if v]
    skipped = [b for b in boxes if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for cx, cy in ctrs)]
    kept = [b for b in boxes if b not in skipped]
    fr = pl._run([(gray[y1:y2, x1:x2], o, pl.rchains, x1, y1) for x1, y1, x2, y2, o in kept])
    new = {k: v for k, v in fr.items() if k not in ft and v}
    hit = [b for b in kept if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for cx, cy in new.values())]
    miss = [b for b in kept if b not in hit]
    print(f'fig2 frame {args.frame}: tile {len(ft)}, ROI boxes {len(boxes)} (skipped {len(skipped)}, decoded {len(kept)}, hit {len(hit)}), ROI new {len(new)}')
    fig, ax = plt.subplots(figsize=(7.2, 4.35))
    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ax.set_xlim(0, W), ax.set_ylim(H, 0), ax.axis('off')
    halo = [pe.withStroke(linewidth=2.4, foreground='white')]
    for i, (y0, y1, x0, x1) in enumerate(tiles):                           # 타일 경계(겹침 포함)
        ax.add_patch(Rectangle((x0 + 3, y0 + 3), x1 - x0 - 6, y1 - y0 - 6, fc='none', ec=BLUE, lw=1.6, ls=(0, (6, 4)), zorder=3))
        ax.text(x0 + 18, y0 + 30, t(f'타일 {i + 1}', f'Tile {i + 1}'), color='white', fontsize=8, fontweight='bold', va='top', zorder=6,
                bbox=dict(boxstyle='round,pad=0.25', fc=BLUE, ec='none'))
    for b in miss:                                                         # ROI: 읽었지만 코드 없음
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fc='none', ec='white', lw=0.7, alpha=0.75, zorder=4))
    for b in skipped:                                                      # ROI: 타일이 이미 읽어서 건너뜀
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fc='none', ec=GRAY, lw=1.3, ls=(0, (2, 2)), zorder=5, path_effects=halo))
    for b in hit:                                                          # ROI: 타일이 못 읽은 코드를 읽음
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fc='none', ec=ORANGE, lw=1.8, zorder=5, path_effects=halo))
    for (f, txt), (cx, cy) in ft.items():                                  # 타일이 읽은 바코드 중심
        ax.plot(cx, cy, 'o', ms=8, mfc=BLUE, mec='white', mew=1.6, zorder=7)
    for (f, txt), (cx, cy) in new.items():                                 # ROI 가 추가로 읽은 바코드 중심
        ax.plot(cx, cy, 'D', ms=8, mfc=ORANGE, mec='white', mew=1.6, zorder=7)
    handles = [plt.Line2D([], [], marker='o', ls='', mfc=BLUE, mec='white', ms=8, label=t(f'타일이 읽은 바코드 ({len(ft)}개)', f'barcodes read by tiles ({len(ft)})')),
               plt.Line2D([], [], marker='D', ls='', mfc=ORANGE, mec='white', ms=8, label=t(f'ROI가 추가로 읽은 바코드 ({len(new)}개)', f'barcodes added by ROI ({len(new)})')),
               Rectangle((0, 0), 1, 1, fc='none', ec=ORANGE, lw=1.8, label=t('코드를 읽은 ROI', 'ROI that decoded a code')),
               Rectangle((0, 0), 1, 1, fc='none', ec='#555555', lw=1.3, ls=(0, (2, 2)), label=t(f'건너뛴 ROI ({len(skipped)}개, 타일이 이미 읽음)', f'skipped ROI ({len(skipped)}, already read by tile)')),
               Rectangle((0, 0), 1, 1, fc='none', ec='#555555', lw=0.7, label=t(f'읽었지만 코드 없음 ({len(miss)}개)', f'decoded, no code ({len(miss)})'))]
    leg = ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=7.4, frameon=False, handlelength=1.8, columnspacing=1.6)
    for h in leg.legend_handles:
        pass
    save(fig, 'fig2_hybrid_reader', lang)


# ------------------------------------------------------------------ fig3
CONS = 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ'


def ckey(call):  # order_eval.py 와 같은 규칙(복사)
    tk = call.split()
    cls = float(re.match(r'[\d.]+', tk[0]).group()) if tk and re.match(r'[\d.]+', tk[0]) else 1e9
    rest = ' '.join(tk[1:])
    m = re.match(r'([^\d\s])(\d+)([^\s\d]*)(\d*)', rest)
    letter = CONS.find(m.group(1)) if m and m.group(1) in CONS else (100 + ord(m.group(1)[0]) if m else 999)
    num = float('0.' + m.group(2)) if m else 0
    v, c, yr = re.search(r'v\.\s*(\d+)(?:-(\d+))?', rest), re.search(r'c\.\s*(\d+)', rest), re.search(r'\b(1[89]\d\d|20\d\d)\b', rest)
    return (cls, letter, num, m.group(3) if m else '', int(m.group(4)) if m and m.group(4) else 0, int(yr.group(1)) if yr else 0,
            int(v.group(1)) if v else 0, int(v.group(2) or 0) if v else 0, int(c.group(1)) if c else 1)


def lis_keep(seq):  # order_eval.py 와 같은 O(n log n) LIS
    tails, tidx, prev = [], [], [-1] * len(seq)
    for i, v in enumerate(seq):
        j = bisect.bisect_left(tails, v)
        if j == len(tails):
            tails.append(v), tidx.append(i)
        else:
            tails[j] = v
            tidx[j] = i
        prev[i] = tidx[j - 1] if j else -1
    keep, i = set(), tidx[-1] if tidx else -1
    while i >= 0:
        keep.add(i)
        i = prev[i]
    return keep


def fig3(lang):
    from openpyxl import load_workbook
    t = (lambda ko, en: ko) if lang == 'ko' else (lambda ko, en: en)
    cat = {}
    for r in load_workbook(CATALOG, read_only=True, data_only=True).worksheets[0].iter_rows(min_row=2, values_only=True):
        if r[1]:
            cat[str(r[1]).strip()] = dict(seq=r[0], call=str(r[8] or ''))
    sj = json.load(open(LIVE / 'shelf.json'))
    books = sj['books']
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15), sharey=False)
    for ax, sh, lab in zip(axes, ('4F-1-A-1-F', '4F-1-A-3-F'), ('4F-1-A-1', '4F-1-A-3')):
        bs = sorted((c for c, b in books.items() if b['shelf'] == sh and c in cat), key=lambda c: books[c]['wx'])
        rank = {c: i + 1 for i, c in enumerate(sorted(bs, key=lambda c: ckey(cat[c]['call'])))}
        keep = lis_keep([rank[c] for c in bs])
        cand = [bs[i] for i in range(len(bs)) if i not in keep]
        assert sorted(cand) == sorted(sj['shelves'][sh]['candidates']), (sh, cand, sj['shelves'][sh]['candidates'])  # 복사본이 원본과 같은 후보를 내는지
        xs = np.array([books[c]['wx'] for c in bs])
        xs = (xs - xs.min()) / 1000.0
        ys = np.array([rank[c] for c in bs])
        inl = np.array([i in keep for i in range(len(bs))])
        ax.plot([0, xs.max()], [1, len(bs)], color=GRID, lw=1.0, zorder=1)
        ax.scatter(xs[inl], ys[inl], s=22, c=BLUE, edgecolors='white', linewidths=0.7, zorder=3, label=t(f'LIS 안, 제자리 ({inl.sum()}권)', f'inside LIS, in place ({inl.sum()})'))
        if (~inl).any():
            ax.scatter(xs[~inl], ys[~inl], s=34, c=ORANGE, edgecolors='white', linewidths=0.7, zorder=4, label=t(f'후보 ({(~inl).sum()}권)', f'candidates ({(~inl).sum()})'))
        ax.set_title(t(f'서가 {lab}: 읽은 {len(bs)}권, 후보 {len(cand)}권', f'Shelf {lab}: {len(bs)} books read, {len(cand)} candidates'), fontsize=8.2, loc='left')
        ax.set_xlabel(t('관측 위치 world-x (×1000 px) →', 'observed position world-x (×1000 px) →'))
        ax.grid(color=GRID, lw=0.6), ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color('#bbbbbb')
        ax.set_ylim(0, len(bs) + 2), ax.set_xlim(-0.4, xs.max() + (3.0 if sh == '4F-1-A-3-F' else 0.7))
        known = t('0372674\n(눈으로 확인된 오배가)', '0372674\n(visually confirmed)')
        offs = {'0372674': (0.35, 0.0, 'left', known), '0745647': (0.0, 3.4, 'center', None), '0773946': (0.4, -2.2, 'left', None),
                '0780937': (0.4, 1.2, 'left', None), '0190617': (-0.9, 6.0, 'right', None), '0331481': (0.7, -5.5, 'left', None)}
        for c in cand:
            i = bs.index(c)
            if sh == '4F-1-A-3-F':
                dx, dy, ha, txt = offs[c]
                ax.annotate(txt or c, (xs[i], ys[i]), (xs[i] + dx, ys[i] + dy), fontsize=6.8, color=INK, va='center', ha=ha,
                            arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6, shrinkA=1, shrinkB=3))
        ax.legend(loc='upper left', fontsize=7.2, frameon=False, handletextpad=0.3, borderaxespad=0.2)
    axes[0].set_ylabel(t('청구기호 순위 (서가 안) →', 'call-number rank within shelf →'))
    fig.tight_layout(w_pad=2.0)
    save(fig, 'fig3_order_lis', lang)


# ------------------------------------------------------------------ fig4
# (이름, Recall %, P95 ms, fps, 전력 W, 분류) — summary_results_20261211.md 2-1절 표와 nd_stageB3_summary.txt 의 값
PTS = [
    ('direct_tile2', 76.1, 65, 29.0, 5.7, 'single'),
    ('nd2_up2', 88.3, 105, 14.4, 6.3, 'single'),
    ('nd6_tile_up2_c128', 92.4, 72, 30.0, 7.2, 'single'),
    ('nd6_tile_rawup2_c128', 93.0, 100, 30.0, 7.6, 'single'),
    ('nd6_roi_multi', 93.5, 331, 29.9, 7.5, 'single'),
    ('nd8_hyb_tile_roiup2', 94.4, 237, 30.0, 7.9, 'hybrid'),
    ('nd8_hyb_tileup2_roiup2_skip', 95.7, 264, 30.0, 7.9, 'hybrid'),
    ('nd8_hyb_tile_roiup2_rm10_skip', 94.4, 91, 30.0, 7.2, 'hybrid'),
    ('nd9_hyb_row2_rm10', 94.4, 84, 30.0, 7.1, 'hybrid'),
    ('nd9_hyb_tile_rm5_asp15', 94.0, 83, 30.0, 7.1, 'hybrid'),
    ('trt_fp16 (yolom 960)', 94.1, 314, 13.9, 12.6, 'dnn'),
]


def fig4(lang):
    t = (lambda ko, en: ko) if lang == 'ko' else (lambda ko, en: en)
    style = {'single': dict(c=GRAY, marker='o'), 'hybrid': dict(c=BLUE, marker='o'), 'dnn': dict(c=ORANGE, marker='s')}
    fig, (aa, ab) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw=dict(width_ratios=[1.12, 1]))
    pts = {p[0]: p for p in PTS}

    def frame(ax, xl, yl):
        ax.grid(color=GRID, lw=0.6), ax.set_axisbelow(True)
        for s_ in ('top', 'right'):
            ax.spines[s_].set_visible(False)
        for s_ in ('left', 'bottom'):
            ax.spines[s_].set_color('#bbbbbb')
        ax.set_xlim(*xl), ax.set_ylim(*yl)
        ax.set_xlabel(t('지연 P95 (ms), 작을수록 좋음 →', 'latency P95 (ms), lower is better →'))

    def dots(ax, names):
        for n in names:
            _, rec, p95, fps, w, kind = pts[n]
            ax.scatter(p95, rec, s=40, edgecolors='white', linewidths=0.9, zorder=4, **style[kind])

    def lab(ax, n, xy, ha, text=None, leader=True):
        _, rec, p95, fps, w, kind = pts[n]
        ax.annotate(text or n, (p95, rec), xy, fontsize=6.8, ha=ha, va='center', color=INK, zorder=6,
                    arrowprops=dict(arrowstyle='-', color=INK2, lw=0.5, shrinkA=1, shrinkB=3) if leader else None)

    # (a) 개선 경로 전체
    frame(aa, (0, 350), (74, 98.2))
    aa.add_patch(Rectangle((0, 94), 100, 4.2, fc=AQUA, alpha=0.14, ec='none', zorder=0))
    aa.plot([100, 100], [74, 94], color=AQUA, lw=1.0, ls=(0, (4, 3)), zorder=1), aa.plot([0, 100], [94, 94], color=AQUA, lw=1.0, ls=(0, (4, 3)), zorder=1)
    aa.add_patch(Rectangle((60, 91.9), 75, 3.5, fc='none', ec='#888888', lw=0.8, ls=(0, (3, 2)), zorder=2))
    aa.text(138, 93.6, '(b)', fontsize=7.4, ha='left', va='center', color=INK2)
    dots(aa, list(pts))
    lab(aa, 'direct_tile2', (78, 76.1), 'left', leader=False)
    lab(aa, 'nd2_up2', (120, 88.3), 'left', 'nd2_up2\n(14.4 fps)', leader=False)
    lab(aa, 'nd6_roi_multi', (346, 96.1), 'right', 'nd6_roi_multi', leader=True)
    lab(aa, 'nd8_hyb_tile_roiup2', (228, 91.0), 'right', 'nd8_hyb_tile_roiup2')
    lab(aa, 'nd8_hyb_tileup2_roiup2_skip', (268, 97.0), 'right', 'nd8_hyb_tileup2_roiup2_skip\n(95.7%)')
    lab(aa, 'trt_fp16 (yolom 960)', (330, 88.9), 'right', 'trt_fp16 (yolom 960)\n13.9 fps, 12.6 W')
    aa.set_ylabel(t('Book Recall (%), 높을수록 좋음 →', 'book recall (%), higher is better →'))
    aa.set_title(t('(a) 개선 경로 전체', '(a) full improvement path'), fontsize=8.2, loc='left')

    # (b) 확대
    frame(ab, (60, 135), (91.9, 95.4))
    ab.add_patch(Rectangle((60, 94), 40, 1.4, fc=AQUA, alpha=0.14, ec='none', zorder=0))
    ab.plot([100, 100], [91.9, 94], color=AQUA, lw=1.0, ls=(0, (4, 3)), zorder=1), ab.plot([60, 100], [94, 94], color=AQUA, lw=1.0, ls=(0, (4, 3)), zorder=1)
    dots(ab, ['nd6_tile_up2_c128', 'nd6_tile_rawup2_c128', 'nd8_hyb_tile_roiup2_rm10_skip', 'nd9_hyb_row2_rm10', 'nd9_hyb_tile_rm5_asp15'])
    ab.plot([95, 111], [94.4, 94.4], color=BLUE, lw=1.4, zorder=3, solid_capstyle='butt')
    ab.scatter(101.2, 94.4, s=46, facecolors='white', edgecolors=BLUE, linewidths=1.6, zorder=5)
    lab(ab, 'nd9_hyb_row2_rm10', (62, 95.05), 'left')
    lab(ab, 'nd8_hyb_tile_roiup2_rm10_skip', (92, 95.22), 'left')
    lab(ab, 'nd9_hyb_tile_rm5_asp15', (62, 93.5), 'left')
    lab(ab, 'nd6_tile_up2_c128', (75, 92.4), 'left', leader=False)
    lab(ab, 'nd6_tile_rawup2_c128', (103, 93.0), 'left', 'nd6_tile_rawup2_c128', leader=False)
    ab.annotate(t('E7: nd9 + 좌표 + 이동량\nP95 95~111 (평균 101)', 'E7: nd9 + coordinates + motion\nP95 95–111 (mean 101)'), (106, 94.4), (104, 93.62), fontsize=6.8, ha='left', va='center',
                color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.5, shrinkA=1, shrinkB=3))
    ab.set_title(t('(b) 확대: 목표 영역 부근', '(b) zoom near the target'), fontsize=8.2, loc='left')

    handles = [Rectangle((0, 0), 1, 1, fc=AQUA, alpha=0.3, ec=AQUA, lw=1.0, label=t('목표 영역 (Recall ≥ 94%, P95 ≤ 100 ms)', 'target region (recall ≥ 94%, P95 ≤ 100 ms)')),
               plt.Line2D([], [], marker='o', ls='', mfc=GRAY, mec='white', ms=7, label=t('non-DNN 단일·조합 (nd1~nd6)', 'non-DNN single / combined (nd1–nd6)')),
               plt.Line2D([], [], marker='o', ls='', mfc=BLUE, mec='white', ms=7, label=t('non-DNN 혼합 (nd8, nd9)', 'non-DNN hybrid (nd8, nd9)')),
               plt.Line2D([], [], marker='s', ls='', mfc=ORANGE, mec='white', ms=7, label='DNN (TensorRT YOLO)'),
               plt.Line2D([], [], marker='o', ls='', mfc='white', mec=BLUE, mew=1.5, ms=7, label=t('E7 (실시간 이동량 포함)', 'E7 (with real-time motion)'))]
    fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=7.2, frameon=False, handletextpad=0.5, bbox_to_anchor=(0.5, -0.12), columnspacing=2.0)
    fig.tight_layout(w_pad=2.0)
    save(fig, 'fig4_tradeoff', lang)


for name in args.figs:
    for lang in ('ko', 'en'):
        globals()[name](lang)
