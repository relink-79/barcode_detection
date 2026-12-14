#!/usr/bin/env python3
"""E9 9e 논문용 그림: 프레임당 해독 시간(dec)의 단계별 분해 + 지연(lag) 분해. IEEE 2단 한 칸 폭(3.5 in)에서 글자가 읽히고 흑백 인쇄에서도 구분되도록
색 + 무늬(해치) + 값 표기를 함께 쓴다. 값은 results/e9/fig_values.json (exp/e9_analyze.py 가 e9_prof 3회로 계산)에서 읽는다. 보드 측정 없음.
 (위 a) dec 평균을 단계별로 쌓은 가로 막대: 전체 프레임, P95 꼬리 프레임(lag >= 그 회차 P95)
 (아래 b) lag = wait(입력 스레드: 이동량 계산 포함) + qwait(큐 대기) + dec
색: dataviz 스킬 기본 팔레트 슬롯 1~3(파랑 #257de0, 주황 #f47230, 청록 #00b894) + 회색. 검증기(validate_palette.py): CVD·정상 시각 구분 통과, 표면 대비 3:1 미만 경고 →
 값 표기와 해치 무늬를 같이 쓴다(경고가 요구하는 보조 부호화). 글자는 본문 색만 쓴다.
사용: venv-lab/bin/python exp/e9_figure.py [--out results/e9]   → fig_breakdown.{png,pdf}(영어, 논문용), fig_breakdown_ko.{png,pdf}
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--out', default=str(ROOT / 'results/e9'))
a = ap.parse_args()
OUT = Path(a.out)
V = json.load(open(OUT / 'fig_values.json'))
INK, INK2, GRID = '#191919', '#555555', '#e3e3e3'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
BLUE_D = '#164f94'  # 파랑 슬롯의 어두운 단계(흑백 인쇄에서 타일 zxing 을 ROI zxing 과 구분)
ORANGE_L, AQUA_L, GRAY_L = '#fbbf9f', '#86e0cd', '#c4c4c4'
avail = {f.name for f in font_manager.fontManager.ttflist}
W_IN, H_IN = 3.5, 2.8  # IEEE 2단 한 칸 폭


def build(lang):
    en = lang == 'en'
    font = next(n for n in (('DejaVu Sans',) if en else ('Noto Sans CJK KR', 'Noto Sans CJK JP', 'NanumGothic', 'DejaVu Sans')) if n in avail)
    plt.rcParams.update({'font.family': font, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': False, 'font.size': 6.6, 'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK, 'hatch.linewidth': 0.5, 'axes.edgecolor': INK2, 'axes.linewidth': 0.6})
    t = lambda ko, e: e if en else ko
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(W_IN, H_IN), gridspec_kw=dict(height_ratios=[1, 1], hspace=1.2))
    rows = ['all', 'tail']
    ylab = {'all': t('전체\n프레임', 'All\nframes'), 'tail': t('P95 꼬리\n프레임', 'P95-tail\nframes')}
    # (a) dec 단계: (키, 이름, 면색, 해치, 글자색)
    segs = [('gray', t('기타(gray, resize, Otsu 등)', 'Other (gray, resize, Otsu, misc.)'), GRAY_L, '', INK),
            ('tile', t('타일 zxing', 'Tile: zxing'), BLUE_D, '', 'white'),
            ('find_grad', t('ROI 찾기: 기울기', 'ROI search: gradient'), ORANGE, '', INK),
            ('find_box', t('ROI 찾기: 박스', 'ROI search: boxes'), ORANGE_L, '////', INK),
            ('roi_up', t('ROI 확대(x2)', 'ROI: upscale x2'), AQUA_L, '\\\\\\\\', INK),
            ('roi_zx', t('ROI zxing', 'ROI: zxing'), AQUA, '....', INK)]
    vals = {r: dict(V[r]) for r in rows}
    for r in rows:  # 기타 = gray 묶음 + resize/Otsu (아래 find_resize)
        vals[r]['gray'] = V[r]['gray'] + V[r]['find_resize']
        vals[r]['find_grad'], vals[r]['find_box'] = V[r]['find_grad'], V[r]['find_box']
    y = {r: i for i, r in enumerate(reversed(rows))}
    for r in rows:
        left = 0.0
        for key, name, fc, hatch, tc in segs:
            v = vals[r][key]
            ax1.barh(y[r], v, left=left, height=0.62, color=fc, hatch=hatch, edgecolor=INK2, linewidth=0.45, zorder=3)
            if v >= 6.5:
                ax1.text(left + v / 2, y[r], f'{v:.1f}', ha='center', va='center', fontsize=6.2, color=tc, zorder=4,
                         bbox=dict(boxstyle='round,pad=0.12', fc='white' if hatch else 'none', ec='none', alpha=0.85 if hatch else 0))
            left += v
        ax1.text(left + 1.2, y[r], f'{V[r]["dec"]:.1f}', ha='left', va='center', fontsize=6.6, fontweight='bold')
    ax1.set_yticks([y[r] for r in rows])
    ax1.set_yticklabels([ylab[r] for r in rows])
    ax1.set_xlim(0, 124)
    ax1.set_xticks(range(0, 101, 20))
    ax1.set_ylim(-0.55, 1.55)
    ax1.set_xlabel(t('프레임당 해독 시간 dec (ms)', 'Per-frame decode time dec (ms)'), fontsize=6.6, labelpad=1.5)
    ax1.set_title(t('(a) dec 의 단계별 분해', '(a) Decode time (dec) by stage'), loc='left', fontsize=7, pad=3)
    ax1.legend(handles=[Patch(facecolor=fc, edgecolor=INK2, hatch=h, linewidth=0.45, label=n) for _, n, fc, h, _ in segs], loc='upper center', bbox_to_anchor=(0.46, -0.36), ncol=2,
               fontsize=6.0, frameon=False, handlelength=1.6, handleheight=0.9, columnspacing=0.9, labelspacing=0.35, borderaxespad=0)
    # (b) lag 성분
    segs2 = [('wait', t('wait (입력 스레드, 이동량 포함)', 'wait (input thread, incl. motion)'), '#555555', '', 'white'),
             ('qwait', t('qwait (큐 대기)', 'qwait (queue)'), 'white', 'xxxx', INK),
             ('dec', t('dec (위 막대)', 'dec (bar above)'), '#dedede', '', INK)]
    for r in rows:
        left = 0.0
        for key, name, fc, hatch, tc in segs2:
            v = V[r][key]
            ax2.barh(y[r], v, left=left, height=0.62, color=fc, hatch=hatch, edgecolor=INK2, linewidth=0.45, zorder=3)
            if v >= 6.0:
                ax2.text(left + v / 2, y[r], f'{v:.1f}', ha='center', va='center', fontsize=6.2, color=tc, zorder=4)
            left += v
        ax2.text(left + 1.2, y[r], f'{V[r]["lag"]:.1f}', ha='left', va='center', fontsize=6.6, fontweight='bold')
    ax2.set_yticks([y[r] for r in rows])
    ax2.set_yticklabels([ylab[r] for r in rows])
    ax2.set_xlim(0, 124)
    ax2.set_xticks(range(0, 101, 20))
    ax2.set_ylim(-0.55, 1.55)
    ax2.set_xlabel(t('지연 lag (ms)', 'Latency lag (ms)'), fontsize=6.6, labelpad=1.5)
    ax2.set_title(t('(b) lag = wait + qwait + dec', '(b) Latency lag = wait + qwait + dec'), loc='left', fontsize=7, pad=3)
    ax2.legend(handles=[Patch(facecolor=fc, edgecolor=INK2, hatch=h, linewidth=0.45, label=n) for _, n, fc, h, _ in segs2], loc='upper center', bbox_to_anchor=(0.46, -0.36), ncol=2,
               fontsize=6.0, frameon=False, handlelength=1.6, handleheight=0.9, labelspacing=0.35, borderaxespad=0)
    for ax in (ax1, ax2):
        ax.grid(axis='x', color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis='both', length=2, width=0.5, labelsize=6.4, pad=1.5)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.945, bottom=0.215)
    name = 'fig_breakdown' if en else 'fig_breakdown_ko'
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, facecolor='white')
    plt.close(fig)
    return name


for lg in ('en', 'ko'):
    print('wrote', build(lg))
