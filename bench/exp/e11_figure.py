#!/usr/bin/env python3
"""E11 11d 전후 비교 그림 (E9 fig_breakdown 과 같은 형식): IEEE 2단 한 칸 폭(3.5 in), 색 + 무늬(해치) + 값 표기를 함께 써서 흑백 인쇄에서도 구분된다. 보드 측정 없음.
 (a) dec 의 단계별 분해: 위 두 줄 = E9 e9_prof(한 스레드 순차, 단계 합), 아래 두 줄 = E11 e11_prof(mfsx). E11 막대는 크리티컬 패스 구간(gray, max(타일, 찾기), skipcov, max(워커 ROI, 보조 ROI))을 같은 범주로 쌓은 것이라
     막대 길이 = dec. 보조 스레드가 겹쳐서 숨긴 시간(min 쪽)은 그 막대 바로 아래 얇은 빗금 막대로 따로 그린다(합산하지 않음).
 (b) lag = wait + qwait + dec.
값: results/e9/fig_values.json (exp/e9_analyze.py), results/e11/prof/fig_values_e11.json (exp/e11_prof.py). 색은 e9_figure.py 와 같은 팔레트.
사용: venv-lab/bin/python exp/e11_figure.py [--out results/e11/prof]  → fig_before_after.{png,pdf}(영어, 논문용), fig_before_after_ko.{png,pdf}, *_bw.png(흑백 확인용 회색조)
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--out', default=str(ROOT / 'results/e11/prof'))
ap.add_argument('--e9', default=str(ROOT / 'results/e9/fig_values.json'))
ap.add_argument('--e11', default=None)
a = ap.parse_args()
OUT = Path(a.out)
V9 = json.load(open(a.e9))
V11 = json.load(open(a.e11 or OUT / 'fig_values_e11.json'))
INK, INK2, GRID = '#191919', '#555555', '#e3e3e3'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
BLUE_D = '#164f94'
ORANGE_L, AQUA_L, GRAY_L = '#fbbf9f', '#86e0cd', '#c4c4c4'
avail = {f.name for f in font_manager.fontManager.ttflist}
W_IN, H_IN = 3.5, 3.9


def build(lang):
    en = lang == 'en'
    font = next(n for n in (('DejaVu Sans',) if en else ('Noto Sans CJK KR', 'Noto Sans CJK JP', 'NanumGothic', 'DejaVu Sans')) if n in avail)
    plt.rcParams.update({'font.family': font, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': False, 'font.size': 6.6, 'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK, 'hatch.linewidth': 0.5, 'axes.edgecolor': INK2, 'axes.linewidth': 0.6})
    t = lambda ko, e: e if en else ko
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(W_IN, H_IN), gridspec_kw=dict(height_ratios=[1.35, 1], hspace=1.25))
    segs = [('gray', t('기타(gray, resize, Otsu 등)', 'Other (gray, resize, Otsu, misc.)'), GRAY_L, '', INK),
            ('tile', t('타일 zxing', 'Tile: zxing'), BLUE_D, '', 'white'),
            ('find_grad', t('ROI 찾기: 기울기', 'ROI search: gradient'), ORANGE, '', INK),
            ('find_box', t('ROI 찾기: 박스', 'ROI search: boxes'), ORANGE_L, '////', INK),
            ('roi_up', t('ROI 확대(x2)', 'ROI: upscale x2'), AQUA_L, '\\\\\\\\', INK),
            ('roi_zx', t('ROI zxing', 'ROI: zxing'), AQUA, '....', INK)]

    def vals(src, tag):
        v = dict(src[tag])
        v['gray'] = src[tag]['gray'] + src[tag]['find_resize']  # E9 그림과 같이 기타 = gray 묶음 + resize/Otsu
        return v
    # 행: (키, 라벨, 값, y, 숨긴 시간 막대를 그리는가)
    rows = [('e9all', t('E9 nd9 전체', 'E9 nd9 all'), vals(V9, 'all'), 7.0, False),
            ('e9tail', t('E9 nd9 꼬리', 'E9 nd9 tail'), vals(V9, 'tail'), 6.0, False),
            ('e11all', t('E11 mfsx 전체', 'E11 mfsx all'), vals(V11, 'all'), 4.3, True),
            ('e11tail', t('E11 mfsx 꼬리', 'E11 mfsx tail'), vals(V11, 'tail'), 2.5, True)]
    for key, lb, v, y, hid in rows:
        left = 0.0
        for k, name, fc, hatch, tc in segs:
            x = v[k]
            ax1.barh(y, x, left=left, height=0.62, color=fc, hatch=hatch, edgecolor=INK2, linewidth=0.45, zorder=3)
            if x >= 6.5:
                ax1.text(left + x / 2, y, f'{x:.1f}', ha='center', va='center', fontsize=6.2, color=tc, zorder=4,
                         bbox=dict(boxstyle='round,pad=0.12', fc='white' if hatch else 'none', ec='none', alpha=0.85 if hatch else 0))
            left += x
        ax1.text(left + 1.2, y, f'{v["dec"]:.1f}', ha='left', va='center', fontsize=6.6, fontweight='bold')
        if hid:  # 겹쳐서 숨긴 시간: 합산하지 않고 따로(막대 바로 아래)
            h = V11['all' if key == 'e11all' else 'tail']['hidden']
            ax1.barh(y - 0.55, h, left=0, height=0.3, color='white', hatch='++', edgecolor='#8a8a8a', linewidth=0.45, zorder=3)
            ax1.text(h + 1.2, y - 0.55, f'+{h:.1f}', ha='left', va='center', fontsize=6.0, color=INK2)
            u = V11['all' if key == 'e11all' else 'tail']['unexpl_pct']  # 설명되지 않는 몫 = 1 − (크리티컬 패스 합 / dec) (계획서 9-10절). 막대의 기타 칸에 들어 있다
            ax1.annotate(t(f'미설명 {u:.1f}%', f'unexpl. {u:.1f}%'), xy=(left + 1.2, y), xytext=(22, 0), textcoords='offset points', ha='left', va='center', fontsize=5.6, color=INK2)
    ax1.set_yticks([r[3] for r in rows])
    ax1.set_yticklabels([r[1] for r in rows])
    ax1.set_xlim(0, 124)
    ax1.set_xticks(range(0, 101, 20))
    ax1.set_ylim(1.5, 7.5)
    ax1.axhline(5.15, color=GRID, linewidth=0.8, zorder=1)  # 전/후 구분선
    ax1.set_xlabel(t('프레임당 해독 시간 dec (ms)', 'Per-frame decode time dec (ms)'), fontsize=6.6, labelpad=1.5)
    ax1.set_title(t('(a) dec 의 단계별 분해 (E11 은 크리티컬 패스)', '(a) dec by stage (E11: critical path)'), loc='left', fontsize=7, pad=3)
    handles = [Patch(facecolor=fc, edgecolor=INK2, hatch=h, linewidth=0.45, label=n) for _, n, fc, h, _ in segs]
    handles.append(Patch(facecolor='white', edgecolor='#8a8a8a', hatch='++', linewidth=0.45, label=t('보조 스레드가 숨긴 시간(막대 아래)', 'Hidden by helper (below bar)')))
    ax1.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.36, -0.27), ncol=2, fontsize=5.6, frameon=False, handlelength=1.6, handleheight=0.9, columnspacing=0.9, labelspacing=0.35, borderaxespad=0)
    # (b) lag 성분
    segs2 = [('wait', t('wait (입력 스레드, 이동량 포함)', 'wait (input thread, incl. motion)'), '#555555', '', 'white'),
             ('qwait', t('qwait (큐 대기)', 'qwait (queue)'), 'white', 'xxxx', INK),
             ('dec', t('dec (위 막대)', 'dec (bar above)'), '#dedede', '', INK)]
    ys2 = {'e9all': 3.0, 'e9tail': 2.0, 'e11all': 0.6, 'e11tail': -0.4}
    for key, lb, v, y, hid in rows:
        y = ys2[key]
        left = 0.0
        for k, name, fc, hatch, tc in segs2:
            x = v[k]
            ax2.barh(y, x, left=left, height=0.62, color=fc, hatch=hatch, edgecolor=INK2, linewidth=0.45, zorder=3)
            if x >= 6.0:
                ax2.text(left + x / 2, y, f'{x:.1f}', ha='center', va='center', fontsize=6.2, color=tc, zorder=4)
            left += x
        ax2.text(left + 1.2, y, f'{v["lag"]:.1f}', ha='left', va='center', fontsize=6.6, fontweight='bold')
    ax2.set_yticks(list(ys2.values()))
    ax2.set_yticklabels([r[1] for r in rows])
    ax2.set_xlim(0, 124)
    ax2.set_xticks(range(0, 101, 20))
    ax2.set_ylim(-0.9, 3.5)
    ax2.axhline(1.5, color=GRID, linewidth=0.8, zorder=1)
    ax2.set_xlabel(t('지연 lag (ms)', 'Latency lag (ms)'), fontsize=6.6, labelpad=1.5)
    ax2.set_title(t('(b) lag = wait + qwait + dec', '(b) Latency lag = wait + qwait + dec'), loc='left', fontsize=7, pad=3)
    ax2.legend(handles=[Patch(facecolor=fc, edgecolor=INK2, hatch=h, linewidth=0.45, label=n) for _, n, fc, h, _ in segs2], loc='upper center', bbox_to_anchor=(0.36, -0.36), ncol=2,
               fontsize=5.6, frameon=False, handlelength=1.6, handleheight=0.9, labelspacing=0.35, borderaxespad=0)
    for ax in (ax1, ax2):
        ax.grid(axis='x', color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis='both', length=2, width=0.5, labelsize=6.2, pad=1.5)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    fig.subplots_adjust(left=0.215, right=0.985, top=0.95, bottom=0.2)
    fig.text(0.03, 0.008, t('E11 막대의 "기타"에는 미설명 몫(= 1 − 크리티컬 패스 / dec)이 들어 있다.\n단계별 수치는 이 몫 범위 안의 근사다.', 'In E11 bars, "Other" includes the unexplained share (unexpl. = 1 − critical path / dec).\nStage values are approximate within this share.'),
             fontsize=5.4, color=INK2, ha='left', va='bottom', linespacing=1.15)
    name = 'fig_before_after' if en else 'fig_before_after_ko'
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, facecolor='white')
    plt.close(fig)
    Image.open(OUT / f'{name}.png').convert('L').save(OUT / f'{name}_bw.png')  # 흑백 확인용 회색조 (논문 본문에는 쓰지 않는다)
    return name


for lg in ('en', 'ko'):
    print('wrote', build(lg))
