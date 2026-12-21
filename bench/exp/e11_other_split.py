# "기타" 칸 분해: 그림 값 계산(e11_prof.py load)과 같은 식을 다시 써서 기타를 성분별로 나눈다 (읽기 전용)
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path('/home/jetson/cho/bench')
dirs = sorted((ROOT / 'results/exp/e11_prof').glob('rep*/'))
fr_all = []
for d in dirs:
    fp = pd.read_csv(d / 'frames_prof.csv'); fr = pd.read_csv(d / 'frames.csv')
    m = fr.merge(fp, on='k', how='inner', suffixes=('', '_p')).sort_values('k').reset_index(drop=True)
    w = lambda c: m[c]
    m['p_tile_find'] = np.maximum(w('tile_w'), w('roi_find_w'))
    m['p_roi'] = np.maximum(w('rdec_w_w'), w('rdec_a_w'))
    m['crit'] = w('gray_w') + m.p_tile_find + w('skipcov_w') + m.p_roi
    m['find_crit'] = w('roi_find_w') > w('tile_w')
    m['aux_crit'] = w('rdec_a_w') > w('rdec_w_w')
    tc = ~m.find_crit
    m['roi_up_wk'], m['roi_zx_wk'] = w('roi_up_w') - w('roi_up_aux_w'), w('roi_zx_w') - w('roi_zx_aux_w')
    m['f_tile'] = np.where(tc, w('tile_zx_w') + w('tile_up_w'), 0.0)
    fp_ = lambda c: np.where(~tc, w(c), 0.0)
    m['f_resize'], m['f_grad'], m['f_box'] = fp_('rf_resize_w') + fp_('rf_thresh_w'), fp_('rf_grad_w'), fp_('rf_box_w')
    m['f_up'] = np.where(m.aux_crit, w('roi_up_aux_w'), m.roi_up_wk)
    m['f_zx'] = np.where(m.aux_crit, w('roi_zx_aux_w'), m.roi_zx_wk)
    m['f_gray'] = w('dec_ms') - m.f_tile - m.f_resize - m.f_grad - m.f_box - m.f_up - m.f_zx
    m['other_fig'] = m.f_gray + m.f_resize          # 그림의 "기타" 칸 = f_gray + f_resize
    # 성분
    m['c_gray'] = w('gray_w')
    m['c_skip'] = w('skipcov_w')
    m['c_resthr'] = m.f_resize                       # 찾기 크리티컬일 때의 resize + 임계
    m['c_unexpl'] = w('dec_ms') - m.crit             # 설명되지 않는 몫
    # 크리티컬 구간 안에서 zx/up/grad/box/resize/thr 로 이름 붙지 않은 나머지
    find_named = np.where(~tc, w('rf_resize_w') + w('rf_thresh_w') + w('rf_grad_w') + w('rf_box_w'), 0.0)
    m['c_find_rest'] = np.where(~tc, w('roi_find_w'), 0.0) - find_named        # 찾기 안의 나머지(영역 만들기 등)
    m['c_tile_rest'] = np.where(tc, w('tile_w') - w('tile_zx_w') - w('tile_up_w'), 0.0)
    roi_named = np.where(m.aux_crit, w('roi_up_aux_w') + w('roi_zx_aux_w'), m.roi_up_wk + m.roi_zx_wk)
    m['c_roi_rest'] = m.p_roi - roi_named                                      # ROI 해독 안의 나머지(자르기·전처리·형식 변환 등)
    m['is_tail'] = m.lag >= np.percentile(m.lag, 95)
    fr_all.append(m)
A = pd.concat(fr_all, ignore_index=True)
cols = ['other_fig', 'c_gray', 'c_skip', 'c_resthr', 'c_unexpl', 'c_find_rest', 'c_tile_rest', 'c_roi_rest']
names = ['기타 칸 (그림)', 'gray', 'skipcov', '찾기 크리티컬일 때 resize+임계', '설명되지 않는 몫 (dec − 크리티컬 합)', '찾기 안 이름 없는 나머지', '타일 안 나머지(타일 크리티컬일 때)', 'ROI 해독 안 나머지']
for tag, mask in (('all', np.ones(len(A), bool)), ('tail', A.is_tail.values)):
    s = A[mask]
    tot = s[cols[1:]].sum(axis=1)
    print(f'## {tag} n={len(s)}')
    for c, n in zip(cols, names):
        print(f'  {n:36s} {s[c].mean():6.2f}')
    print(f'  {"성분 합 (gray..ROI 나머지)":36s} {tot.mean():6.2f}   (기타 칸과의 차이 {(s.other_fig - tot).abs().max():.2e} 최대)')
