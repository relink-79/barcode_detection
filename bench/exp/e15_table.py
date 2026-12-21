#!/usr/bin/env python3
"""E15 15a ⓪①② 분석: 파이프라인 전체 단계표 (계획서 plans/E15_cpu_relief_gpu_20261218.md 9-2절, 9-3절 규칙). 보드에서 재지 않고 results/e15/ 와 results/exp/ 의 기록만 읽는다.
  python exp/e15_table.py [--out results/e15/analysis_15a.md] [--smoke DIR]    --smoke 는 60초 스모크 폴더 하나로 형식만 확인(문턱 계산 없음)

입력(큐 run_queue_e15.sh 가 남긴 것): results/e15/runs.jsonl 의 status=ok 인 e15_base, e15_r, e15_r_prof, e15_k4s, e15_k4s_prof 폴더(results/exp/<cfg>/<dir>),
  results/e15/offline_R/(오프라인 한 스레드 R 계측 = 혼자 잰 값), results/e15/scale.json(파이프라인 밖 확장성).
정의(결과 전에 정함, 계획서 9-2절):
  - 꼬리 = 그 회차의 lag ≥ 그 회차 P95 인 프레임(np.percentile(lag, 95)). 나머지 = 비교군.
  - 크리티컬 패스 = gray + max(타일, ROI 찾기) + skipcov + max(워커 ROI 해독, 보조 ROI 해독) + 대체 해독 단계(워커 쪽 벽시계; 고르기 + max(워커, 보조 + 맡김 지연) + 대기). 구간을 잡은 갈래가 그 구간 전체를 가진다(E11 11d 방식).
  - 꼬리 B(초과분) = 그 갈래가 형제 갈래를 넘는 만큼 = max(0, 자기 − 형제). 병렬 형제가 없는 단계는 자기 전체. (ROI 찾기의 B = max(0, 찾기 − 타일), 계획 2절의 B 와 같다)
  - 프레임당 CPU 합 = 모든 스레드의 스레드 CPU 를 그 프레임에 귀속한 합(워커 dec_cpu + 보조의 ROI 찾기·ROI 해독·대체 해독 + 입력 스레드의 읽기·움직임). 크리티컬 패스(지연)와 따로 본다.
  - 귀속 안 됨 = getrusage(프로세스 전체 CPU, 측정 구간) − (처리된 프레임의 귀속 CPU 합). cv2 풀 스레드, judge·센서·메인 스레드, 가비지 수거, 처리되지 못한 프레임 몫이 여기 든다.
  - G2~G5 규칙(9-3절): 그 단계의 프레임당 CPU 합(평균) ≥ 3 ms 이거나 지연 쪽 몫(꼬리 크리티컬 패스 몫, 또는 꼬리 프레임 전달 늦음 중앙값) ≥ 3 ms 면 "초과". 계산만 하고 15b 에 넣을지는 계획 세션이 정한다. G1 은 늘 15b.
H1~H5 판정은 하지 않는다(③·④층 뒤).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import recall  # noqa: E402
E15 = ROOT / 'results/e15'
J = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
TH_RULE = 3.0
TH_V3 = 5.0
f1 = lambda v, d=1: '-' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.{d}f}'


def run_dirs():
    recs = [json.loads(ln) for ln in (E15 / 'runs.jsonl').read_text(encoding='utf-8').splitlines() if ln.strip()]
    out = {}
    for r in recs:
        if r.get('status') == 'ok' and 'dir' in r:
            out[r['cfg']] = ROOT / 'results/exp' / r['cfg'] / r['dir']
    return out, recs


def load_run(d, offline=False):
    d = Path(d)
    fp = pd.read_csv(d / 'frames_prof.csv')
    if offline:
        m = fp.copy()
        m['lag'] = np.nan
        m['qwait'] = 0.0
    else:
        fr = pd.read_csv(d / 'frames.csv')
        m = fr[['k', 'lag', 'qwait']].merge(fp, on='k', how='inner')
    ff = pd.read_csv(d / 'fb_frames.csv').drop(columns=['wid'])
    m = m.merge(ff, on='k', how='left').fillna(0.0)
    calls = pd.read_csv(d / 'fb_prof.csv')
    g = calls.groupby('k')
    sub = pd.DataFrame(index=m.k)
    for s_ in ('prep', 'up4', 'clahe', 'zx', 'post'):
        sub[f'{s_}_w'] = g[f'{s_}_ms'].sum()
        sub[f'{s_}_c'] = g[f'{s_}_cpu'].sum()
        for th in (0, 1):
            sub[f'{s_}_w_t{th}'] = calls[calls.thr == th].groupby('k')[f'{s_}_ms'].sum()
    sub = sub.fillna(0.0).reset_index()
    m = m.merge(sub, on='k', how='left').fillna(0.0)
    if not offline and (d / 'e15_input.csv').exists():
        m = m.merge(pd.read_csv(d / 'e15_input.csv'), on='k', how='left')
    m = m.sort_values('k').reset_index(drop=True).copy()
    w = lambda c: m[c]
    m['find_crit'] = w('roi_find_w') > w('tile_w')
    m['aux_crit'] = w('rdec_a_w') > w('rdec_w_w')
    m['ph1'] = np.maximum(w('tile_w'), w('roi_find_w'))
    m['ph3'] = np.maximum(w('rdec_w_w'), w('rdec_a_w'))
    m['crit'] = w('gray_w') + m.ph1 + w('skipcov_w') + m.ph3 + w('fb_w')
    m['unexpl'] = w('dec_ms') - m.crit
    fb_a_side = w('fb_a_w') + w('fb_lat_w')
    m['fb_aux_crit'] = fb_a_side > w('fb_w_w')
    # 단계별 크리티컬 몫(구간을 잡은 갈래가 통째로)과 B(형제를 넘는 만큼)
    C, B = {}, {}
    C['gray'], B['gray'] = w('gray_w'), w('gray_w')
    C['tile'] = np.where(m.find_crit, 0.0, w('tile_w'))
    B['tile'] = np.maximum(0.0, w('tile_w') - w('roi_find_w'))
    for s_ in ('roi_find', 'rf_resize', 'rf_grad', 'rf_thresh', 'rf_box'):
        C[s_] = np.where(m.find_crit, w(f'{s_}_w'), 0.0)
    B['roi_find'] = np.maximum(0.0, w('roi_find_w') - w('tile_w'))
    for s_ in ('rf_resize', 'rf_grad', 'rf_thresh', 'rf_box'):
        B[s_] = np.where(m.find_crit, w(f'{s_}_w') / np.maximum(w('roi_find_w'), 1e-9) * B['roi_find'], 0.0)
    C['skipcov'], B['skipcov'] = w('skipcov_w'), w('skipcov_w')
    C['rdec_w'] = np.where(m.aux_crit, 0.0, w('rdec_w_w'))
    C['rdec_a'] = np.where(m.aux_crit, w('rdec_a_w'), 0.0)
    B['rdec_w'] = np.maximum(0.0, w('rdec_w_w') - w('rdec_a_w'))
    B['rdec_a'] = np.maximum(0.0, w('rdec_a_w') - w('rdec_w_w'))
    C['fb_sel'], B['fb_sel'] = w('fb_sel_w'), w('fb_sel_w')
    C['fb_w'] = np.where(m.fb_aux_crit, 0.0, w('fb_w_w'))
    C['fb_a'] = np.where(m.fb_aux_crit, fb_a_side, 0.0)
    B['fb_w'] = np.maximum(0.0, w('fb_w_w') - fb_a_side)
    B['fb_a'] = np.maximum(0.0, fb_a_side - w('fb_w_w'))
    crit_thr = np.where(m.fb_aux_crit, 1, 0)
    for s_ in ('prep', 'up4', 'clahe', 'zx', 'post'):
        C[f'zr_{s_}'] = np.where(crit_thr == 1, w(f'{s_}_w_t1'), w(f'{s_}_w_t0'))
        B[f'zr_{s_}'] = C[f'zr_{s_}'] * np.where(w('fb_w') > 0, 1.0, 0.0)
    m = pd.concat([m, pd.DataFrame({f'C_{k_}': np.asarray(v, dtype=float) for k_, v in C.items()}), pd.DataFrame({f'B_{k_}': np.asarray(v, dtype=float) for k_, v in B.items()})], axis=1)
    if not offline:
        p95 = float(np.percentile(m.lag, 95))
        m['is_tail'] = m.lag >= p95
    return m


def run_summary(d):
    s = J(Path(d) / 'summary.json')
    return s


def stats(m, col, tail=None):
    v = m[col]
    out = dict(mean=float(v.mean()))
    if tail is not None:
        t = v[tail]
        out.update(tail_mean=float(t.mean()), tail_med=float(t.median()), rest_mean=float(v[~tail].mean()))
    return out


# 단계 정의: (표시 이름, 스레드, 벽시계 열, CPU 열, 임계 열 이름(C_/B_ 뒤), 겹치는 단계, GPU 후보, 병렬 갈래)
STAGES = [
    ('영상 읽기 cap.read (MJPG 디코드)', '입력', 'rd_ms', 'rd_cpu_ms', None, '모든 워커 단계(다른 스레드)', 'G4', '가 + 나: 입력 스레드는 이미 워커와 겹친다. 지연에는 전달 늦음으로만 든다'),
    ('움직임 mot_step (post)', '입력', 'mot_ms', 'mot_cpu_ms', None, '모든 워커 단계(슬롯에 넣은 뒤 돈다)', 'G3', '가 + 다: 이미 워커와 겹침. 읽기와 같은 스레드라 합이 33.3 ms 를 넘으면 다음 전달이 늦다'),
    ('큐 대기 qwait', '(대기)', 'qwait', None, None, '-', '없음', '나: 프레임 사이 겹침(워커 수)으로만 준다'),
    ('gray', '워커', 'gray_w', 'gray_c', 'gray', '-', '없음', '마: 모든 단계의 입력'),
    ('타일 해독(zxing)', '워커', 'tile_w', 'tile_c', 'tile', 'ROI 찾기', '없음(zxing)', '가: ROI 찾기와 겹침'),
    ('ROI 찾기 전체', '보조', 'roi_find_w', 'roi_find_c', 'roi_find', '타일 해독', 'G1·G2', '가: 타일과 겹침. 크리티컬 몫은 B'),
    ('  resize', '보조', 'rf_resize_w', 'rf_resize_c', 'rf_resize', '', '없음', ''),
    ('  기울기(Sobel)', '보조', 'rf_grad_w', 'rf_grad_c', 'rf_grad', '', 'G1', ''),
    ('  임계', '보조', 'rf_thresh_w', 'rf_thresh_c', 'rf_thresh', '', 'G1', ''),
    ('  박스(닫힘 + 연결 요소 + 거르기)', '보조', 'rf_box_w', 'rf_box_c', 'rf_box', '', 'G2(닫힘만)', ''),
    ('skipcov', '워커', 'skipcov_w', 'skipcov_c', 'skipcov', '-', '없음', '마: 타일 결과와 ROI 목록이 다 있어야 한다'),
    ('ROI 해독 — 워커(짝수 번째)', '워커', 'rdec_w_w', 'rdec_w_c', 'rdec_w', '보조 ROI 해독', '없음(zxing)', '가: 보조와 나눠 돈다'),
    ('ROI 해독 — 보조(홀수 번째)', '보조', 'rdec_a_w', 'rdec_a_c', 'rdec_a', '워커 ROI 해독', '없음(zxing)', '가'),
    ('대체 해독 Zr: 고르기', '워커', 'fb_sel_w', 'fb_sel_c', 'fb_sel', '-', '없음', '마: 실패 ROI 목록이 정해져야 한다'),
    ('대체 해독 Zr — 워커 몫(호출 합)', '워커', 'fb_w_w', 'fb_w_c', 'fb_w', '보조 Zr', '없음', '가 + 다: 실시간 기본은 워커가 기다린다(L2 가 크리티컬 패스 밖으로 뺄 후보)'),
    ('대체 해독 Zr — 보조 몫(호출 합)', '보조', 'fb_a_w', 'fb_a_c', 'fb_a', '워커 Zr', '없음', '가 + 다'),
    ('  Zr (i) crop 준비(여백·방향·기울기)', '워커+보조', 'prep_w', 'prep_c', 'zr_prep', '', '없음', '라 후보(파이썬·numpy 일부; GIL 은 ③ 뒤)'),
    ('  Zr (ii) ×4 확대', '워커+보조', 'up4_w', 'up4_c', 'zr_up4', '', 'G5', ''),
    ('  Zr (iii) CLAHE', '워커+보조', 'clahe_w', 'clahe_c', 'zr_clahe', '', '없음(torch 기본 연산 없음)', ''),
    ('  Zr (iv) zxing 호출', '워커+보조', 'zx_w', 'zx_c', 'zr_zx', '', '없음(zxing)', ''),
    ('  Zr 위치 변환·기록(post)', '워커+보조', 'post_w', 'post_c', 'zr_post', '', '없음', ''),
]


ZR_KEYS = ('fb_w', 'fb_a', 'zr_prep', 'zr_up4', 'zr_clahe', 'zr_zx', 'zr_post')   # 호출 수에 비례하는 대체 해독 단계(혼자 잰 값을 호출 수 비로 맞춘다)


def per_stage_rows(live, alone, tail_ok=True):
    """단계표 행 데이터. live = 실시간 계측 회차의 m, alone = 오프라인 한 스레드 R 의 m 또는 None."""
    tail = live.is_tail
    rows = []
    for name, thr, wc, cc, key, overlap, gpu, branch in STAGES:
        r = dict(name=name, thr=thr, overlap=overlap, gpu=gpu, branch=branch)
        if wc in live:
            sw = stats(live, wc, tail)
            r.update(w_mean=sw['mean'], w_tail=sw['tail_mean'], w_rest=sw['rest_mean'])
        if cc and cc in live:
            sc = stats(live, cc, tail)
            r.update(c_mean=sc['mean'], c_tail=sc['tail_mean'])
        if key:
            st = stats(live, f'C_{key}', tail)
            r.update(crit_mean=st['mean'], crit_tail=st['tail_mean'], crit_tail_med=st['tail_med'])
            sb = stats(live, f'B_{key}', tail)
            r.update(B_mean=sb['mean'], B_tail=sb['tail_mean'], B_tail_med=sb['tail_med'])
            r['crit_frac'] = float((live[f'C_{key}'] > 0).mean())
        if alone is not None and wc in alone and name not in ('큐 대기 qwait',):
            f_ = float(live.n_fb_try.mean() / max(alone.n_fb_try.mean(), 1e-9)) if key in ZR_KEYS else 1.0   # 혼자 잰 값은 k=2 한 벌뿐이라 k=4 회차는 호출 수 비(≈2)로 맞춘다
            r['alone_w'] = float(alone[wc].mean()) * f_
            r['alone_c'] = float(alone[cc].mean()) * f_ if cc and cc in alone else None
            r['alone_scale'] = f_
        rows.append(r)
    return rows


def md_table(rows, hdr):
    return ['| ' + ' | '.join(hdr) + ' |', '|' + '---|' * len(hdr)] + ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]


def scale_alone():
    """영상 읽기·움직임의 혼자 잰 값(파이프라인 밖 시험, cvt=2, 1스레드): {단계 이름 앞부분: (벽시계 ms, CPU ms)}"""
    p = E15 / 'scale.json'
    if not p.exists():
        return {}
    s = J(p)
    out = {}
    for wl, nm in (('read_mjpg', '영상 읽기'), ('motion', '움직임')):
        r = next((x for x in s['rows'] if x['cvt'] == 2 and x['workload'] == wl and x['threads'] == 1), None)
        if r:
            out[nm] = (r['wall_s'] / r['items'] * 1000, r['thread_cpu_s'] / r['items'] * 1000)
    return out


def stage_table_md(label, live, alone, extra):
    rows = per_stage_rows(live, alone)
    sa = scale_alone()
    for r in rows:
        for nm, (aw, ac) in sa.items():
            if r['name'].startswith(nm):
                r['alone_w'], r['alone_c'] = aw, ac
    hdr = ['단계', '스레드', '벽시계 평균 / 꼬리', '스레드 CPU 평균 / 꼬리', '크리티컬 패스 위(예/아니오/일부, 비율)', '크리티컬 몫 평균 / 꼬리 중앙값', '꼬리 B(초과분) 중앙값', '겹쳐 도는 단계',
           '혼자 잰 값(벽시계 / CPU) → 부풂(벽시계 / CPU)', 'GPU 경로', '병렬 갈래']
    out = []
    for r in rows:
        if 'crit_frac' in r:
            fr = r['crit_frac']
            yn = '예' if fr > 0.98 else ('아니오' if fr < 0.02 else '일부')
            crit = f'{yn} ({fr * 100:.0f}%)'
            cm = f'{f1(r["crit_mean"], 2)} / {f1(r["crit_tail_med"], 2)}'
            bm = f1(r['B_tail_med'], 2)
        elif r['name'].startswith('영상 읽기') or r['name'].startswith('움직임'):
            crit, cm, bm = '직접 아님(전달 늦음으로만)', '-', '-'
        elif r['name'].startswith('큐 대기'):
            crit, cm, bm = '지연의 한 몫(tcap→pick)', f'{f1(r.get("w_mean"), 2)} / -', '-'
        else:
            crit, cm, bm = '-', '-', '-'
        wv = f'{f1(r.get("w_mean"), 2)} / {f1(r.get("w_tail"), 2)}' if 'w_mean' in r else '-'
        cv = f'{f1(r.get("c_mean"), 2)} / {f1(r.get("c_tail"), 2)}' if 'c_mean' in r else '-'
        if 'alone_w' in r and r.get('w_mean') is not None and r['alone_w'] > 0.05:
            al = f'{f1(r["alone_w"], 2)} / {f1(r["alone_c"], 2) if r["alone_c"] is not None else "-"} → ×{r["w_mean"] / r["alone_w"]:.2f} / ' + \
                 (f'×{r["c_mean"] / r["alone_c"]:.2f}' if r.get('alone_c') and r.get('c_mean') is not None and r['alone_c'] > 0.05 else '-')
        else:
            al = '-'
        if r.get('alone_scale', 1.0) != 1.0:
            al += f' (혼자 잰 값 × 호출 수 비 {r["alone_scale"]:.2f})'
        out.append([r['name'], r['thr'], wv, cv, crit, cm, bm, r['overlap'], al, r['gpu'], r['branch']])
    return rows, [f'#### {label}', ''] + md_table(out, hdr) + ['']


def input_md(live, p95):
    if 'deliver_late_ms' not in live:
        return []
    t = live.is_tail
    d = live
    L = ['#### 입력 스레드(영상 읽기·움직임): 지연에 직접 드러나는 몫(전달 늦음)과 CPU 몫', '',
         '전달 늦음 = 슬롯에 넣은 실제 시각 − 30 fps 예정 시각(T0 + k/30). 이 값이 크면 입력 스레드가 속도 맞추기에 못 맞춘 것이다. 지연(80 ms 관문)은 tcap 부터 재므로 전달 늦음은 지연에 직접 들어가지 않는다(계획 9-2절).', '']
    rows = [['전달 늦음 ms', f1(d.deliver_late_ms.mean(), 2), f1(d.deliver_late_ms[t].mean(), 2), f1(d.deliver_late_ms[t].median(), 2), f1(d.deliver_late_ms[~t].median(), 2), f1(d.deliver_late_ms.quantile(.95), 2), f1(d.deliver_late_ms.max(), 2)],
            ['읽기 rd_ms', f1(d.rd_ms.mean(), 2), f1(d.rd_ms[t].mean(), 2), f1(d.rd_ms[t].median(), 2), f1(d.rd_ms[~t].median(), 2), f1(d.rd_ms.quantile(.95), 2), f1(d.rd_ms.max(), 2)],
            ['읽기 스레드 CPU', f1(d.rd_cpu_ms.mean(), 2), f1(d.rd_cpu_ms[t].mean(), 2), f1(d.rd_cpu_ms[t].median(), 2), f1(d.rd_cpu_ms[~t].median(), 2), f1(d.rd_cpu_ms.quantile(.95), 2), f1(d.rd_cpu_ms.max(), 2)],
            ['움직임 mot_ms', f1(d.mot_ms.mean(), 2), f1(d.mot_ms[t].mean(), 2), f1(d.mot_ms[t].median(), 2), f1(d.mot_ms[~t].median(), 2), f1(d.mot_ms.quantile(.95), 2), f1(d.mot_ms.max(), 2)],
            ['움직임 스레드 CPU', f1(d.mot_cpu_ms.mean(), 2), f1(d.mot_cpu_ms[t].mean(), 2), f1(d.mot_cpu_ms[t].median(), 2), f1(d.mot_cpu_ms[~t].median(), 2), f1(d.mot_cpu_ms.quantile(.95), 2), f1(d.mot_cpu_ms.max(), 2)]]
    rm = d.rd_ms + d.mot_ms
    rows.append(['읽기 + 움직임 ms(같은 스레드; 33.3 ms 초과 = 다음 전달이 늦는다)', f1(rm.mean(), 2), f1(rm[t].mean(), 2), f1(rm[t].median(), 2), f1(rm[~t].median(), 2), f1(rm.quantile(.95), 2), f1(rm.max(), 2)])
    L += md_table(rows, ['항목', '전체 평균', '꼬리 평균', '꼬리 중앙값', '나머지 중앙값', 'P95', '최대']) + ['']
    L += [f'전달 늦음 > 3 ms 인 프레임: {int((d.deliver_late_ms > 3).sum())}개({(d.deliver_late_ms > 3).mean() * 100:.1f}%), 읽기 + 움직임 > 33.3 ms 인 프레임: {int((rm > 33.3).sum())}개({(rm > 33.3).mean() * 100:.1f}%).', '']
    return L


def lock_md(dirp):
    p = Path(dirp) / 'e15_lock.csv'
    if not p.exists():
        return []
    lk = pd.read_csv(p)
    L = ['#### finalize 잠금: 기다린 시간과 쥐고 한 기록 작업(워커 스레드별)', '']
    rows = []
    for th, g in lk.groupby('thread'):
        rows.append([th, len(g), f1(g.wait_ms.mean(), 3), f1(g.wait_ms.quantile(.95), 3), f1(g.wait_ms.max(), 3), f1(g.hold_ms.mean(), 3), f1(g.hold_ms.quantile(.95), 3), f1(g.hold_ms.max(), 3)])
    rows.append(['전체', len(lk), f1(lk.wait_ms.mean(), 3), f1(lk.wait_ms.quantile(.95), 3), f1(lk.wait_ms.max(), 3), f1(lk.hold_ms.mean(), 3), f1(lk.hold_ms.quantile(.95), 3), f1(lk.hold_ms.max(), 3)])
    L += md_table(rows, ['스레드', '횟수', '대기 평균 ms', '대기 P95', '대기 최대', '쥔 시간 평균 ms', '쥔 시간 P95', '쥔 시간 최대']) + ['']
    return L


def worker_md(live, s):
    span = float(live.t_end_ms.max() - live.t_start_ms.min())
    rows = []
    for wid, g in live.groupby('wid'):
        busy = float((g.t_end_ms - g.t_start_ms).sum())
        rows.append([f'워커 {int(wid)}', len(g), f'{busy / span * 100:.1f}%', f'{(1 - busy / span) * 100:.1f}%', f1(g.qwait_ms.mean(), 2), f1(g.fin_ms.mean(), 3), f1((g.t_end_ms - g.t_start_ms).mean(), 2)])
    L = ['#### 워커별 가동률(해독 구간 합 / 전체 구간)과 코어별 사용률(tegrastats)', '']
    L += md_table(rows, ['워커', '처리한 프레임', '가동 비율', '쉬는 비율', 'qwait 평균 ms', 'finalize 평균 ms', '해독 평균 ms']) + ['']
    cu = s.get('cpu_core_util')
    if cu:
        L += ['코어별 사용률(%, tegrastats 평균): ' + ', '.join(f'cpu{i} {v}' for i, v in enumerate(cu)) + f'. 평균 {s["cpu_util_mean"]:.1f}% = {s["cpu_util_mean"] * 0.06:.2f}코어, 가장 바쁜 코어 {s["cpu_util_busiest"]:.1f}%.', '']
    return L


def cpu_recon_md(live, dirp):
    p = Path(dirp) / 'e15_proc.json'
    if not p.exists():
        return [], None
    pj = J(p)
    ru = pj['rusage']
    tot = ru['utime_s'] + ru['stime_s']
    n = len(live)
    s = lambda c: float(live[c].sum()) / 1000.0 if c in live else 0.0
    worker = s('dec_cpu_ms')
    aux = s('roi_find_c') + s('rdec_a_c') + s('fb_a_c')
    inp = s('rd_cpu_ms') + s('mot_cpu_ms')
    attributed = worker + aux + inp
    unattr = tot - attributed
    L = ['#### CPU 대조: 프로세스 전체(getrusage) 대 단계 합 → "귀속 안 됨"', '',
         f'측정 구간 길이 {pj["run_s"]:.1f} s, 처리된 프레임 {n}개. 프로세스 CPU 는 스레드 시작 전 ~ 워커 합류 뒤의 차이다(끝난 스레드 포함).', '']
    rows = [['프로세스 전체 CPU(utime + stime)', f1(tot, 2), f1(tot / pj['run_s'], 2) + ' 코어', f1(tot / n * 1000, 2), ''],
            ['  utime / stime', f'{ru["utime_s"]:.2f} / {ru["stime_s"]:.2f}', '', '', ''],
            ['워커 스레드 CPU(Σ dec_cpu: gray·타일·skipcov·워커 ROI·워커 Zr·고르기 + 호출 안 나머지)', f1(worker, 2), f1(worker / pj['run_s'], 2) + ' 코어', f1(worker / n * 1000, 2), ''],
            ['보조 스레드 CPU(Σ ROI 찾기 + 보조 ROI 해독 + 보조 Zr)', f1(aux, 2), f1(aux / pj['run_s'], 2) + ' 코어', f1(aux / n * 1000, 2), ''],
            ['입력 스레드 CPU(Σ 읽기 + 움직임)', f1(inp, 2), f1(inp / pj['run_s'], 2) + ' 코어', f1(inp / n * 1000, 2), ''],
            ['**귀속된 합**', f1(attributed, 2), f1(attributed / pj['run_s'], 2) + ' 코어', f1(attributed / n * 1000, 2), f'{attributed / tot * 100:.0f}%'],
            ['**귀속 안 됨 = 전체 − 귀속된 합**', f1(unattr, 2), f1(unattr / pj['run_s'], 2) + ' 코어', f1(unattr / n * 1000, 2), f'{unattr / tot * 100:.0f}%']]
    L += md_table(rows, ['항목', 'CPU 초', '평균 코어 수', '프레임당 ms', '전체 대비']) + ['']
    th = pj['threads_cpu_s']
    top = sorted(th.items(), key=lambda kv: -kv[1]['cpu_s'])
    alive_sum = sum(v['cpu_s'] for v in th.values())
    L += [f'구간 끝에 살아 있는 스레드 {len(th)}개의 CPU 증가분(스레드 이름이 모두 `python` 이라 CPU 큰 순; 끝난 워커·입력 스레드는 없다. 합 {alive_sum:.2f} s): ' +
          ', '.join(f'tid {t} {v["cpu_s"]:.2f} s' for t, v in top[:8]) + '. 이 중 보조 스레드(ROI 찾기·보조 해독, 단계 합에 이미 들어 있음)와 cv2 풀 스레드가 섞여 있다.', '']
    L += [f'자발 문맥 전환 {ru["nvcsw"]:,}, 비자발 {ru["nivcsw"]:,} (프레임당 {ru["nvcsw"] / n:.1f} / {ru["nivcsw"] / n:.1f}), 부 페이지 폴트 {ru["minflt"]:,}, maxrss {ru["maxrss_kb"] / 1024:.0f} MB.', '']
    return L, dict(total=tot, attributed=attributed, unattr=unattr, worker=worker, aux=aux, inp=inp, n=n, run_s=pj['run_s'])


def env_md(dirp, live):
    d = Path(dirp)
    L = []
    pj = J(d / 'e15_proc.json') if (d / 'e15_proc.json').exists() else None
    if pj:
        env = pj['env']
        L += ['#### ⓪ 측정 환경(정적)', '', f'- 전원 모드: `{env["nvpmodel"].replace(chr(10), " / ")}`, 커널 `{env["kernel"]}`, 켜진 CPU `{env["cpu_online"]}`, perf_event_paranoid {env["perf_event_paranoid"]}',
              '- cpufreq: ' + ', '.join(f'cpu{c} {v["scaling_governor"]} {int(v["scaling_min_freq"]) // 1000}~{int(v["scaling_max_freq"]) // 1000} MHz' for c, v in env['cpufreq'].items()),
              '- devfreq: ' + ', '.join(f'{n} {v["governor"]} {int(v["min_freq"]) // 1000000}~{int(v["max_freq"]) // 1000000} MHz(사용 가능 {v["available_frequencies"]})' for n, v in env['devfreq'].items()),
              f'- {env["emc_usage_note"]}. tegrastats 주기 {env["tegrastats_interval_ms"]} ms. 클럭은 고정하지 않았다(기록만).', '']
    p = d / 'e15_sysfs.csv'
    if p.exists():
        sf = pd.read_csv(p)
        cpu = [c for c in sf.columns if c.startswith('cpu') and c.endswith('_mhz')]
        cl = {}
        for c in cpu:
            n = int(c[3:-4])
            rc = Path(f'/sys/devices/system/cpu/cpu{n}/cpufreq/related_cpus')
            key = rc.read_text().strip() if rc.exists() else str(n)
            cl.setdefault(key, []).append(c)
        L += ['#### ⓪ 측정 중 클럭·온도(100 ms 표본)', '']
        rows = []
        for c in cpu:
            rows.append([c.replace('_mhz', ''), f1(sf[c].mean(), 0), f1(sf[c].min(), 0), f1(sf[c].max(), 0), f1(sf[c].median(), 0)])
        L += md_table(rows, ['코어', '평균 MHz', '최소', '최대', '중앙값']) + ['']
        emc = sf.emc_mhz.round().value_counts(normalize=True).sort_index()
        L += ['EMC(bwmgr) 클럭 분포: ' + ', '.join(f'{int(k)} MHz {v * 100:.0f}%' for k, v in emc.items()) + f'. GPU 클럭 평균 {sf.gpu_mhz.mean():.0f} MHz.', '']
        tz = [c for c in sf.columns if c.startswith('temp_')]
        L += ['온도(°C) 평균/최대: ' + ', '.join(f'{c[5:]} {sf[c].mean():.1f}/{sf[c].max():.1f}' for c in tz), '']
        # H4 준비값(판정 아님): 프레임 해독 구간에 든 표본의 클러스터별 평균 중 낮은 값, 꼬리 대 나머지 중앙값
        if 't_start_ms' in live and 'is_tail' in live:
            t = sf.t_ms.values
            vals = []
            for _, r in live[['t_start_ms', 't_end_ms']].iterrows():
                i0, i1 = np.searchsorted(t, r.t_start_ms), np.searchsorted(t, r.t_end_ms, side='right')
                if i1 <= i0:
                    i0, i1 = max(0, i0 - 1), min(len(t), i0 + 1)
                cm = [sf.iloc[i0:i1][cs].mean(axis=1).mean() for cs in cl.values()]
                vals.append(min(cm))
            live = live.assign(freq_lo=vals)
            tm, rm = float(live.freq_lo[live.is_tail].median()), float(live.freq_lo[~live.is_tail].median())
            L += [f'(H4 준비값, 판정 아님) 프레임 해독 구간의 클러스터 평균 중 낮은 값의 중앙값: 꼬리 {tm:.0f} MHz, 나머지 {rm:.0f} MHz, 꼬리/나머지 {tm / rm:.3f}. 클러스터: ' +
                  '; '.join(f'cpu{{{k.replace(" ", ",")}}}' for k in cl) + '.', '']
    return L


def scale_md():
    p = E15 / 'scale.json'
    if not p.exists():
        return ['(scale.json 없음)'], None
    s = J(p)
    L = ['### ② 파이프라인 밖 확장성(같은 일을 스레드 1·2·3개로)', '',
         f'입력: 영상 50프레임(시드 20261802) 타일 {s["inputs"]["tiles"]}장, ROI {s["inputs"]["rois"]}개, 실패 ROI {s["inputs"]["zr_requests"]}개. 처리량 비 = n개 처리량 / 1개 처리량(비례하면 n). '
         '정의대로 H1 의 확장성 쪽 조건 = 스레드 3개 처리량이 1개의 1.5배 미만인가(판정은 ③ 뒤, 여기서는 값과 이 조건만 적는다).', '']
    rows = []
    for r in s['rows']:
        if r['threads'] == 3:
            r1 = next(x for x in s['rows'] if x['cvt'] == r['cvt'] and x['workload'] == r['workload'] and x['threads'] == 1)
            r2 = next(x for x in s['rows'] if x['cvt'] == r['cvt'] and x['workload'] == r['workload'] and x['threads'] == 2)
            rows.append([r['cvt'], r['workload'], f'{r1["per_item_ms_1thread"]:.2f}', f'{r1["throughput_per_s"]:.1f}', f'{r2["scale_vs_1"]:.2f}', f'{r["scale_vs_1"]:.2f}', f'{r["cores_used"]:.2f}',
                         '예(< 1.5)' if r['scale_vs_1'] < 1.5 else '아니오'])
    L += md_table(rows, ['cvt', '워크로드', '1스레드 항목당 ms', '1스레드 처리량 /s', '2스레드 처리량 비', '3스레드 처리량 비', '3스레드 사용 코어', '3스레드 비 < 1.5 (H1 확장성 조건)']) + ['']
    L += ['ROI 찾기 안 박스 단계(한 스레드, 프레임당 ms): ' + '; '.join(f'cvt={b["cvt"]}: 전체 {b["find_total_ms"]:.2f}, 닫힘 {b["close_ms"]:.2f}({b["close_ms"] / b["find_total_ms"] * 100:.0f}%), 연결 요소 {b["ccl_ms"]:.2f}' for b in s['box']), '']
    return L, s


def gpu_rule(rows, live, scale, alone):
    by = {r['name']: r for r in rows}
    box = next((b for b in scale['box'] if b['cvt'] == 2), None) if scale else None
    tail = live.is_tail
    out = []
    # G1
    g1c = by['  기울기(Sobel)']['c_mean'] + by['  임계']['c_mean']
    g1l = by['  기울기(Sobel)']['crit_tail'] + by['  임계']['crit_tail']
    g1b = by['  기울기(Sobel)']['B_tail_med'] + by['  임계']['B_tail_med']
    out.append(['G1', 'ROI 찾기 기울기 + 임계', g1c, g1l, g1b, None, '늘 15b(규칙 밖)'])
    # G2: 닫힘 몫 = 파이프라인 밖 닫힘 ms / 오프라인 혼자 rf_box 벽시계
    if box and alone is not None and 'rf_box_w' in alone:
        f = min(1.0, box['close_ms'] / float(alone['rf_box_w'].mean()))
        g2c = f * by['  박스(닫힘 + 연결 요소 + 거르기)']['c_mean']
        g2l = f * by['  박스(닫힘 + 연결 요소 + 거르기)']['crit_tail']
        g2b = f * by['  박스(닫힘 + 연결 요소 + 거르기)']['B_tail_med']
        out.append(['G2', f'ROI 찾기 박스의 닫힘 (추정: 박스 단계 × {f:.2f}, 닫힘 몫 = 파이프라인 밖 50프레임 닫힘 {box["close_ms"]:.2f} ms / 오프라인 혼자 박스 {float(alone["rf_box_w"].mean()):.2f} ms)', g2c, g2l, g2b, None, None])
    # G3 움직임
    if 'mot_cpu_ms' in live:
        out.append(['G3', '움직임(phaseCorrelate)', float(live.mot_cpu_ms.mean()), None, None, float(live.deliver_late_ms[tail].median()), None])
        out.append(['G4', '영상 읽기(MJPG 디코드)', float(live.rd_cpu_ms.mean()), None, None, float(live.deliver_late_ms[tail].median()), None])
    g5 = by['  Zr (ii) ×4 확대']
    out.append(['G5', 'Zr 준비의 ×4 확대', g5['c_mean'], g5['crit_tail'], g5['B_tail_med'], None, None])
    return out


def _bins3(ref):
    q = np.quantile(ref, [0, 1 / 3, 2 / 3, 1])
    q[0], q[-1] = -1, np.inf
    return q


def _sel(d, q, i):
    return d[(d.area > q[i]) & (d.area <= q[i + 1])]


def task_md(cfg, live_dir, alone_dir, live, alone, same_k):
    """② Task 수준. 호출(Zr)·ROI·타일 하나의 시간을 크기 3등분(혼자 잰 값의 분포 기준)으로 나눠 실시간 대 혼자 잰 값을 견준다. same_k 면(k=2 R 회차) 같은 프레임의 해독 시간도 견준다."""
    L = [f'#### ② Task 수준 ({cfg}): 크기별 호출 시간과 혼자 잰 값 대비 부풂', '',
         '한 호출(대체 해독 Zr 호출, ROI 하나, 타일 하나)의 벽시계·스레드 CPU 를 크기(면적, 혼자 잰 분포의 3등분)별로 실시간과 혼자 잰 값(오프라인 한 스레드 R)에 나란히 적는다. '
         '선택된 ROI 는 두 쪽에서 같다(0단계 동일성). k=4 회차의 4번째까지는 혼자 잰 쪽에 없는 ROI 가 섞이므로 호출 평균은 크기 구간별로만 견준다.', '']
    lc, ac = pd.read_csv(live_dir / 'fb_prof.csv'), pd.read_csv(alone_dir / 'fb_prof.csv')
    for d in (lc, ac):
        d['area'] = d.w * d.h
        d['wall'] = d[['prep_ms', 'up4_ms', 'clahe_ms', 'zx_ms', 'post_ms']].sum(axis=1)
        d['cpu'] = d[['prep_cpu', 'up4_cpu', 'clahe_cpu', 'zx_cpu', 'post_cpu']].sum(axis=1)
    q = _bins3(ac.area)
    rows = []
    for i in range(3):
        a_, l_ = _sel(ac, q, i), _sel(lc, q, i)
        rows.append([f'Zr 호출 {["작은", "중간", "큰"][i]} 1/3 (면적 {max(q[i], 0):.0f}~{q[i + 1]:.0f})' if i < 2 else f'Zr 호출 큰 1/3 (면적 {q[2]:.0f}~)', len(a_), len(l_), f1(a_.wall.mean(), 2), f1(l_.wall.mean(), 2),
                     f'×{l_.wall.mean() / a_.wall.mean():.2f}', f1(a_.cpu.mean(), 2), f1(l_.cpu.mean(), 2), f'×{l_.cpu.mean() / a_.cpu.mean():.2f}', f1(l_.wall.quantile(.95), 2), f1(a_.wall.quantile(.95), 2)])
    rows.append(['Zr 호출 전체', len(ac), len(lc), f1(ac.wall.mean(), 2), f1(lc.wall.mean(), 2), f'×{lc.wall.mean() / ac.wall.mean():.2f}', f1(ac.cpu.mean(), 2), f1(lc.cpu.mean(), 2), f'×{lc.cpu.mean() / ac.cpu.mean():.2f}',
                 f1(lc.wall.quantile(.95), 2), f1(ac.wall.quantile(.95), 2)])
    for th, nm in ((0, '워커'), (1, '보조')):
        l_ = lc[lc.thr == th]
        rows.append([f'  실시간 Zr 호출 {nm} 스레드', '-', len(l_), '-', f1(l_.wall.mean(), 2), '-', '-', f1(l_.cpu.mean(), 2), '-', f1(l_.wall.quantile(.95), 2), '-'])
    # ROI, 타일
    lr, ar = pd.read_csv(live_dir / 'roi_prof.csv'), pd.read_csv(alone_dir / 'roi_prof.csv')
    for d in (lr, ar):
        d['area'] = d.w * d.h
        d['wall'] = d.up_ms + d.zx_ms
        d['cpu'] = d.up_cpu_ms + d.zx_cpu_ms
    for kind, nm in (('roi', 'ROI 해독'), ('tile', '타일 해독')):
        lk, ak = lr[lr.kind == kind], ar[ar.kind == kind]
        if kind == 'roi':
            qq = _bins3(ak.area)
            for i in range(3):
                a_, l_ = _sel(ak, qq, i), _sel(lk, qq, i)
                rows.append([f'{nm} {["작은", "중간", "큰"][i]} 1/3 (면적 {max(qq[i], 0):.0f}~{qq[i + 1]:.0f})' if i < 2 else f'{nm} 큰 1/3 (면적 {qq[2]:.0f}~)', len(a_), len(l_), f1(a_.wall.mean(), 3), f1(l_.wall.mean(), 3),
                             f'×{l_.wall.mean() / a_.wall.mean():.2f}', f1(a_.cpu.mean(), 3), f1(l_.cpu.mean(), 3), f'×{l_.cpu.mean() / a_.cpu.mean():.2f}', f1(l_.wall.quantile(.95), 3), f1(a_.wall.quantile(.95), 3)])
        rows.append([f'{nm} 전체', len(ak), len(lk), f1(ak.wall.mean(), 3), f1(lk.wall.mean(), 3), f'×{lk.wall.mean() / ak.wall.mean():.2f}', f1(ak.cpu.mean(), 3), f1(lk.cpu.mean(), 3), f'×{lk.cpu.mean() / ak.cpu.mean():.2f}',
                     f1(lk.wall.quantile(.95), 3), f1(ak.wall.quantile(.95), 3)])
    L += md_table(rows, ['호출 종류', '혼자 개수', '실시간 개수', '혼자 벽시계 평균 ms', '실시간 벽시계 평균 ms', '벽시계 부풂', '혼자 CPU 평균 ms', '실시간 CPU 평균 ms', 'CPU 부풂', '실시간 벽시계 P95', '혼자 벽시계 P95']) + ['']
    # 프레임당 작업량: 꼬리 대 나머지
    t = live.is_tail
    lf = live.assign(zr_area=lc.groupby('k').area.sum().reindex(live.k).fillna(0).values, zr_n=lc.groupby('k').size().reindex(live.k).fillna(0).values,
                     roi_area=lr[lr.kind == 'roi'].groupby('k').area.sum().reindex(live.k).fillna(0).values / 1000, roi_n=lr[lr.kind == 'roi'].groupby('k').size().reindex(live.k).fillna(0).values)
    lf['zr_area'] = lf.zr_area / 1000
    wk = [['ROI 해독 개수/프레임', lf.roi_n], ['ROI 면적 합 /프레임(1000 px²)', lf.roi_area], ['후보 수 n_cand(자르기 전)', lf.n_cand], ['대체 해독 호출 수/프레임', lf.zr_n], ['Zr 크롭 면적 합 /프레임(1000 px²)', lf.zr_area],
          ['실패 ROI 수/프레임', lf.n_fb_fail]]
    rows = [[nm, f1(v.mean(), 2), f1(v[t].mean(), 2), f1(v[~t].mean(), 2), f'×{v[t].mean() / max(v[~t].mean(), 1e-9):.2f}'] for nm, v in wk]
    L += ['**프레임당 작업량: 꼬리 대 나머지(실시간 회차, 꼬리 = lag ≥ 그 회차 P95)**', ''] + md_table(rows, ['작업량', '전체 평균', '꼬리 평균', '나머지 평균', '꼬리/나머지']) + ['']
    sp = lambda a_, b_: float(pd.Series(a_).corr(pd.Series(b_), method='spearman'))
    L += ['프레임당 해독 시간(dec_ms)과 작업량의 순위 상관(Spearman, 실시간): ' + ', '.join(f'{nm} {sp(lf.dec_ms, v):.2f}' for nm, v in wk[:5]) + '.', '']
    if same_k:
        al = alone[['k', 'dec_ms', 'dec_cpu_ms', 'tile_w', 'roi_find_w', 'rdec_w_w', 'rdec_a_w', 'fb_w']].rename(columns={c: f'al_{c}' for c in ('dec_ms', 'dec_cpu_ms', 'tile_w', 'roi_find_w', 'rdec_w_w', 'rdec_a_w', 'fb_w')})
        lf = lf.merge(al, on='k', how='left')
        t = lf.is_tail
        lf['infl'] = lf.dec_ms / lf.al_dec_ms
        lf['excess'] = lf.dec_ms - lf.al_dec_ms
        lf['other'] = lf.lag - lf.qwait - lf.dec_ms   # 해독 밖 몫(tcap→pick 은 qwait 에 든다; 나머지는 호출 밖 처리 시간)
        rows = []
        for nm, col in (('lag', 'lag'), ('qwait', 'qwait'), ('실시간 해독 dec_ms', 'dec_ms'), ('혼자 잰 같은 프레임 해독(작업량 몫)', 'al_dec_ms'), ('실시간 − 혼자(경쟁·부풂 몫)', 'excess'),
                        ('해독 밖 나머지 = lag − qwait − dec', 'other')):
            v = lf[col]
            rows.append([nm, f1(v.mean(), 2), f1(v[t].mean(), 2), f1(v[~t].mean(), 2), f'{v[t].mean() - v[~t].mean():+.2f}', f1(v[t].median(), 2), f1(v[~t].median(), 2)])
        L += ['**꼬리 초과분의 출처: 같은 프레임의 작업량(혼자 잰 해독 시간) 대 경쟁·부풂(실시간 − 혼자) 대 큐 대기(R 회차, 평균 ms)**', ''] + \
             md_table(rows, ['항목', '전체 평균', '꼬리 평균', '나머지 평균', '꼬리 − 나머지', '꼬리 중앙값', '나머지 중앙값']) + ['']
        dd = (lf.lag[t].mean() - lf.lag[~t].mean())
        L += [f'꼬리와 나머지의 lag 평균 차 {dd:.1f} ms 중: 큐 대기 {lf.qwait[t].mean() - lf.qwait[~t].mean():+.1f}, 같은 프레임 작업량(혼자 해독) {lf.al_dec_ms[t].mean() - lf.al_dec_ms[~t].mean():+.1f}, '
              f'경쟁·부풂 {lf.excess[t].mean() - lf.excess[~t].mean():+.1f}, 해독 밖 나머지 {lf.other[t].mean() - lf.other[~t].mean():+.1f} ms. 실시간/혼자 해독 시간 비의 중앙값: 꼬리 {lf.infl[t].median():.2f}, 나머지 {lf.infl[~t].median():.2f}. '
              f'혼자 잰 해독 시간의 순위 상관(Spearman): 실시간 dec_ms 와 {sp(lf.dec_ms, lf.al_dec_ms):.2f}, lag 와 {sp(lf.lag, lf.al_dec_ms):.2f}.', '']
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(E15 / 'analysis_15a.md'))
    ap.add_argument('--smoke', default='')
    a = ap.parse_args()
    L = ['# E15 15a ⓪①② 분석: 파이프라인 전체 단계표 (exp/e15_table.py)', '']
    if a.smoke:
        runs, recs = {'smoke': Path(a.smoke)}, []
    else:
        runs, recs = run_dirs()
    L += ['정의 요약은 `exp/e15_table.py` 머리말에 있다(꼬리 = 그 회차 lag ≥ P95, 크리티컬 패스, B, CPU 합, 귀속 안 됨, G2~G5 규칙).', '']
    # ---- 회차 요약
    L += ['## 1. 회차 요약', '']
    rows = []
    for cfg in ('e15_base', 'e15_r', 'e15_r_prof', 'e15_k4s', 'e15_k4s_prof', 'smoke'):
        if cfg not in runs:
            continue
        s = run_summary(runs[cfg])
        rec = next((r for r in recs if r.get('cfg') == cfg and r.get('status') == 'ok'), {})
        books = recall.score([c['text'] for c in J(runs[cfg] / 'codes.json')])['tp']
        rows.append([cfg, runs[cfg].name, f1(s['lag_p95_ms']), f1(s['lag_mean_ms']), f1(s['lag_p99_ms']), f1(s['proc_fps'], 2), s['drop_pct'], s['job_drop'], books, f1(s['power_mean_w'], 2),
                     f1(s['cpu_util_mean'] * 0.06, 2), f1(s['tj_max'], 1), s['oc_events'], rec.get('others_user', '-'), rec.get('avail_mb', '-')])
    L += md_table(rows, ['설정', '폴더', 'P95 ms', 'lag 평균', 'P99', 'fps', 'drop %', 'job_drop', '책 권수(301권 목록 기준, 원 출력)', '전력 W(기록)', '사용 코어(tegrastats, 6코어)', 'tj max', 'oc', 'others_user', '가용 MB']) + ['']
    off = [r for r in recs if r.get('status') == 'contaminated']
    L += [f'오염으로 버린 회차 {len(off)}개: ' + (', '.join(f'{r["cfg"]}({r["reasons"]})' for r in off) if off else '없음') + '.', '']
    # ---- 계측 비용
    pairs = [('e15_r', 'e15_r_prof'), ('e15_k4s', 'e15_k4s_prof')]
    cost = []
    for off_, on_ in pairs:
        if off_ in runs and on_ in runs:
            so, sn = run_summary(runs[off_]), run_summary(runs[on_])
            fo, fn = pd.read_csv(runs[off_] / 'frames.csv'), pd.read_csv(runs[on_] / 'frames.csv')
            d95 = sn['lag_p95_ms'] - so['lag_p95_ms']
            cost.append([f'{off_} → {on_}', f1(so['lag_p95_ms']), f1(sn['lag_p95_ms']), f'{d95:+.1f}', f1(so['lag_mean_ms'], 2), f1(sn['lag_mean_ms'], 2), f'{sn["lag_mean_ms"] - so["lag_mean_ms"]:+.2f}',
                         f1(fo.dec_cpu.mean(), 2), f1(fn.dec_cpu.mean(), 2), f'{fn.dec_cpu.mean() - fo.dec_cpu.mean():+.2f}', f1(fo.total.mean(), 2), f1(fn.total.mean(), 2),
                         f1(so['power_mean_w'], 2), f1(sn['power_mean_w'], 2), f1(so['cpu_util_mean'] * 0.06, 2), f1(sn['cpu_util_mean'] * 0.06, 2), '계측 영향 작음' if d95 <= TH_V3 else '**계측 영향 큼(+5 ms 초과)**'])
    if cost:
        L += ['### 계측 비용(계측 안 한 회차 대비, 각 1회)', '', 'E11 V3 와 같은 기준: P95 가 +5 ms 이내면 "계측 영향 작음". 한 회차씩이라 회차 간 흔들림(E13: ±몇 ms)이 섞여 있다.', '']
        L += md_table(cost, ['쌍', 'P95 끔', 'P95 켬', '차이', 'lag 평균 끔', 'lag 평균 켬', '차이', '워커 dec_cpu 평균 끔', '켬', '차이', 'total(해독 벽시계) 평균 끔', '켬', '전력 끔 W', '전력 켬 W', '사용 코어 끔(tegrastats)', '켬', '판단']) + ['']
    # ---- 단계표
    alone = None
    if (E15 / 'offline_R/frames_prof.csv').exists() and not a.smoke:
        alone = load_run(E15 / 'offline_R', offline=True)
    cfgs = [c for c in ('e15_r_prof', 'e15_k4s_prof', 'smoke') if c in runs]
    L += ['## 2. §9-2 단계표', '', '계측을 켠 회차(성능으로 세지 않음)의 값이다. "혼자 잰 값" = 오프라인 한 스레드 R(같은 `--prof`, 같은 보조 스레드 구조, 한 번에 한 프레임). 시간은 ms, 프레임 평균(꼬리 = lag ≥ 그 회차 P95).', '']
    tables = {}
    for cfg in cfgs:
        live = load_run(runs[cfg])
        s = run_summary(runs[cfg])
        n_tail = int(live.is_tail.sum())
        p95 = float(np.percentile(live.lag, 95))
        L += [f'### {cfg} ({runs[cfg].name}): 프레임 {len(live)}개, 꼬리 {n_tail}개(lag ≥ {p95:.1f} ms), 평균 lag {live.lag.mean():.1f} ms, 해독 평균 {live.dec_ms.mean():.1f} ms, qwait 평균 {live.qwait.mean():.1f} ms', '']
        rows, md = stage_table_md(cfg, live, alone, None)
        L += md
        tables[cfg] = (live, rows)
        t = live.is_tail
        crit = [['크리티컬 패스 합(gray + max(타일, 찾기) + skipcov + max(워커, 보조 ROI) + 대체 해독)', f1(live.crit.mean(), 2), f1(live.crit[t].mean(), 2), f1(live.crit[~t].mean(), 2)],
                ['해독 dec(워커의 호출 전체)', f1(live.dec_ms.mean(), 2), f1(live.dec_ms[t].mean(), 2), f1(live.dec_ms[~t].mean(), 2)],
                ['설명 안 된 몫 = dec − 크리티컬 패스(호출 안 나머지, 핸드오프)', f1(live.unexpl.mean(), 2), f1(live.unexpl[t].mean(), 2), f1(live.unexpl[~t].mean(), 2)],
                ['크리티컬 패스 / dec', f'{(live.crit / live.dec_ms).mean():.3f}', f'{(live.crit[t] / live.dec_ms[t]).mean():.3f}', f'{(live.crit[~t] / live.dec_ms[~t]).mean():.3f}'],
                ['qwait', f1(live.qwait.mean(), 2), f1(live.qwait[t].mean(), 2), f1(live.qwait[~t].mean(), 2)],
                ['lag', f1(live.lag.mean(), 2), f1(live.lag[t].mean(), 2), f1(live.lag[~t].mean(), 2)],
                ['대체 해독 시도 수/프레임(fb_stats)', f1(live.n_fb_try.mean(), 2), f1(live.n_fb_try[t].mean(), 2), f1(live.n_fb_try[~t].mean(), 2)],
                ['대체 해독 실패 ROI 수/프레임', f1(live.n_fb_fail.mean(), 2), f1(live.n_fb_fail[t].mean(), 2), f1(live.n_fb_fail[~t].mean(), 2)]]
        L += ['#### 요약(전체 / 꼬리 / 나머지 평균 ms)', ''] + md_table(crit, ['항목', '전체', '꼬리', '나머지']) + ['']
        L += input_md(live, p95)
        if alone is not None and cfg != 'smoke':
            L += task_md(cfg, runs[cfg], E15 / 'offline_R', live, alone, same_k=(cfg == 'e15_r_prof'))
        L += lock_md(runs[cfg])
        L += worker_md(live, s)
        rl, rec_ = cpu_recon_md(live, runs[cfg])
        L += rl
        L += env_md(runs[cfg], live)
        # 프레임당 CPU 합 표(모든 스레드), 지연 몫과 따로
        cpu_rows = []
        tot = 0.0
        for r in tables[cfg][1]:
            if r['name'].startswith('  ') or 'c_mean' not in r or r['name'].startswith('큐'):
                continue
            tot += r['c_mean']
            cpu_rows.append([r['name'], r['thr'], f1(r['c_mean'], 2), f'{r["c_mean"] / max(live.dec_cpu_ms.mean(), 1e-9) * 100:.0f}%' if r['thr'] == '워커' else ''])
        L += ['#### 프레임당 스레드 CPU 합(모든 스레드, 평균; 하위 단계는 위 큰 단계에 들어 있어 합에서 뺀다)', ''] + md_table(cpu_rows + [['합', '', f1(tot, 2), '']], ['단계', '스레드', 'CPU ms/프레임', '워커 dec_cpu 대비']) + ['']
    # ---- ② 확장성
    sm, scale = scale_md()
    L += sm
    # ---- G 규칙
    if 'e15_r_prof' in tables and not a.smoke:
        L += ['## 3. G2~G5 가 9-3절 규칙을 넘는가 (계산만, 15b 에 넣을지는 계획 세션이 정한다)', '',
              '규칙(결과 전에 정함): 그 단계의 프레임당 CPU 합(평균) ≥ 3 ms 이거나, 지연 쪽 몫(꼬리 크리티컬 패스 몫 평균, 또는 꼬리 프레임 전달 늦음 중앙값) ≥ 3 ms. G1 은 늘 15b. '
              '지연 몫의 "꼬리 크리티컬 패스 몫"은 구간을 잡은 갈래가 통째로 가지는 값(평균)이고, 같이 적은 꼬리 B 중앙값(형제를 넘는 만큼)은 그 단계를 없앴을 때 줄어들 수 있는 상한에 가깝다. 둘 다 적는다.', '']
        for cfg in ('e15_r_prof', 'e15_k4s_prof'):
            if cfg not in tables:
                continue
            live, rows = tables[cfg]
            g = gpu_rule(rows, live, scale, alone)
            tb = []
            for gid, nm, cpu, crit, B, late, note in g:
                c_ex = cpu is not None and cpu >= TH_RULE
                l_ex = (crit is not None and crit >= TH_RULE) or (late is not None and late >= TH_RULE)
                if gid == 'G1':
                    verdict = '늘 15b (규칙 밖)'
                else:
                    verdict = ('초과' if (c_ex or l_ex) else '넘지 않음') + f' (CPU {"≥" if c_ex else "<"} 3, 지연 {"≥" if l_ex else "<"} 3)'
                tb.append([gid, nm, f1(cpu, 2), f1(crit, 2), f1(B, 2), f1(late, 2), verdict])
            L += [f'### {cfg}', ''] + md_table(tb, ['후보', '단계', '프레임당 CPU 합 ms(평균)', '꼬리 크리티컬 패스 몫 ms(평균)', '꼬리 B 중앙값 ms', '꼬리 전달 늦음 중앙값 ms', '규칙']) + ['']
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
