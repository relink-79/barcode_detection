#!/usr/bin/env python3
"""E13 13a-3 사전 점검(Gallo 없이)과 13a-4 구조 확인. 계획서 plans/E13_gallo_structure_decode_20261216.md

  pre     목표 10권(+C1 4권 참고)이 nd9 ROI 중 '실패 ROI(zxing 이 아무것도 못 읽음) 안에서 바코드다운 정도 k 등 이내'로 닿을 수 있는지 -> results/e13/precheck.{md,json}
  posthoc 사후 안 S_lru·k, S_rand·k 의 "근사 도달" 표 (계획서 10-6, 10-7절) -> results/e13/precheck_posthoc.{md,json}. 등록 표(precheck.md)는 건드리지 않는다
  struct  선명하게 읽힌 책 crop 100개(시드 고정)를 두 구조(C 먼저, B 먼저)로 렌더링한 프로필과 비교 -> results/e13/structure_check.{md,json}

결과를 보기 전에 고정한 규칙 (이 파일을 처음 돌리기 전에 쓴 것)
[pre]
- 책 b 의 프레임 f 위치 = 약한 라벨이 b 인 트랙의 f 프레임 라벨 박스(박스가 있으면 그것, 없으면 앞뒤 3프레임 이내 박스를 dx·dy 로 옮긴 것). 박스 중심을 그 책의 점으로 본다.
- 그 프레임의 nd9 ROI(B0, skipcov 뒤, results/e13/nd9_rois.jsonl) 중 중심점을 포함하는 것이 '덮는 ROI'다(여럿이면 전부).
- 덮는 ROI 가 zxing 실패 ROI(읽은 것이 하나도 없음)면 '실패 ROI 순위' = 그 프레임의 실패 ROI 를 바코드다운 점수(Sobel 방향 치우침) 내림차순으로 줄 세운 등수(1등부터, 동점이면 ROI 기록 순서).
- 책이 'k 에서 닿는다' = 어떤 프레임에서 덮는 실패 ROI 의 순위 ≤ k (k = 1, 2, 4, all). 상한 = 닿는 책 수. 프레임 수도 같이 적는다.
- 그 외 구분(덮는 ROI 없음 / 덮는 ROI 가 있으나 이미 무언가를 읽음)도 프레임 수로 적는다. 순위 규칙과 k 는 이 결과를 보고 바꾸지 않는다.
[posthoc] (계획서 10-6, 10-7절 그대로. 이 코드를 처음 돌리기 전에 쓴 것. 사후 안이며 같은 영상에서 설계했다. 등록 안은 바뀌지 않는다)
- 후보 = 프레임 f 의 실패 ROI(skipcov 뒤 B0 zxing 무결과) 중 박스(여백 확장 전)가 x0<=0, y0<=0, x1>=1920, y1>=1080 어디에도 닿지 않은 것(inner). 비교 행은 테두리를 빼지 않은 것(10-5 원안).
- 자리 기억 = 세계 좌표 박스: 박스 - (PX[f], PY[f]) (PX, PY = 캐시 dx, dy 의 누적. 박스는 프레임 k-1 -> k 에 (+dx_k, +dy_k) 만큼 움직임. 캐시 dx·dy 는 파이프라인 --motion 과 같은 정의, 앞 400프레임에서 최대 0.005 px 차).
  짝짓기 = 옮긴 박스끼리 IoU >= 0.3, IoU 큰 쌍부터 탐욕적 1:1(동점은 ROI 번호·자리 번호가 큰 쪽 먼저: 비판 모의와 같음), 짝 없는 ROI 는 새 자리, 짝지어진 자리의 박스는 가장 최근 박스로 바꿈, 300프레임 동안 짝이 없던 자리는 무시(삭제).
  테두리 ROI 도 짝짓기·자리 등록에는 들어가고 고르기에서만 빠진다(비판 모의와 같음). 글자 그대로 "후보만 등록"하는 쪽(pair_inner)도 한 줄 따로 적는다.
- 순서 = 미시도 자리 -> 마지막 시도가 오래된 자리 -> 등록 순위 점수(Sobel 방향 치우침, 큰 것 먼저) -> ROI 번호. 상위 k 개를 시도하고 그 자리의 마지막 시도를 f 로 적는다. 모든 시도는 실패로 둔다(읽힌 자리 제외 없음).
- S_rand = 같은 후보에서 프레임마다 k 개 무작위, 시드 20261216 + 0..9 (np.random.default_rng, 프레임마다 permutation 한 번).
- "근사 도달" = 그 책(약한 라벨 박스 중심)을 덮는 실패 ROI 가 한 번이라도 고르기에 든 책. "좋은 프레임 근사 도달" = 고른 ROI 가 그 책을 덮은 프레임 중 좋은 프레임이 있는 책.
  좋은 프레임 = E0 7변형·E5 가 그 책을 읽은 프레임(tracks.json reads), D2 = E12 D2 에서 Dynamsoft 가 그 책을 위치 맞게(맞음) 읽은 프레임(results/e12/location_check.json), 합집합. 모두 평가 전용 대리 지표. 13d 진입과 E14 R_k 는 합집합 칸.
- 목표 10권, C1 4권을 따로 적는다. k = 1, 2, 4.
[struct]
- 'gray' 변형(원본 회색조, 확대 없음)이 박스 안 자기 읽기(중심이 박스 ±5 px 안)로 7자리 숫자를 읽은 박스 중, 서로 다른 책 100권을 시드 고정(20261216)으로 뽑는다(책마다 읽힌 박스 하나, 시드로 고른다).
- 읽힌 사각형의 긴 축 방향으로 시작 모서리에서 끝 모서리까지 프로필을 뽑아 90모듈 × 8표본으로 맞춘다(좁은 축 방향은 가운데 80% 평균).
- 같은 문자열을 구조 C(START C + 쌍3 + CODE B + 숫자)와 구조 B(START B + 숫자 + CODE C + 쌍3)로 렌더링해 프로필과 상관을 구한다. 두 구조에 같은 격자(블러 3종 × 이동 ±12표본 × 늘림 3종 × 정·역방향)를 주고 구조마다 최댓값을 쓴다.
- B 먼저 = 상관_B - 상관_C ≥ 0.1. 그런 crop 은 눈으로 확인한다. 눈으로 확인한 B 먼저가 하나도 없으면 B 먼저를 뺀다.
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import roi_sets as R  # noqa: E402
import code128  # noqa: E402

OUT = R.OUT
KS = (1, 2, 4, 'all')


def _fmt(s, w):
    return str(s).rjust(w)


def cmd_pre(a):
    fr = R.load_cache()
    tracks = R.load_tracks()
    li = R.LocIndex(tracks, fr)
    rois = {}
    texts_nd9 = set()
    for ln in open(OUT / 'nd9_rois.jsonl', encoding='utf-8'):
        d = json.loads(ln)
        rois[d['k']] = d['rois']
        for t in d['tiles']:
            texts_nd9.add(t[0])
        for r in d['rois']:
            for x in r[6]:
                texts_nd9.add(x[0])
    # 프레임별 실패 ROI 순위
    rank = {}
    for k, rs in rois.items():
        fails = sorted([i for i, r in enumerate(rs) if not r[6]], key=lambda i: (-rs[i][5], i))
        rank[k] = {i: n + 1 for n, i in enumerate(fails)}
    by_label = defaultdict(list)  # 라벨 -> [(f, 중심)]
    for f, ents in li.idx.items():
        for tid, b, src in ents:
            lab = tracks[tid]['label']
            if lab:
                by_label[lab].append((f, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), src))
    res = {}
    for name, bks in (('목표 10권', R.TARGET10), ('C1 4권(참고)', R.C1), ('A-6 3권(영상에 없음)', R.A6)):
        for b in bks:
            pts = sorted(by_label.get(b, []))
            n = len(pts)
            n_none = n_read = n_fail = 0
            nk = {k: 0 for k in KS}
            best = None
            ranks = []
            nd9_read_frames = 0
            for f, (cx, cy), src in pts:
                cov = [i for i, r in enumerate(rois.get(f, [])) if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]]
                if not cov:
                    n_none += 1
                    continue
                fl = [i for i in cov if not rois[f][i][6]]
                if not fl:
                    n_read += 1  # 덮는 ROI 가 있으나 모두 이미 무언가를 읽음
                    continue
                n_fail += 1
                rk = min(rank[f][i] for i in fl)
                ranks.append(rk)
                best = rk if best is None else min(best, rk)
                for k in KS:
                    if k == 'all' or rk <= k:
                        nk[k] += 1
            res[b] = dict(group=name, frames=n, no_roi=n_none, roi_read=n_read, roi_failed=n_fail, best_rank=best, rank_hist=dict(sorted(Counter(ranks).items())),
                          frames_k={str(k): nk[k] for k in KS}, read_by_nd9=b in texts_nd9, tracks=len({t['id'] for t in tracks if t['label'] == b}))
    # 요약
    lines = ['# E13 13a-3 사전 점검: k별로 닿을 수 있는 책 수 상한 (Gallo 없이, 시간 측정 없음)', '',
             f'- 규칙은 결과 전에 고정(`exp/e13_precheck.py` 머리말). ROI 기록: B0(nd9+dsc=0) 영상 전체 한 번, 읽은 문자열 {len(texts_nd9)}개(E12 R0 과 같음).',
             '- 약한 라벨은 평가에만 썼다. 순위 점수는 Sobel 방향 치우침(정답·이전 결과를 쓰지 않음).', '']
    for name in ('목표 10권', 'C1 4권(참고)', 'A-6 3권(영상에 없음)'):
        bs = [b for b in res if not b.startswith('_') and res[b]['group'] == name]
        lines += [f'## {name}', '', '| 책 | 라벨 트랙 | 위치 프레임 | 덮는 ROI 없음 | 덮는 ROI 가 이미 읽음 | 덮는 ROI 가 실패 | 최고 순위 | 순위 분포(프레임) | k=1 | k=2 | k=4 | k=all | nd9 가 읽은 책 |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for b in bs:
            r = res[b]
            lines.append(f'| {b} | {r["tracks"]} | {r["frames"]} | {r["no_roi"]} | {r["roi_read"]} | {r["roi_failed"]} | {r["best_rank"] if r["best_rank"] else "-"} | {r["rank_hist"]} | '
                         + ' | '.join(str(r['frames_k'][str(k)]) for k in KS) + f' | {"예" if r["read_by_nd9"] else "아니오"} |')
        ub = {k: sum(1 for b in bs if res[b]['frames_k'][str(k)] > 0) for k in KS}
        lines += ['', f'**상한(닿을 수 있는 책 수 / {len(bs)}권)**: k=1 {ub[1]}, k=2 {ub[2]}, k=4 {ub[4]}, k=all {ub["all"]}', '']
        res['_ub_' + name] = ub
    # 목표 10권 중 위치가 전혀 없는 책이 있으면 적는다
    lines += ['(표의 "위치 프레임"이 0 이면 약한 라벨 트랙이 없는 책이다. 순위 분포는 덮는 실패 ROI 가 있는 프레임에서 그 프레임의 최고 순위(작을수록 위)다.)', '']
    (OUT / 'precheck.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (OUT / 'precheck.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print('\n'.join(lines))


# ------------------------------------------------------------------ 사후 안 사전 점검 (10-6, 10-7절)
def _edge(b):
    return bool(b[0] <= 0 or b[1] <= 0 or b[2] >= 1920 or b[3] >= 1080)


def _iou_many(b, Sx):
    iw = np.minimum(b[2], Sx[:, 2]) - np.maximum(b[0], Sx[:, 0])
    ih = np.minimum(b[3], Sx[:, 3]) - np.maximum(b[1], Sx[:, 1])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (Sx[:, 2] - Sx[:, 0]) * (Sx[:, 3] - Sx[:, 1]) - inter)


def _ph_load():
    fr = R.load_cache()
    tracks = R.load_tracks()
    li = R.LocIndex(tracks, fr)
    F = {}
    for ln in open(OUT / 'nd9_rois.jsonl', encoding='utf-8'):
        d = json.loads(ln)
        fl = [r for r in d['rois'] if not r[6]]
        if not fl:
            continue
        f = d['k']
        box = np.array([r[:4] for r in fl], float)
        cen = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, tracks[tid]['label']) for tid, b, src in li.idx.get(f, [])]
        cov = [{lab for cx, cy, lab in cen if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]} for r in fl]
        F[f] = dict(box=box, score=np.array([r[5] for r in fl], float), cov=cov, edge=np.array([_edge(b) for b in box]))
    good_e0 = defaultdict(set)
    for t in tracks:
        for s_, fl_ in t['reads'].items():
            good_e0[s_].update(fl_)
    good_d2 = defaultdict(set)
    for f, t, roi, v, *_ in json.load(open(OUT.parent / 'e12' / 'location_check.json')):
        if v == '맞음':
            good_d2[t].add(f)
    return li, F, good_e0, good_d2


def _ph_sim(F, PX, PY, rule, k, inner=True, seed=0, pair_inner=False):
    """rule 'lru' | 'rand'. 반환 (tried {책: [프레임]}, 집계 Counter). 모든 시도는 실패로 둔다"""
    rng = np.random.default_rng(seed)
    cap = 40000
    Sb = np.zeros((cap, 4))
    last_try = np.full(cap, -1, np.int64)
    last_seen = np.full(cap, -10 ** 9, np.int64)
    ns = 0
    tried = defaultdict(list)
    st = Counter()
    for f in sorted(F):
        x = F[f]
        n = len(x['cov'])
        if rule == 'rand':
            cand0 = [i for i in range(n) if not (inner and x['edge'][i])]
            order = [cand0[j] for j in rng.permutation(len(cand0))]
        else:
            W = x['box'] - np.array([PX[f], PY[f], PX[f], PY[f]])
            reg = [i for i in range(n) if not (pair_inner and x['edge'][i])]
            ai = np.nonzero(f - last_seen[:ns] <= 300)[0]
            pairs = []
            if len(ai):
                for i in reg:
                    v = _iou_many(W[i], Sb[ai])
                    for jj in np.nonzero(v >= 0.3)[0]:
                        pairs.append((v[jj], i, int(ai[jj])))
            pairs.sort(reverse=True)
            ui, uj, m = set(), set(), {}
            for v, i, j in pairs:
                if i in ui or j in uj:
                    continue
                ui.add(i); uj.add(j); m[i] = j
            for i in reg:
                if i not in m:
                    m[i] = ns
                    ns += 1
                    st['new_sites'] += 1
                last_seen[m[i]] = f
                Sb[m[i]] = W[i]
            cand = [i for i in reg if not (inner and x['edge'][i])]
            order = sorted(cand, key=lambda i: (last_try[m[i]] >= 0, max(last_try[m[i]], 0), -x['score'][i], i))
        for i in order[:k]:
            if rule == 'lru':
                last_try[m[i]] = f
            st['tries'] += 1
            st['border'] += bool(x['edge'][i])
            for b in x['cov'][i]:
                if b in BOOKS_PH:
                    tried[b].append(f)
    st['frames'] = len(F)
    return tried, st


BOOKS_PH = set(R.TARGET10 + R.C1)


def _ph_stats(tried, good):
    """책 집합별 근사 도달 책 수와 좋은 프레임 근사 도달 책 수"""
    out = {}
    for name, bks in (('목표10', R.TARGET10), ('C1', R.C1)):
        reach = [b for b in bks if tried.get(b)]
        g = {}
        for gname, G in good.items():
            g[gname] = [b for b in bks if set(tried.get(b, [])) & G[b]]
        out[name] = dict(reach=reach, good=g)
    return out


def cmd_posthoc(a):
    t0 = time.time()
    li, F, good_e0, good_d2 = _ph_load()
    PX, PY = li.PX, li.PY
    good_u = defaultdict(set)
    for b in BOOKS_PH:
        good_u[b] = set(good_e0[b]) | set(good_d2[b])
    GOOD = {'E0·E5': good_e0, 'D2 위치 맞음': good_d2, '합집합': good_u}
    KS3 = (1, 2, 4)
    res = {}
    for k in KS3:
        r = dict()
        tr, st = _ph_sim(F, PX, PY, 'lru', k, inner=True)
        r['lru'] = dict(tried={b: tr.get(b, []) for b in BOOKS_PH}, st=dict(st), stats=_ph_stats(tr, GOOD))
        tr, st = _ph_sim(F, PX, PY, 'lru', k, inner=False)
        r['lru_orig'] = dict(tried={b: tr.get(b, []) for b in BOOKS_PH}, st=dict(st), stats=_ph_stats(tr, GOOD))
        tr, st = _ph_sim(F, PX, PY, 'lru', k, inner=True, pair_inner=True)
        r['lru_pair_inner'] = dict(tried={b: tr.get(b, []) for b in BOOKS_PH}, st=dict(st), stats=_ph_stats(tr, GOOD))
        rr = []
        for sd in range(10):
            tr, st = _ph_sim(F, PX, PY, 'rand', k, inner=True, seed=20261216 + sd)
            rr.append(dict(seed=20261216 + sd, tried={b: tr.get(b, []) for b in BOOKS_PH}, st=dict(st), stats=_ph_stats(tr, GOOD)))
        r['rand'] = rr
        res[k] = r
        print(f'k={k} 끝 ({time.time() - t0:.0f}s)', flush=True)

    def nm(x):
        return len(x)

    def mmm(vals):
        v = sorted(vals)
        return f'{v[0]} / {int(np.median(v)) if float(np.median(v)).is_integer() else np.median(v)} / {v[-1]}'

    L = ['# E13 사후 안 사전 점검: S_lru·k, S_rand·k "근사 도달" (계획서 10-6, 10-7절, 시간 측정 없음)', '',
         '- **사후 안**이다. 13a-3 결과(`precheck.md`)를 본 뒤 설계했고 같은 영상에서 설계했다(새 영상 없음). 테두리 제외 규칙은 비판 모의를 본 뒤 정한 "사후 안 위의 사후 결정"이다. 등록 안(Z·k, Zr·k, G1·k)과 등록 표는 바뀌지 않았다.',
         '- 규칙은 `exp/e13_precheck.py` 머리말 [posthoc] 에 이 코드를 처음 돌리기 전에 적었다(계획서 10-6, 10-7절 그대로).',
         '- "근사 도달" = 모든 시도를 실패로 둔 모의에서, 그 책을 덮는 실패 ROI 가 한 번이라도 고르기에 든 책. LRU 는 단조롭지 않아 상한이 아니라서 "근사"다. **좋은 프레임 근사 도달** = 고른 ROI 가 그 책을 덮은 프레임 중 좋은 프레임이 있는 책(평가 전용 대리 지표). 13d 진입과 E14 R_k 는 합집합 칸을 쓴다.',
         '- 좋은 프레임: E0·E5 = E0 7변형(기울어진 3권은 E5)이 그 책을 읽은 프레임, D2 = E12 D2 에서 Dynamsoft 가 그 책을 위치 맞게 읽은 프레임(`location_check.json` 의 맞음), 합집합.',
         f'- 입력: 실패 ROI 가 있는 프레임 {len(F)}개, 프레임당 실패 ROI 평균 {np.mean([len(x["cov"]) for x in F.values()]):.1f}개(테두리 닿음 {np.mean([x["edge"].mean() for x in F.values()]):.1%}). 움직임 = 캐시 dx·dy 누적(`--motion` 과 같은 정의).', '']
    # 좋은 프레임 크기
    L += ['## 0. 좋은 프레임 수 (책별)', '', '| 구분 | 책 | E0·E5 | D2 위치 맞음 | 합집합 |', '|---|---|---|---|---|']
    for grp, bks in (('목표 10권', R.TARGET10), ('C1 4권', R.C1)):
        for b in bks:
            L.append(f'| {grp} | {b} | {len(good_e0[b])} | {len(good_d2[b])} | {len(good_u[b])} |')
    # 요약
    for grp, key, n in (('목표 10권', '목표10', 10), ('C1 4권(참고)', 'C1', 4)):
        L += ['', f'## 1. 요약: {grp} (분모 {n})', '',
              '| k | 안 | 근사 도달 | 좋은 프레임 근사 도달: E0·E5 | D2 위치 맞음 | 합집합 |', '|---|---|---|---|---|---|']
        for k in KS3:
            r = res[k]
            for lab, nmk in (('S_lru (테두리 제외, 사후 안 본체)', 'lru'), ('S_lru 테두리 안 뺌 (10-5 원안, 비교 행)', 'lru_orig'), ('S_lru 후보만 등록(pair_inner, 비교 행)', 'lru_pair_inner')):
                s_ = r[nmk]['stats'][key]
                L.append(f'| {k} | {lab} | {nm(s_["reach"])} | {nm(s_["good"]["E0·E5"])} | {nm(s_["good"]["D2 위치 맞음"])} | {nm(s_["good"]["합집합"])} |')
            ss = [x['stats'][key] for x in r['rand']]
            L.append(f'| {k} | S_rand 시드 10개 최소 / 중앙 / 최대 | {mmm([nm(s_["reach"]) for s_ in ss])} | {mmm([nm(s_["good"]["E0·E5"]) for s_ in ss])} | '
                     f'{mmm([nm(s_["good"]["D2 위치 맞음"]) for s_ in ss])} | {mmm([nm(s_["good"]["합집합"]) for s_ in ss])} |')
    # 13d 진입
    L += ['', '## 2. 13d 진입 조건 (S_lru 본체의 목표 10권 좋은 프레임 근사 도달(합집합) ≥ 2권)', '', '| k | 합집합 좋은 프레임 근사 도달 | 진입 | 책 |', '|---|---|---|---|']
    enter = []
    for k in KS3:
        gl = res[k]['lru']['stats']['목표10']['good']['합집합']
        ok = len(gl) >= 2
        if ok:
            enter.append(k)
        L.append(f'| {k} | {len(gl)} | {"예" if ok else "아니오"} | {gl} |')
    L += ['', f'- 진입 k: {enter}. (확정은 계획 세션이 한다. 위 합집합 칸 기준)', '']
    # 책별
    for k in KS3:
        r = res[k]
        L += [f'## 3-{KS3.index(k) + 1}. k = {k}: 책별 시도 수와 프레임 (S_lru 본체; S_rand 는 10 시드 중앙값과 도달 시드 수)', '',
              '| 구분 | 책 | 시도 수(프레임 수) | 좋은 프레임 시도: E0·E5 | D2 | 합집합 | 시도 프레임(앞 8개) | S_rand 시도 수 중앙값 | S_rand 합집합 좋은 프레임 도달 시드 수 |', '|---|---|---|---|---|---|---|---|---|']
        for grp, bks in (('목표 10권', R.TARGET10), ('C1', R.C1)):
            for b in bks:
                fl = r['lru']['tried'][b]
                fs = set(fl)
                rs_med = np.median([len(x['tried'][b]) for x in r['rand']])
                rs_g = sum(1 for x in r['rand'] if set(x['tried'][b]) & good_u[b])
                L.append(f'| {grp} | {b} | {len(fl)} | {len(fs & good_e0[b])} | {len(fs & good_d2[b])} | {len(fs & good_u[b])} | {sorted(fs)[:8]} | {rs_med:g} | {rs_g}/10 |')
        L.append('')
    # 예산
    L += ['## 4. 예산과 테두리 몫', '', '| k | 안 | 시도 수 | 테두리 ROI 시도 몫 | 새 자리 수 | 새 자리/프레임(실패 ROI 가 있는 프레임 기준) |', '|---|---|---|---|---|---|']
    for k in KS3:
        r = res[k]
        for lab, nmk in (('S_lru 본체', 'lru'), ('S_lru 테두리 안 뺌', 'lru_orig'), ('S_lru pair_inner', 'lru_pair_inner')):
            st = r[nmk]['st']
            L.append(f'| {k} | {lab} | {st["tries"]} | {st["border"] / max(1, st["tries"]):.1%} | {st.get("new_sites", 0)} | {st.get("new_sites", 0) / st["frames"]:.2f} |')
        st = Counter()
        for x in r['rand']:
            st += Counter(x['st'])
        L.append(f'| {k} | S_rand (10 시드 합) | {st["tries"]} | {st["border"] / max(1, st["tries"]):.1%} | - | - |')
    L += ['', '- S_lru 본체의 테두리 몫은 정의상 0 이어야 한다(테두리 ROI 는 후보가 아님).',
          '- 새 자리가 프레임당 1.5개 안팎이면 k = 1 의 S_lru 는 사실상 "아직 안 해 본 자리 중 등록 점수 순"이다. k = 1 은 k ≥ 2 와 따로 해석한다(10-6절).', '']
    L.append(f'(걸린 시간 {time.time() - t0:.0f} s)')
    (OUT / 'precheck_posthoc.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    js = {str(k): {nmk: ({b: len(v) for b, v in res[k][nmk]['tried'].items()} if nmk != 'rand' else None) for nmk in ('lru', 'lru_orig', 'lru_pair_inner', 'rand')} for k in KS3}
    for k in KS3:
        js[str(k)]['lru_tried_frames'] = {b: res[k]['lru']['tried'][b] for b in BOOKS_PH}
        js[str(k)]['stats'] = {nmk: res[k][nmk]['stats'] for nmk in ('lru', 'lru_orig', 'lru_pair_inner')}
        js[str(k)]['rand_stats'] = [x['stats'] for x in res[k]['rand']]
        js[str(k)]['rand_seeds'] = [x['seed'] for x in res[k]['rand']]
    (OUT / 'precheck_posthoc.json').write_text(json.dumps(js, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print('\n'.join(L))


def cmd_posthoc_xcheck(a):
    """비판 모의(plans/reviews/critic_sim_10-5_d_base.py)와 같은 설정의 값을 대조해 precheck_posthoc.md 끝에 덧붙인다"""
    sys.path.insert(0, str(HERE.parent / 'plans' / 'reviews'))
    C = __import__('critic_sim_10-5_d_base')
    li, F, good_e0, good_d2 = _ph_load()
    PX, PY = li.PX, li.PY
    good_u = {b: set(good_e0[b]) | set(good_d2[b]) for b in BOOKS_PH}
    rows = []
    for k in (1, 2, 4):
        for lab, inner, kw in (('lru 본체', True, {}), ('lru 테두리 안 뺌', False, {})):
            tr_c, st_c = C.simulate('lru', k, inner=inner)
            tr_m, st_m = _ph_sim(F, PX, PY, 'lru', k, inner=inner)
            same = all(sorted(tr_c.get(b, [])) == sorted(tr_m.get(b, [])) for b in BOOKS_PH)
            nd = sum(1 for b in BOOKS_PH if sorted(tr_c.get(b, [])) != sorted(tr_m.get(b, [])))
            rows.append((k, lab, same, nd, st_c['tries'], st_m['tries'], st_c.get('new_sites'), st_m.get('new_sites')))
        diff = 0
        for sd in range(10):
            tr_c, st_c = C.simulate('rand', k, seed=20261216 + sd, inner=True)
            tr_m, st_m = _ph_sim(F, PX, PY, 'rand', k, inner=True, seed=20261216 + sd)
            diff += sum(1 for b in BOOKS_PH if sorted(tr_c.get(b, [])) != sorted(tr_m.get(b, [])))
        rows.append((k, 'rand 시드 10개', diff == 0, diff, '-', '-', '-', '-'))
    L = ['', '## 5. 비판 모의와의 대조 (`plans/reviews/critic_sim_10-5_d_base.py` 를 같은 입력으로 돌려 책별 시도 프레임 목록을 비교)', '',
         '| k | 설정 | 책별 시도 프레임 모두 같음 | 다른 책 수 | 시도 수(비판) | 시도 수(이 코드) | 새 자리(비판) | 새 자리(이 코드) |', '|---|---|---|---|---|---|---|---|']
    for k, lab, same, nd, t1, t2, n1, n2 in rows:
        L.append(f'| {k} | {lab} | {"예" if same else "**아니오**"} | {nd} | {t1} | {t2} | {n1} | {n2} |')
    L += ['', '- 같지 않은 줄이 있으면 정의 차이(동점 처리, 짝짓기 대상 범위 등)를 아래에 적는다.']
    p = OUT / 'precheck_posthoc.md'
    p.write_text(p.read_text(encoding='utf-8').rstrip('\n') + '\n' + '\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


# ------------------------------------------------------------------ 13a-4
S = 8  # 모듈당 표본
NMOD = 90


def _profile_from_quad(gray, pl):
    P = np.array(pl, np.float64).reshape(4, 2)
    s, e = (P[0] + P[3]) / 2, (P[1] + P[2]) / 2
    ax = e - s
    L = float(np.hypot(*ax))
    if L < 20:
        return None
    ux = ax / L
    uy = np.array([-ux[1], ux[0]])
    # zxing-cpp 의 1D 바코드 사각형은 한 줄 훑은 띠라 좁은 축이 1~5 px 이다(12-16 첫 실행에서 100개 중 54개가 이 이유로 빠짐). 좁은 축은 최소 12 px 로 늘려 평균한다.
    wd = float(max(np.hypot(*(P[3] - P[0])), np.hypot(*(P[2] - P[1])), 12.0))
    H = 21
    # 출력 (NMOD*S) x H 의 점 (i, j) -> 원본 s + ux * L * (i + .5) / W + uy * wd * ((j + .5) / H - .5) * 0.8
    W = NMOD * S
    ii, jj = np.meshgrid((np.arange(W) + .5) / W, (np.arange(H) + .5) / H)
    x = s[0] + ux[0] * L * ii + uy[0] * wd * (jj - .5) * 0.8
    y = s[1] + ux[1] * L * ii + uy[1] * wd * (jj - .5) * 0.8
    img = cv2.remap(gray, x.astype(np.float32), y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    p = img.mean(axis=0).astype(np.float64)
    p = (p.max() - p)  # 어두운 막대 = 높음
    p = (p - p.mean()) / (p.std() + 1e-9)
    return p


def _render_ref(text, struct, blur, shift, stretch):
    bits = code128.modules(code128.book7(text, struct))
    prof = code128.render_profile(bits, float(S), quiet=0.0, width=NMOD * S).astype(np.float64)
    if blur > 0:
        k = int(blur * 4) | 1
        prof = cv2.GaussianBlur(prof.reshape(1, -1), (k * 2 + 1, 1), blur).reshape(-1)
    if stretch != 1.0 or shift != 0:
        n = len(prof)
        x = (np.arange(n) - n / 2) / stretch + n / 2 - shift
        prof = np.interp(x, np.arange(n), prof, left=0.0, right=0.0)
    return (prof - prof.mean()) / (prof.std() + 1e-9)


def _best_corr(p, text, struct):
    best = -2.0
    for rev in (False, True):
        q = p[::-1] if rev else p
        for blur in (2.5, 5.0, 7.5):
            for stretch in (0.97, 1.0, 1.03):
                for shift in range(-12, 13, 2):
                    ref = _render_ref(text, struct, blur, shift, stretch)
                    c = float(np.dot(q, ref) / len(q))
                    if c > best:
                        best = c
    return best


def cmd_struct(a):
    fr = R.load_cache()
    cand = defaultdict(list)  # 책 -> [(k, box 번호, 사각형)]
    for k, f in fr.items():
        for di, bx in enumerate(f['boxes']):
            ow = R.own_reads(bx)
            tx = {t for t, ff, pl, name in ow if R.BOOK.fullmatch(t)}
            if len(tx) != 1:
                continue
            g = [(t, pl) for t, ff, pl, name in ow if name == 'gray' and R.BOOK.fullmatch(t)]
            if g:
                cand[g[0][0]].append((k, di, g[0][1]))
    rng = np.random.default_rng(20261216)
    books = sorted(cand)
    sel = [books[i] for i in sorted(rng.choice(len(books), size=min(100, len(books)), replace=False))]
    cap = cv2.VideoCapture(R.VIDEO)
    rows, t0 = [], time.time()
    for b in sel:
        k, di, pl = cand[b][int(rng.integers(0, len(cand[b])))]
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        p = _profile_from_quad(gray, pl)
        if p is None:
            rows.append(dict(text=b, k=k, skip='사각형이 너무 작다'))
            continue
        cC, cB = _best_corr(p, b, 'C'), _best_corr(p, b, 'B')
        rows.append(dict(text=b, k=k, di=di, corr_C=round(cC, 3), corr_B=round(cB, 3), diff=round(cB - cC, 3), quad=[round(v, 1) for v in pl],
                         len_px=round(float(np.hypot(pl[2] - pl[0], pl[3] - pl[1])), 1)))
    ok_rows = [r for r in rows if 'diff' in r]
    bfirst = [r for r in ok_rows if r['diff'] >= 0.1]
    # B 먼저 후보가 있으면 눈으로 볼 수 있게 프로필 그림을 남긴다
    od = OUT / 'structure_check'
    od.mkdir(parents=True, exist_ok=True)
    for r in bfirst[:12]:
        k, di = r['k'], r['di']
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        p = _profile_from_quad(gray, r['quad'])
        cv2.imwrite(str(od / f'bfirst_{r["text"]}_k{k}.png'), np.tile(((p - p.min()) / (np.ptp(p) + 1e-9) * 255).astype(np.uint8), (40, 1)))
    diffs = np.array([r['diff'] for r in ok_rows])
    lines = ['# E13 13a-4 구조 확인 (C 먼저 vs B 먼저)', '',
             f'- 후보: \'gray\' 변형이 박스 안 자기 읽기로 7자리 숫자를 읽은 서로 다른 책 {len(cand)}권 중 시드 20261216 으로 {len(sel)}권(책마다 읽힌 박스 하나). 쓸 수 있는 crop {len(ok_rows)}개.',
             f'- 상관(C 먼저) 중앙값 {np.median([r["corr_C"] for r in ok_rows]):.3f}, 상관(B 먼저) 중앙값 {np.median([r["corr_B"] for r in ok_rows]):.3f}, 차(B−C) 중앙값 {np.median(diffs):.3f}, 최소 {diffs.min():.3f}, 최대 {diffs.max():.3f}',
             f'- 차 ≥ 0.1 (B 먼저 후보): **{len(bfirst)}개**', f'- 차 ≤ −0.1 (C 먼저가 뚜렷): {int((diffs <= -0.1).sum())}개, 그 사이: {int(((diffs > -0.1) & (diffs < 0.1)).sum())}개', '']
    if bfirst:
        lines += ['## B 먼저 후보 (눈으로 확인 필요)', '', '| 책 | k | 상관 C | 상관 B | 차 |', '|---|---|---|---|---|'] + [f'| {r["text"]} | {r["k"]} | {r["corr_C"]} | {r["corr_B"]} | {r["diff"]} |' for r in bfirst]
        lines += ['', f'프로필 그림: `results/e13/structure_check/bfirst_*.png`']
    lines += ['', '## 전체', '', '| 책 | 프레임 | 상관 C | 상관 B | 차 | 길이 px |', '|---|---|---|---|---|---|'] + [
        f'| {r["text"]} | {r["k"]} | {r.get("corr_C", "-")} | {r.get("corr_B", "-")} | {r.get("diff", "-")} | {r.get("len_px", r.get("skip"))} |' for r in rows]
    (OUT / 'structure_check.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (OUT / 'structure_check.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    print('\n'.join(lines[:12]), f'\n({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['pre', 'struct', 'posthoc', 'posthoc_xcheck'])
    a = ap.parse_args()
    {'pre': cmd_pre, 'struct': cmd_struct, 'posthoc': cmd_posthoc, 'posthoc_xcheck': cmd_posthoc_xcheck}[a.cmd](a)
