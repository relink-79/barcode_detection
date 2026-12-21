#!/usr/bin/env python3
"""E13 13d 보고와 관문 판정, 눈 확인 도구. 계획서 plans/E13_gallo_structure_decode_20261216.md 13d, 10-6~10-9절 (규칙은 결과 전에 계획서에 고정돼 있다)

  eye <안>      그 안의 (나2) 2층 전수 + 3층 표본 단위의 crop 판과 목록을 만든다 -> results/e13/eye/<안>_N.png, <안>_units.json (같은 이름의 판정이 이미 있으면 건너뜀)
  report        results/e13/offline.md : 안별 표, 관문 (가)(나)(나2)(다)(라), 새 책과 위치 확인, 13e 후보 규칙, 서가 분리, C1 4권, 참고 행(E12 D2)
  tiercheck     E12 D2 출력에 같은 (나2) 셈 틀을 적용해 비판 세션 계산(2층 20단위 = R0 미독 5 + 기독 15, 3층 56단위)과 대조한다(구현 확인, 13d 결과와 무관)

(나2) 셈 틀 (계획서 10-7절, 비판 최종 확인 통과)
- 대상 = 대체 해독 출력 중 목록 안(정답·다른 서가·서가 라벨) 문자열. 출력마다 13a-2(d) 위치 규칙: 맞음 / 다름 / 확인 불가(없음·복수·충돌·라벨 없음·위치 없음).
- 1층 자동 해소(R0 가 이미 읽은 문자열에만): (i) 복수: 출력이 겹친 라벨 중 하나와 같고 다른 라벨 모두와 Code128 기호 거리 >= 3 이면 '맞음(복수 해소)'.
  (ii) 없음·라벨 없음: R0(B0 zxing)가 같은 문자열을 같은 자리(누적 이동량으로 옮긴 점 25 px 안, ±15프레임)에서 읽었으면 '맞음(R0 자리 일치)'. 새 책 수에는 넣지 않는다.
- 해소되지 않은 출력 + (C1·A-6 문자열 출력은 위치 판정과 무관하게 의심 표시로) 을 (자리, 문자열) 단위로 묶는다: 같은 문자열의 출력끼리 속한 트랙이 하나라도 겹치면 같은 자리, 둘 다 트랙이 없으면 누적 이동량으로 옮긴 점이 25 px 안일 때 같은 자리.
- 2층(전수 눈 확인, 상한 30): R0 가 읽은 적 없는 문자열의 단위, 또는 복수·충돌·다름 출력이 하나라도 남은 단위. 30개를 넘으면 (나2) 탈락. 눈 확인에서 '맞지 않음'(wrong)은 오독 -> 탈락.
- 3층(표본 눈 확인): 나머지(R0 가 읽은 문자열의 없음·라벨 없음) 단위. 시드 20261216 으로 30개(30 이하면 전부). wrong 이 하나라도 있으면 탈락, 0건이면 Clopper-Pearson 95% 상한을 적는다.
- 다름은 눈으로 본 뒤 '라벨 오류'(label_error: 출력이 맞고 약한 라벨이 틀림)면 오독으로 세지 않는다.
- 위치 확인된 새 책 = R0 가 못 읽은 정답 책 중 위치 규칙이 자동으로 '맞음'을 낸 출력이 있는 책. 눈 확인으로만 맞다고 본 새 책은 '눈 확인 새 책'으로 따로 센다(13e 고르기·+1·+2권 판단에 넣지 않음).
눈 판정 파일 results/e13/eye_verdicts.json: {"<안>": {"<대표 프레임>|<문자열>": {"v": "ok" | "wrong" | "label_error" | "unknown", "note": "..."}}}
  ok = 바코드이고 이웃 번호로 보아 그 자리가 맞다, wrong = 오독, label_error = 약한 라벨이 틀렸다고 볼 근거가 있다, unknown = 판단 불가(보류로 센다)
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recall  # noqa: E402
import roi_sets as RS  # noqa: E402
import e12_offline as E12  # noqa: E402

OUT = RS.OUT
VERD = OUT / 'eye_verdicts.json'
GATE_ARMS = ['Z1', 'Z2', 'Z4', 'Zr1', 'Zr2', 'Zr4', 'G1_1', 'G1_2', 'G1_4', 'G2_4', 'Zall', 'G1all',
             'Zlru_1', 'Zlru_2', 'Zlru_4', 'Zrlru_1', 'Zrlru_2', 'Zrlru_4', 'G1lru_1', 'G1lru_2', 'G1lru_4',
             'Zrand_1', 'Zrand_2', 'Zrand_4', 'Zrrand_1', 'Zrrand_2', 'Zrrand_4', 'G1rand_1', 'G1rand_2', 'G1rand_4']
REF_ARMS = ('G2_4', 'Zall', 'G1all')
EXPLORE_ARMS = ('R0d', 'Zrrand_4')      # 규칙 밖 탐색(계획서 10-12절 4(c)): 정식 13d 보고(offline.md)에 넣지 않는다. 보고는 exp/e13_explore.py -> results/e13/explore.md
UNREG6 = E12.UNREG6
GT = recall.GT
OTH = set(recall._GT['catalog_other'])
A6 = RS.A6
SEED3 = 20261216
CAP2 = 30
N3 = 30


def J(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def is_unl(t):
    """목록 밖 문자열(E12 와 같은 분류)"""
    return t not in GT and t not in OTH and not recall.SHELF.fullmatch(t)


def incat(t):
    return t in GT or t in OTH or recall.SHELF.fullmatch(t) is not None


def fam_sel(arm):
    """안 이름 -> (계열 Z|Zr|G1|G2, 고르기 rank|lru|rand, k (all = 99))"""
    m = re.fullmatch(r'(Z|Zr|G1)(lru|rand)_(\d+)', arm)
    if m:
        return m.group(1), m.group(2), int(m.group(3))
    if arm == 'Zall':
        return 'Z', 'rank', 99
    if arm == 'G1all':
        return 'G1', 'rank', 99
    if arm.startswith('Zr'):
        return 'Zr', 'rank', int(arm[2:])
    if arm.startswith('Z'):
        return 'Z', 'rank', int(arm[1:])
    if arm.startswith('G1_'):
        return 'G1', 'rank', int(arm[3:])
    if arm.startswith('G2_'):
        return 'G2', 'rank', int(arm[3:])
    raise ValueError(arm)


def load_arms():
    od = OUT / 'offline'
    return {p.stem: J(p) for p in sorted(od.glob('*.json'))}


# ------------------------------------------------------------------ (나2) 셈 틀
def syms(c):
    d = [int(x) for x in c]
    s = [10 * d[0] + d[1], 10 * d[2] + d[3], 10 * d[4] + d[5], 16 + d[6]]
    return s + [(105 + s[0] + 2 * s[1] + 3 * s[2] + 400 + 5 * s[3]) % 103]


def sdist(a, b):
    """두 7자리 번호의 Code128 C 먼저 기호열(데이터 4 + 체크섬 1) 사이 해밍 거리. 길이·종류가 다르면 99"""
    if not (len(a) == len(b) == 7 and a.isdigit() and b.isdigit()):
        return 99
    return sum(x != y for x, y in zip(syms(a), syms(b)))


class Ctx:
    def __init__(self):
        self.fr = RS.load_cache()
        self.tracks = RS.load_tracks()
        self.li = RS.LocIndex(self.tracks, self.fr)
        self.r0texts = set()
        self.r0pts = defaultdict(list)   # 문자열 -> [(프레임, 세계 x, 세계 y)]
        for ln in open(OUT / 'nd9_rois.jsonl', encoding='utf-8'):
            d = json.loads(ln)
            f = d['k']
            for t, x, y in d['tiles'] + [x for r in d['rois'] for x in r[6]]:
                self.r0texts.add(t)
                if x is not None:
                    self.r0pts[t].append((f, x - self.li.PX[f], y - self.li.PY[f]))

    def world(self, f, p):
        return (p[0] - self.li.PX[f], p[1] - self.li.PY[f])


def classify(outs, cx):
    """outs: dict(k, text, c, roi) 목록 -> 같은 dict 에 v(위치 판정), tid, tids(겹친 트랙), res(1층 해소 사유 또는 None) 를 더해 돌려준다"""
    li = cx.li
    for o in outs:
        k, t, c = o['k'], o['text'], o['c']
        if c is None:
            o['v'], o['tid'], o['tids'] = '확인 불가(위치 없음)', None, set()
        else:
            o['v'], o['tid'] = li.place(k, c, t)
            o['tids'] = {tid for tid, b in li.owners(k, c)}
        o['res'] = None
        if o['v'] in ('맞음', '다름') or t not in cx.r0texts:
            continue
        if o['v'] == '확인 불가(복수)':
            labs = [cx.tracks[tid]['label'] for tid in o['tids']]
            if t in labs and all(sdist(t, x) >= 3 for x in labs if x and x != t):
                o['res'] = '복수 해소'
        elif o['v'] in ('확인 불가(없음)', '확인 불가(라벨 없음)'):
            w = cx.world(k, c)
            if any(abs(g - k) <= 15 and float(np.hypot(w[0] - x, w[1] - y)) <= 25 for g, x, y in cx.r0pts[t]):
                o['res'] = 'R0 자리 일치'
    return outs


def make_units(outs, cx):
    """해소되지 않은 목록 안 출력(+ C1·A-6 문자열 출력)을 (자리, 문자열) 단위로 묶는다. 비판 스크립트의 묶음 규칙(프레임 순서, 첫 번째로 맞는 묶음에 합침)"""
    groups = defaultdict(list)
    sel = [o for o in outs if incat(o['text']) and ((o['res'] is None and o['v'] != '맞음') or o['text'] in RS.C1 or o['text'] in A6)]
    for o in sorted(sel, key=lambda o: (o['k'], o['text'], o['c'] or [0, 0])):
        t, k = o['text'], o['k']
        tids = o['tids']
        w = cx.world(k, o['c']) if o['c'] is not None else None
        hit = None
        for u in groups[t]:
            if (tids and u['tids'] & tids) or (not tids and not u['tids'] and w is not None and u['w'] and min(np.hypot(w[0] - q[0], w[1] - q[1]) for q in u['w']) <= 25):
                hit = u
                break
        if hit is None:
            groups[t].append(dict(text=t, tids=set(tids), w=[w] if w is not None else [], outs=[o]))
        else:
            hit['tids'] |= tids
            if w is not None:
                hit['w'].append(w)
            hit['outs'].append(o)
    units = []
    for t, us in groups.items():
        for u in us:
            vs = Counter(o['v'] for o in u['outs'])
            u['vs'] = vs
            u['rep'] = min(u['outs'], key=lambda o: (o['k'], o['c'] or [0, 0]))
            u['key'] = f'{u["rep"]["k"]}|{t}'
            u['new'] = t not in cx.r0texts
            u['susp'] = t in RS.C1 or t in A6
            u['tier'] = 2 if (u['new'] or u['susp'] or any(v.startswith('확인 불가(복수') or v.startswith('확인 불가(충돌') or v == '다름' for v in vs)) else 3
            units.append(u)
    units.sort(key=lambda u: (u['rep']['k'], u['text']))
    return units


def sample3(units3):
    """3층 표본: 30 이하면 전부, 아니면 시드 20261216 으로 30개"""
    if len(units3) <= N3:
        return list(units3)
    rng = np.random.default_rng(SEED3)
    return [units3[i] for i in sorted(rng.choice(len(units3), size=N3, replace=False))]


def cp_upper(n, x=0, a=0.05):
    from scipy.stats import beta
    return 1.0 if x >= n else float(beta.ppf(1 - a, x + 1, n - x))


def tier_report(units, verd_arm):
    """단위별 눈 판정을 합쳐 (나2) 수치와 보류를 돌려준다"""
    t2 = [u for u in units if u['tier'] == 2]
    t3 = [u for u in units if u['tier'] == 3]
    s3 = sample3(t3)
    pend, wrong, lab_err, unk, ok_eye = [], [], [], [], []
    for u in t2 + s3:
        vd = verd_arm.get(u['key'], {}).get('v')
        if vd is None:
            pend.append(u)
        elif vd == 'wrong':
            wrong.append(u)
        elif vd == 'label_error':
            lab_err.append(u)
        elif vd == 'unknown':
            unk.append(u)
        else:
            ok_eye.append(u)
    n3wrong = sum(1 for u in wrong if u['tier'] == 3)
    return dict(t2=t2, t3=t3, s3=s3, pend=pend, wrong=wrong, lab_err=lab_err, unk=unk, ok_eye=ok_eye,
                cap_ok=len(t2) <= CAP2, cp=cp_upper(len(s3), n3wrong) if s3 else None)


def evaluate_arm(arm, res, base, cx, verd):
    outs = [dict(k=e['k'], text=e['text'], c=e['c'], roi=e['roi']) for e in res['fb_log']]
    classify(outs, cx)
    units = make_units(outs, cx)
    tr = tier_report(units, verd.get(arm, {}))
    r0books = {t for t in base['texts'] if t in GT}
    books = {t for t in res['texts'] if t in GT}
    new_books = sorted(books - r0books)
    loc = {b: sorted({o['k'] for o in outs if o['text'] == b and o['v'] == '맞음'}) for b in new_books}
    eye_new = [b for b in new_books if not loc[b] and any(u['text'] == b and verd.get(arm, {}).get(u['key'], {}).get('v') == 'ok' for u in tr['t2'])]
    cnt1 = Counter(o['res'] or o['v'] for o in outs if incat(o['text']))
    return dict(books=len(books), lost=sorted(r0books - books), new_books=new_books, new_unl=sorted(t for t in set(res['texts']) - set(base['texts']) if is_unl(t)),
                n_out=len(outs), n_fk=len({(o['k'], o['text']) for o in outs}), loc=loc, n_loc=sum(1 for b in new_books if loc[b]), eye_new=eye_new, cnt1=dict(cnt1), tr=tr, units=units, outs=outs)


def shelf_order():
    """영상에 처음 나온 순서로 본 서가 번호(1부터). R0 이 읽은 서가 라벨의 first_frame 기준(E14 3-2 규칙)"""
    r0 = J(OUT.parent / 'e12/offline/R0.json')
    ff = {t: f for t, f in r0['first_frame'].items() if recall.SHELF.fullmatch(t)}
    order = sorted(ff, key=lambda t: ff[t])
    return {t: i + 1 for i, t in enumerate(order)}


def group_of(b):
    for g, bs in E12.E10_CAUSE.items():
        if b in bs:
            return g
    return '그 밖'


# ------------------------------------------------------------------ report
def cmd_report(a):
    arms = {n: x for n, x in load_arms().items() if n not in EXPLORE_ARMS}      # 탐색 안은 정식 보고에 섞지 않는다
    cx = Ctx()
    verd = J(VERD) if VERD.exists() else {}
    assert 'R0' in arms, 'R0 이 없다'
    r0 = arms['R0']
    avg = lambda names: float(np.mean([arms[n]['dec_mean'] for n in names if n in arms]))
    base_z = avg(('R0', 'R0m'))          # 등록 Z·Zr
    base_g = avg(('R0m', 'R0c'))          # 등록 G·all
    base_p = avg(('R0c', 'R0b'))          # 사후(lru, rand)
    shelf_idx = shelf_order()
    gt_shelf = dict(recall._GT['gt'])
    eval_shelves = {s for s, i in shelf_idx.items() if i % 2 == 0}
    L = ['# E13 13d 오프라인 결과 (nd9 경로, 한 스레드, 4,337프레임)', '',
         '- 기준선 B0 = nd9 + `dsc=0`. 목록 밖 비교점 14개(nd9 원본 16개). 실패 ROI = skipcov 뒤 ROI 중 B0 zxing 이 아무것도 못 읽은 것. 순위 = Sobel 방향 치우침(바코드다운 점수).',
         f'- dec 기준선(계획 10-10): 등록 Z·Zr 안은 R0·R0m 평균 {base_z:.1f} ms, 등록 G 안·all 안은 R0m·R0c 평균 {base_g:.1f} ms, 사후(lru, rand) 안은 R0c·R0b 평균 {base_p:.1f} ms. (라) = 기준선 + 20 ms 이하. 쌍마다 드리프트 3% 규칙.',
         '- 사후 안(Zlru·Zrlru·G1lru, 대조 rand)은 13a-3 결과를 본 뒤 설계한 사후 안이다(같은 영상, 새 영상 없음).',
         '- (나2) 셈 틀 = 계획서 10-7절(`exp/e13_report.py` 머리말). 위치 규칙 = 13a-2(d). 눈 판정은 `eye_verdicts.json`.', '']
    for n in ('R0', 'R0m', 'R0c', 'R0b'):
        if n in arms:
            x = arms[n]
            L.append(f'- {n}: 정답 책 {x["tp"]}/301, 목록 밖 {x["false"]}, 라벨 {len(x["labels"])}/12, dec {x["dec_mean"]:.1f} (P95 {x["dec_p95"]:.1f}) ms, 걸린 시간 {x["elapsed_s"]} s')
    for a1, a2, use in (('R0', 'R0m', 'Z·Zr'), ('R0m', 'R0c', 'G·all'), ('R0c', 'R0b', '사후')):
        if a1 in arms and a2 in arms:
            dr = abs(arms[a2]['dec_mean'] - arms[a1]['dec_mean']) / arms[a1]['dec_mean']
            L.append(f'- 드리프트 {a1} 대 {a2} ({use} 기준선 쌍): {dr:.1%} (한도 3%) -> {"통과" if dr <= 0.03 else "**한도 초과**"}')
    ev = {}
    L += ['', '## 1. 안별 결과', '', '| 안 | 구분 | 정답 책 | 새 책 | 위치 확인된 새 책 | 눈 확인 새 책 | 잃은 책 | 새 목록 밖 | 라벨 | dec 평균 ms | P95 ms | 기준선 +ms | 실패 ROI/프레임 | 시도/프레임 | 대체 출력(출력 수·(프레임,문자열) 수) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for arm in GATE_ARMS:
        if arm not in arms:
            continue
        res = arms[arm]
        e = evaluate_arm(arm, res, r0, cx, verd)
        ev[arm] = e
        fam, sel, k = fam_sel(arm)
        e['dplus'] = res['dec_mean'] - (base_p if sel != 'rank' else base_z if (fam in ('Z', 'Zr') and arm not in REF_ARMS) else base_g)
        kind = '참고' if arm in REF_ARMS else ('사후 ' + sel) if sel != 'rank' else '등록'
        sub = f' (부분 집합 {res["frames"]}프레임)' if res.get('subset') else ''
        L.append(f'| {arm}{sub} | {kind} | {e["books"]} | {len(e["new_books"])} | {e["n_loc"]} | {len(e["eye_new"])} | {len(e["lost"])} | {len(e["new_unl"])} | {len(res["labels"])} | '
                 f'{res["dec_mean"]:.1f} | {res["dec_p95"]:.1f} | {e["dplus"]:+.1f} | {res["fail_roi_per_frame"]:.1f} | {res["try_per_frame"]:.2f} | {e["n_out"]}·{e["n_fk"]} |')
    # 관문
    L += ['', '## 2. 관문 (Z·k, Zr·k, G1·k 마다; G2·4 와 all 안은 참고)', '',
          '| 안 | (가) R0 책 모두 | (나) 새 목록 밖 없음 | (나2) 2층 단위 ≤ 30 | (나2) 오독 0 | (나2) 눈 확인 남음 | (다) 라벨 12/12 | (라) +20 ms | 판정 |', '|---|---|---|---|---|---|---|---|---|']
    gate = {}
    for arm, e in ev.items():
        res, tr = arms[arm], e['tr']
        sub = bool(res.get('subset'))
        ga, gb = (not e['lost']) or sub, not e['new_unl']      # 부분 집합 안(참고 상한)은 (가)를 R0 전체와 맞댈 수 없어 적용하지 않는다
        g2cap = tr['cap_ok']
        g2wrong = not tr['wrong']
        npend = len(tr['pend']) + len(tr['unk'])
        gc = len(res['labels']) == 12
        gd = e['dplus'] <= 20 or sub
        failed = not (ga and gb and g2cap and g2wrong and gc)
        gate[arm] = dict(core=not failed, pend=npend, entry=gd)
        verdict = '탈락' if failed else ('통과' if npend == 0 else '눈 확인 후 판정')
        if not failed and not gd:
            verdict += ' / (라) 넘음'
        L.append(f'| {arm} | {"해당 없음(부분 집합)" if sub else "O" if ga else "X " + str(e["lost"])} | {"O" if gb else "X " + str(e["new_unl"])} | {"O" if g2cap else "X"} ({len(tr["t2"])}) | '
                 f'{"O" if g2wrong else "X (" + str(len(tr["wrong"])) + ")"} | {npend} (보류 {len(tr["pend"])}, 판단 불가 {len(tr["unk"])}) | {"O" if gc else "X"} ({len(res["labels"])}) | {"해당 없음" if sub else "O" if gd else "X"} ({e["dplus"]:+.1f}) | {verdict} |')
    # (나2) 셈 틀
    L += ['', '## 3. 대체 해독 출력의 위치 판정과 (나2) 셈 틀 (목록 안 문자열 출력만; 목록 밖은 (나))', '',
          '| 안 | 목록 안 출력 | 맞음 | 맞음(복수 해소) | 맞음(R0 자리 일치) | 다름 | 확인 불가 남음 | 2층 단위 | 3층 단위(표본) | 2층 눈: ok / wrong / label_error / 판단 불가 / 보류 | 3층 표본: wrong | 3층 wrong 0 이면 오독률 95% 상한 |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for arm, e in ev.items():
        c, tr = e['cnt1'], e['tr']
        rem = sum(n for v, n in c.items() if v.startswith('확인 불가'))
        t2u = tr['t2']

        def vc(units, v, arm=arm):
            return sum(1 for u in units if verd.get(arm, {}).get(u['key'], {}).get('v') == v)
        s3w = sum(1 for u in tr['wrong'] if u['tier'] == 3)
        cpu = f'{tr["cp"]:.1%}' if tr['cp'] is not None and s3w == 0 else '-'
        L.append(f'| {arm} | {sum(c.values())} | {c.get("맞음", 0)} | {c.get("복수 해소", 0)} | {c.get("R0 자리 일치", 0)} | {c.get("다름", 0)} | {rem} | {len(t2u)} | {len(tr["t3"])}({len(tr["s3"])}) | '
                 f'{vc(t2u, "ok")} / {vc(t2u, "wrong")} / {vc(t2u, "label_error")} / {vc(t2u, "unknown")} / {sum(1 for u in tr["pend"] if u["tier"] == 2)} | {s3w} | {cpu} |')
    # 눈 판정의 성격과 한계, 결과를 본 뒤 바꾼 것 (계획 10-11절, 계획 세션이 인정한 조건)
    L += ['', '### 3-1. "눈 확인"의 성격과 한계', '',
          '- 이 보고서의 "눈 확인"은 **자리 일관성 확인**이다. 숫자를 눈으로 읽은 것이 아니다(바코드 폭이 20~30 px 라 번호를 읽을 수 없다). 단위마다 crop 판을 눈으로 보고 ① 그 자리에 바코드가 있는지 확인하고, ② 목록 순서(출력 문자열의 4층 책 리스트 연번이 왼쪽 이웃 라벨 연번보다 크고 오른쪽 이웃보다 작으며 가장 가까운 이웃과 연번 차 ≤ 3)와 ③ Dynamsoft D2 가 같은 자리에서 같은 번호를 읽었고 D2·R0 가 다른 번호를 읽은 적 없음(독립 해독기)을 `exp/e13_eye_evidence.py` 로 기계 판정했다(`eye_evidence.md`, `eye_verdicts.json`).',
          '- 한계: 목록 순서로는 연번이 붙은 비슷한 번호(예: 0395348↔0395349)를 가를 수 없다. 단위 50건 모두 D2 가 같은 번호를 읽었다는 것이 실제 근거다.',
          '- 결과를 본 뒤 바꾼 것: (1) 목록 순서 규칙을 "두 번째로 가까운 이웃까지 연번 차 ≤ 3"에서 "가장 가까운 이웃만 ≤ 3"으로 고쳤다(고친 판을 쓴다). (2) 보고서 생성기가 13e 후보 고르기에서 (라)를 빠뜨린 것을 고쳤다(버그 수정; 관문은 (가)~(라) 전부).']
    ev_path = OUT / 'eye_evidence.json'
    if ev_path.exists():
        first_wrong = []
        for e in J(ev_path):
            bad = bool(e['d2_other_strings'] or e['r0_other_strings'])
            for sd, lb, d, sq, dl, same in e['nb']:
                if dl is not None and same and ((sd == 'L' and dl >= 0) or (sd == 'R' and dl <= 0) or abs(dl) > 3):
                    bad = True
            if bad:
                first_wrong.append(e)
        L += ['', '처음 규칙(모든 이웃 연번 차 ≤ 3)으로 하면 wrong 이 되는 단위(고친 규칙에서는 모두 ok):', '', '| 안 | 단위 | 처음 규칙에서의 (나2) | 이유 |', '|---|---|---|---|']
        for e in first_wrong:
            fa = [f'{sd}{lb} 연번 차 {dl:+d}' for sd, lb, d, sq, dl, same in e['nb'] if dl is not None and same and abs(dl) > 3]
            L.append(f'| {e["arm"]} | {e["key"]} | 탈락(wrong 1) | {", ".join(fa) or "순서 또는 상충"} (가장 가까운 이웃은 연번 차 ±1) |')
        L.append('')
        L.append('- 두 안(G1lru_1, G1lru_2)은 (라)에서 이미 넘으므로 판정은 같다.')
    # 새 책
    L += ['', '## 4. 새 책 (R0 이 못 읽고 이 안이 읽은 정답 책): 위치 확인(자동 맞음)과 눈 확인(자리 일관성 확인)', '',
          '| 안 | 새 책 | 위치 확인된 새 책 | 그중 목표 10권 | 그중 목표 밖 | 눈 확인 새 책 | 새 책 목록 (그룹, 위치 맞음 프레임 수) |', '|---|---|---|---|---|---|---|']
    for arm, e in ev.items():
        locd = {b: f for b, f in e['loc'].items() if f}
        desc = ', '.join(f'{b}({group_of(b)[:6]}, {len(e["loc"][b])})' + ('' if b in locd else ' 위치 미확인' + (' 눈 확인' if b in e['eye_new'] else '')) for b in e['new_books'])
        L.append(f'| {arm} | {len(e["new_books"])} | {len(locd)} | {sum(1 for b in locd if b in RS.TARGET10)} | {sum(1 for b in locd if b not in RS.TARGET10)} | {len(e["eye_new"])} | {desc} |')
    # 13e 후보 (등록 안 -> 사후 안)
    L += ['', '## 5. 13e 후보 규칙 (계획서 13d, 10-6, 10-9절)', '']
    cand = {}
    for arm, g in gate.items():
        if arm in REF_ARMS:
            continue
        fam, sel, k = fam_sel(arm)
        # 관문 = (가)~(라) 전부(계획 13d). (라) 는 실시간 진입 조건이라 후보 고르기에도 들어간다
        cand[arm] = dict(passed=g['core'] and g['pend'] == 0 and g['entry'], entry=g['entry'], n=ev[arm]['n_loc'], k=k, fam=fam, sel=sel, dplus=ev[arm]['dplus'])
    FORD = ['Z', 'Zr', 'G1']

    def best_in(sel):
        by_fam = {}
        for arm, c in cand.items():
            if c['sel'] != sel or not c['passed'] or c['n'] < 1:
                continue
            cur = by_fam.get(c['fam'])
            if cur is None or (c['n'], -c['k'], -c['dplus']) > (cand[cur]['n'], -cand[cur]['k'], -cand[cur]['dplus']):
                by_fam[c['fam']] = arm
        pick = None
        for f in FORD:
            if f not in by_fam:
                continue
            a_ = by_fam[f]
            simpler = [cand[by_fam[x]]['n'] for x in FORD[:FORD.index(f)] if x in by_fam]
            if simpler and cand[a_]['n'] < max(simpler) + 2:
                continue      # 더 복잡한 계열은 단순한 계열 최선보다 위치 확인된 새 책이 2권 이상 많아야 한다
            if pick is None or cand[a_]['n'] > cand[pick]['n'] or (cand[a_]['n'] == cand[pick]['n'] and cand[a_]['dplus'] < cand[pick]['dplus']):
                pick = a_
        return by_fam, pick
    reg_best, reg_pick = best_in('rank')
    L.append('- 등록 안: 관문을 지나고 위치 확인된 새 책 ≥ 1 인 계열별 최선: ' + (', '.join(f'{f}: {a_} (새 책 {cand[a_]["n"]}, +{cand[a_]["dplus"]:.1f} ms)' for f, a_ in reg_best.items()) or '없음'))
    L.append(f'- 등록 안에서 13e 로 보낼 안(더 복잡한 계열은 단순한 계열 최선보다 위치 확인된 새 책이 2권 이상 많아야 함): **{reg_pick or "없음"}**')
    reg_n = cand[reg_pick]['n'] if reg_pick else 0
    lru_best, lru_pick = best_in('lru')
    L.append('- 사후 안(lru): 관문을 지나고 새 책 ≥ 1 인 계열별 최선: ' + (', '.join(f'{f}: {a_} (새 책 {cand[a_]["n"]}, +{cand[a_]["dplus"]:.1f} ms)' for f, a_ in lru_best.items()) or '없음'))
    post_ok = lru_pick is not None and cand[lru_pick]['n'] >= reg_n + 2
    L.append(f'- 사후 안이 13e 후보가 되려면 등록 안 최선({reg_n}권, 없으면 0권)보다 위치 확인된 새 책이 2권 이상 많아야 한다: lru 최선 {lru_pick or "없음"} -> **{"후보 (같은 계열·k 의 S_rand 해독 1회를 더 돌린다)" if post_ok else "후보 아님"}**')
    for k in (1, 2, 4):
        z, zr, g = f'Z{k}', f'Zr{k}', f'G1_{k}'
        if all(x in cand for x in (z, zr, g)):
            better = cand[g]['passed'] and cand[g]['n'] > max(cand[z]['n'], cand[zr]['n'])
            same = cand[g]['passed'] and cand[g]['n'] == max(cand[z]['n'], cand[zr]['n']) and cand[g]['dplus'] < min(cand[z]['dplus'], cand[zr]['dplus'])
            L.append(f'- "Gallo 가 낫다" (등록, k={k}): G1·{k} 관문 {"통과" if cand[g]["passed"] else "탈락/미확정"}, 위치 확인된 새 책 G1 {cand[g]["n"]} 대 Z {cand[z]["n"]}, Zr {cand[zr]["n"]} → **{"낫다" if better or same else "Gallo 이득 없음"}**')
    for arm in cand:
        fam, sel, k = fam_sel(arm)
        if sel == 'lru':
            r = f'{fam}rand_{k}'
            if r in cand:
                L.append(f'- S_lru 대 S_rand ({fam}, k={k}): 위치 확인된 새 책 {cand[arm]["n"]} 대 {cand[r]["n"]} → {"LRU 가 무작위보다 낫다(2권 이상)" if cand[arm]["n"] >= cand[r]["n"] + 2 else "테두리를 뺀 실패 ROI 를 고르게 퍼뜨려 시도한 효과(LRU 우위 말하지 않음)"}')
    # 서가 분리
    L += ['', '## 6. 서가 분리 (E14 3-2 홀짝 규칙, 참고)', '',
          f'- 서가를 영상에 처음 나온 순서로 세운 번호: {dict(shelf_idx)}. 평가 서가 = 짝수 번째: {sorted(eval_shelves)}', '', '| 안 | 위치 확인된 새 책 중 평가 서가 | 목록 |', '|---|---|---|']
    for arm, e in ev.items():
        loc = [b for b, f in e['loc'].items() if f]
        ev_b = [b for b in loc if gt_shelf.get(b) in eval_shelves]
        L.append(f'| {arm} | {len(ev_b)} | {ev_b} |')
    # C1 4권
    L += ['', '## 7. C1 4권·A-6 3권(참고, 목표 밖): 안별 출력과 위치 판정 (자동 의심 표시, 눈 확인 대상)', '', '| 안 | ' + ' | '.join(RS.C1 + A6) + ' |', '|---|' + '---|' * len(RS.C1 + A6)]
    for arm, e in ev.items():
        row = []
        for b in RS.C1 + A6:
            its = [o for o in e['outs'] if o['text'] == b]
            if not its:
                row.append('-')
            else:
                row.append(f'{len(its)}회: ' + ', '.join(f'{n} {c}' for n, c in Counter(o['v'] for o in its).items()) + f', ROI 덮음 {sum(1 for o in its if cx.li.covers(o["k"], o["roi"], b))}')
        L.append(f'| {arm} | ' + ' | '.join(row) + ' |')
    L += ['', '- 위치 판정 "맞음" + 덮는 ROI 가 있으면 E10 의 C1 분류("위치, ROI 없음")가 틀렸다는 것(E12 D2 위치 확인에서 이미 확인, 계획 10-4절). C1·A-6 출력은 눈 확인 2층에 들어간다.']
    # 참고: E12 D2
    d2 = J(OUT.parent / 'e12/offline/D2.json')
    d2new = sorted(t for t in d2['texts'] if t in GT and t not in set(r0['texts']))
    L += ['', '## 8. 참고 행: E12 D2 (zxing 먼저, 못 읽은 ROI 에만 Dynamsoft)', '', f'- D2 가 R0 보다 더 읽은 정답 책 {len(d2new)}권: ' + ', '.join(f'{b}({group_of(b)[:6]})' for b in d2new), f'- D2 dec 평균 {d2["dec_mean"]:.1f} ms (P95 {d2["dec_p95"]:.1f}), 정답 책 {d2["tp"]}']
    # 재부팅 전후 비교 (12-16 20:31 전원 차단, 12-17 23:52 R0 부터 다시 시작)
    if (OUT / 'offline_precrash' / 'R0.json').exists():
        import precrash_cmp as PC
        L += ['', '## 9. 재부팅 뒤 다시 돈 R0·Z1 과 꺼지기 전(12-16, `offline_precrash/`) R0·Z1 의 출력 비교', '',
              '- 12-16 20:31 보드 전원이 꺼져 13d 큐가 R0·Z1 까지만 돌고 끊겼다. 계획 세션·사용자 승인으로 12-17 23:52 에 R0 부터 다시 돌렸다(13c 는 그대로). 꺼지기 전 R0·Z1 은 보존했다.',
              '- 재부팅으로 임시 폴더의 오염 기록기가 지워져 `exp/others_cpu.py` 로 같은 정의(E11 9-5절)로 다시 썼다. 이 보고서의 모든 안은 새 기록기로 오염 판정을 했다(전부 others_user <= 0.19).', '',
              '| 안 | 비교 결과 | 항목 | dec 평균 전 → 후 ms | P95 전 → 후 ms | 대체 출력 수 |', '|---|---|---|---|---|---|']
        for pa in ('R0', 'Z1'):
            if (OUT / 'offline_precrash' / f'{pa}.json').exists() and (OUT / 'offline' / f'{pa}.json').exists():
                ok, chk, pa_, pb_ = PC.compare(pa)
                L.append(f'| {pa} | {"전부 같음" if ok else "**다름**"} | ' + ', '.join(f'{k} {"같음" if v else "다름"}' for k, v in chk.items()) + f' | {pa_["dec_mean"]:.2f} → {pb_["dec_mean"]:.2f} | {pa_["dec_p95"]:.1f} → {pb_["dec_p95"]:.1f} | {len(pb_["fb_log"])} |')
    (OUT / 'offline.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    slim = {a_: {k_: v for k_, v in e.items() if k_ not in ('tr', 'units', 'outs')} for a_, e in ev.items()}
    json.dump(slim, open(OUT / 'offline_eval.json', 'w'), ensure_ascii=False, indent=1, default=str)
    print('\n'.join(L))


# ------------------------------------------------------------------ eye
def cmd_eye(a):
    arms = load_arms()
    res = arms[a.arm]
    cx = Ctx()
    verd = J(VERD) if VERD.exists() else {}
    outs = [dict(k=e['k'], text=e['text'], c=e['c'], roi=e['roi']) for e in res['fb_log']]
    classify(outs, cx)
    units = make_units(outs, cx)
    tr = tier_report(units, verd.get(a.arm, {}))
    todo = [u for u in tr['t2'] + tr['s3'] if u['key'] not in verd.get(a.arm, {})]
    od = OUT / 'eye'
    od.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(RS.VIDEO)
    tiles, meta = [], []
    for n, u in enumerate(todo):
        o = u['rep']
        cap.set(cv2.CAP_PROP_POS_FRAMES, o['k'])
        ok, f = cap.read()
        x1, y1, x2, y2 = o['roi']
        pad = 25
        crop = f[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        h = 240
        im = cv2.resize(crop, (max(40, min(220, int(crop.shape[1] * h / max(crop.shape[0], 1)))), h), interpolation=cv2.INTER_CUBIC)
        c0 = o['c'] or [(x1 + x2) / 2, (y1 + y2) / 2]
        wx1, wx2 = int(max(0, c0[0] - 260)), int(min(1920, c0[0] + 260))
        ctxim = cv2.resize(f[:, wx1:wx2], (int(240 * (wx2 - wx1) / 1080), 240), interpolation=cv2.INTER_AREA)
        canvas = np.full((h + 46, 220 + ctxim.shape[1], 3), 255, np.uint8)
        canvas[:h, :im.shape[1]] = im
        canvas[:h, 220:] = ctxim
        cv2.putText(canvas, f'#{n} {u["text"]} T{u["tier"]}', (2, h + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, f'k{o["k"]} {o["v"][:18]} n={len(u["outs"])}', (2, h + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(canvas)
        near = []
        for tid, b, src in cx.li.idx.get(o['k'], []):
            lab = cx.tracks[tid]['label']
            if lab and o['c']:
                near.append(((b[0] + b[2]) / 2 - o['c'][0], lab))
        left = sorted([x for x in near if x[0] < 0], key=lambda z: -z[0])[:2]
        right = sorted([x for x in near if x[0] >= 0], key=lambda z: z[0])[:2]
        meta.append(dict(n=n, key=u['key'], tier=u['tier'], text=u['text'], new=u['new'], susp=u['susp'], k=o['k'], c=o['c'], vs=dict(u['vs']), outs=len(u['outs']), frames=sorted({x['k'] for x in u['outs']})[:8],
                         track_labels=sorted({cx.tracks[t]['label'] or '-' for t in u['tids']}), left=[(l, round(d)) for d, l in left], right=[(l, round(d)) for d, l in right]))
    per = 6
    for pi in range(0, len(tiles), per):
        grp = tiles[pi:pi + per]
        wmax = max(t.shape[1] for t in grp)
        rows = [np.hstack([t, np.full((t.shape[0], wmax - t.shape[1], 3), 255, np.uint8)]) for t in grp]
        cv2.imwrite(str(od / f'{a.arm}_{pi // per + 1}.png'), np.vstack(rows))
    (od / f'{a.arm}_units.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'{a.arm}: 2층 단위 {len(tr["t2"])} (상한 {CAP2}), 3층 단위 {len(tr["t3"])} (표본 {len(tr["s3"])}), 눈으로 볼 것 {len(todo)}개, 판 {(len(tiles) + per - 1) // per}장 -> {od}')
    for m in meta:
        print(f'  #{m["n"]} T{m["tier"]} {m["key"]} 출력 {m["outs"]} {m["vs"]} 트랙 라벨 {m["track_labels"]} 왼쪽 {m["left"]} 오른쪽 {m["right"]}')


# ------------------------------------------------------------------ tiercheck (E12 D2 로 틀 구현 확인)
def cmd_tiercheck(a):
    cx = Ctx()
    rec = J(OUT.parent / 'e12/d2_loc_records.json')
    outs = []
    for r in rec['recs']:
        for x in r['dyn']:
            for t, p in x['outs']:
                outs.append(dict(k=r['k'], text=t, c=p, roi=x['roi']))
    classify(outs, cx)
    inc = [o for o in outs if incat(o['text'])]
    unv = [o for o in inc if o['v'] != '맞음']
    print(f'D2 출력 {len(outs)}, 목록 안 {len(inc)}, 확인 불가·다름 {len(unv)}: {dict(Counter(o["v"] for o in unv))}')
    print(f'1층 해소: {dict(Counter(o["res"] for o in inc if o["res"]))}')
    units = make_units(outs, cx)
    t2 = [u for u in units if u['tier'] == 2]
    t3 = [u for u in units if u['tier'] == 3]
    print(f'단위 {len(units)}: 2층 {len(t2)} (R0 미독 {sum(1 for u in t2 if u["new"])}, 기독 {sum(1 for u in t2 if not u["new"])}), 3층 {len(t3)}  (비판 계산: 2층 20 = 미독 5 + 기독 15, 3층 56)')
    print('2층 단위:', [(u['text'], u['rep']['k'], dict(u['vs'])) for u in t2])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    e = sp.add_parser('eye')
    e.add_argument('arm')
    sp.add_parser('report')
    sp.add_parser('tiercheck')
    a = ap.parse_args()
    {'eye': cmd_eye, 'report': cmd_report, 'tiercheck': cmd_tiercheck}[a.cmd](a)
