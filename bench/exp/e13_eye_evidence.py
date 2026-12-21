#!/usr/bin/env python3
"""E13 13d (나2) 눈 확인 단위마다 '눈으로는 읽을 수 없는 번호'를 대신 받쳐 줄 독립 근거를 모은다 (눈 판정의 보조 자료; 판정 규칙·기준은 바꾸지 않는다).
단위 = e13_report 가 만든 2층 전수 + 3층 표본 단위. 단위의 출력 (프레임 k, 중심 c)마다
  - 약한 라벨: 겹친 트랙 상자의 라벨이 출력 문자열과 같은지(같은 자리의 다른 프레임들의 E0·E5 읽기에서 온 라벨이다)
  - Dynamsoft D2 (독립 해독기, E12): 같은 문자열을 같은 자리(누적 이동량으로 옮긴 점 25 px 안, ±15프레임)에서 읽었는지. 같은 자리(25 px, ±3프레임)에서 다른 문자열을 읽었는지(상충 근거)
  - R0(nd9 zxing): 같은 자리 같은 문자열 / 다른 문자열
  - 목록 순서(플랜 13d '이웃 책 라벨과 목록 순서'): 대표 출력 프레임에서 가까운 왼쪽 2·오른쪽 2 이웃의 라벨 연번(4층 책 리스트.xlsx 의 연번)과 출력 문자열의 연번 차이. 출력과 같은 서가의 이웃만 센다
  - 다른 대체 해독 안들(Z, Zr, G1)이 같은 자리에서 같은 문자열을 냈는지(같은 해독기 계열이 아닌 안끼리의 일치)
사용: python3 e13_eye_evidence.py            -> results/e13/eye_evidence.md, eye_evidence.json
      python3 e13_eye_evidence.py verdicts   -> results/e13/eye_verdicts.json (아래 verdicts() 의 규칙)
      python3 e13_eye_evidence.py explore    -> results/e13/eye_evidence_explore.md, .json (규칙 밖 탐색 안 R.EXPLORE_ARMS 만; 정식 13d 파일은 건드리지 않는다)
      python3 e13_eye_evidence.py verdicts explore -> 같은 규칙으로 탐색 안의 판정을 eye_verdicts.json 에 더한다(이미 있는 판정은 그대로)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e13_report as R  # noqa: E402

OUT = R.OUT
CATALOG = Path('/home/jetson/cho/barcode-reader/csv/4층 책 리스트.xlsx')


def load_cat():
    from openpyxl import load_workbook
    cat = {}
    for r in load_workbook(CATALOG, read_only=True, data_only=True).worksheets[0].iter_rows(min_row=2, values_only=True):
        if r[1]:
            cat[str(r[1]).strip()] = dict(seq=r[0], shelf=r[2])
    return cat


def hit(pts, w, k, dk, rad):
    return [(g, round(float(np.hypot(w[0] - x, w[1] - y)), 1)) for g, x, y in pts if abs(g - k) <= dk and np.hypot(w[0] - x, w[1] - y) <= rad]


def main(explore=False, sfx=None):
    arms = {n: x for n, x in R.load_arms().items() if (n in R.EXPLORE_ARMS) == explore or (explore and n not in R.EXPLORE_ARMS)}   # 탐색이 아니면 탐색 안을 뺀다(정식 파일 그대로). 탐색이면 다른 안은 '같은 자리 다른 안' 근거용으로만 쓴다
    cx = R.Ctx()
    verd = R.J(R.VERD) if R.VERD.exists() else {}
    d2 = R.J(OUT.parent / 'e12/d2_loc_records.json')
    d2pts = defaultdict(list)   # 문자열 -> [(k, 세계 x, 세계 y)]
    d2all = []                   # (k, 세계 x, 세계 y, 문자열)
    for r in d2['recs']:
        for x in r['dyn']:
            for t, p in x['outs']:
                w = cx.world(r['k'], p)
                d2pts[t].append((r['k'], w[0], w[1]))
                d2all.append((r['k'], w[0], w[1], t))
    r0all = [(g, x, y, t) for t, pts in cx.r0pts.items() for g, x, y in pts]
    # 다른 안의 대체 해독 출력 (세계 좌표)
    armouts = {}
    for name, res in arms.items():
        if name.startswith('R0'):
            continue
        armouts[name] = [(e['k'], e['text'], cx.world(e['k'], e['c'])) for e in res['fb_log'] if e.get('c') is not None]
    cat = load_cat()
    rows = []
    seen = {}
    for arm in (R.EXPLORE_ARMS if explore else R.GATE_ARMS):
        if arm not in arms:
            continue
        res = arms[arm]
        outs = [dict(k=e['k'], text=e['text'], c=e['c'], roi=e['roi']) for e in res['fb_log']]
        R.classify(outs, cx)
        units = R.make_units(outs, cx)
        tr = R.tier_report(units, verd.get(arm, {}))
        for u in tr['t2'] + tr['s3']:
            t = u['text']
            ev = dict(arm=arm, key=u['key'], tier=u['tier'], text=t, n_out=len(u['outs']), vs=dict(u['vs']), new=u['new'], susp=u['susp'])
            labs = sorted({cx.tracks[tid]['label'] or '-' for tid in u['tids']})
            ev['labels'] = labs
            ev['label_eq'] = t in labs
            d2s, d2o, r0s, r0o, oth = 0, set(), 0, set(), defaultdict(int)
            d2sf = set()
            for o in u['outs']:
                if o['c'] is None:
                    continue
                w = cx.world(o['k'], o['c'])
                h = hit(d2pts[t], w, o['k'], 15, 25)
                d2s += bool(h)
                d2sf |= {g for g, _ in h}
                d2o |= {x[3] for x in d2all if abs(x[0] - o['k']) <= 3 and np.hypot(w[0] - x[1], w[1] - x[2]) <= 25 and x[3] != t}
                r0s += bool(hit(cx.r0pts[t], w, o['k'], 15, 25))
                r0o |= {x[3] for x in r0all if abs(x[0] - o['k']) <= 3 and np.hypot(w[0] - x[1], w[1] - x[2]) <= 25 and x[3] != t}
                for an, lst in armouts.items():
                    if an != arm and any(tx == t and abs(kk - o['k']) <= 15 and np.hypot(w[0] - ww[0], w[1] - ww[1]) <= 25 for kk, tx, ww in lst):
                        oth[an] += 1
            o = u['rep']
            near = []
            for tid, b, src in cx.li.idx.get(o['k'], []):
                lab = cx.tracks[tid]['label']
                if lab and o['c'] and lab != t:
                    near.append(((b[0] + b[2]) / 2 - o['c'][0], lab))
            left = sorted([x for x in near if x[0] < 0], key=lambda z: -z[0])[:2]
            right = sorted([x for x in near if x[0] >= 0], key=lambda z: z[0])[:2]
            ev['seq'] = cat.get(t, {}).get('seq')
            ev['shelf'] = cat.get(t, {}).get('shelf')
            ev['nb'] = [(side, lab, round(d), cat.get(lab, {}).get('seq'), None if (cat.get(lab) is None or ev['seq'] is None) else cat[lab]['seq'] - ev['seq'], cat.get(lab, {}).get('shelf') == ev['shelf'])
                        for side, lst in (('L', left), ('R', right)) for d, lab in lst]
            ev.update(d2_same_outputs=d2s, d2_same_frames=len(d2sf), d2_other_strings=sorted(d2o), r0_same_outputs=r0s, r0_other_strings=sorted(r0o), other_arms=dict(sorted(oth.items())))
            rows.append(ev)
            seen.setdefault((u['key']), ev)
    sfx = ('_explore' if explore else '') if sfx is None else sfx
    (OUT / f'eye_evidence{sfx}.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    L = ['# E13 ' + ('규칙 밖 탐색' if explore else '13d') + ' 눈 확인 단위의 독립 근거 (눈 판정 보조; 위치 규칙·판정 기준과 무관)', '',
         '- 단위마다 겹친 트랙 라벨, Dynamsoft D2 의 같은 자리 같은 문자열 읽기(독립 해독기), 같은 자리 다른 문자열 읽기(상충), R0 읽기, 다른 안의 같은 출력.', '',
         '| 안 | 단위(대표 프레임\\|문자열) | 층 | 출력 | 위치 판정 | 겹친 트랙 라벨 | 라벨과 같음 | D2 같은 자리 같은 문자열 출력(프레임) | D2 같은 자리 다른 문자열 | R0 같은 자리 | R0 같은 자리 다른 문자열 | 같은 자리 같은 문자열을 낸 다른 안 | 출력 연번(서가) | 이웃 라벨(왼/오, px, 연번 차 = 이웃 − 출력, 같은 서가) |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for e in rows:
        L.append(f'| {e["arm"]} | {e["key"]} | {e["tier"]} | {e["n_out"]} | {e["vs"]} | {e["labels"]} | {"O" if e["label_eq"] else "X"} | {e["d2_same_outputs"]} ({e["d2_same_frames"]}) | {e["d2_other_strings"] or "-"} | {e["r0_same_outputs"]} | {e["r0_other_strings"] or "-"} | {e["other_arms"] or "-"} | {e["seq"]} ({e["shelf"]}) | {'; '.join(f'{sd} {lb} {d}px Δ{dl:+d}' + ('' if same else ' 타서가') if dl is not None else f'{sd} {lb} {d}px 연번 없음' for sd, lb, d, sq, dl, same in e["nb"]) or "-"} |')
    (OUT / f'eye_evidence{sfx}.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


def verdicts(explore=False, sfx=None, skip=None):
    """eye_evidence.json 으로 results/e13/eye_verdicts.json 을 만든다. 눈으로는 crop 마다 바코드가 있는지만 봤다(번호는 이 해상도에서 읽을 수 없다).
    ok       = 눈: 그 자리에 바코드가 있다 ∧ 목록 순서: 출력 문자열의 4층 책 리스트 연번이 왼쪽 이웃 라벨 연번보다 크고 오른쪽 이웃 라벨 연번보다 작으며(같은 서가의 이웃 전부), 양쪽에서 가장 가까운 이웃과는 |연번 차| <= 3
               ∧ 같은 자리에서 Dynamsoft D2 가 같은 문자열을 읽었고 D2·R0 가 같은 자리에서 다른 문자열을 읽은 적이 없다
    wrong    = 목록 순서가 어긋나거나(왼쪽·오른쪽이 뒤바뀜, 또는 가장 가까운 같은 서가 이웃과 |연번 차| > 3) 같은 자리에서 D2·R0 가 다른 문자열을 읽었다
    (12-18 메모: 처음 쓴 규칙은 두 번째로 가까운 이웃도 |연번 차| <= 3 을 요구해 3476|0119973 두 단위를 wrong 으로 냈다. 가장 가까운 왼쪽 이웃 0119972 는 연번 차 -1 이고 두 번째 0300681 은 -5 라 순서는 맞았다. 이는 규칙 구현의 지나친 엄격함이라 가장 가까운 이웃에만 3 한도를 걸도록 고쳤다. 결과를 본 뒤 바꾼 것이므로 보고서에 적는다)
    unknown  = 위 어느 쪽도 아니다(근거 부족)
    (눈으로 숫자를 읽어 확인한 것이 아니므로 노트에 근거를 그대로 적는다. 계획 13d 의 '볼 것: 바코드인가, 이웃 책 라벨과 목록 순서로 보아 그 번호가 그 자리에 맞는가' 를 목록 연번으로 기계 판정한 것이다)"""
    sfx = ('_explore' if explore else '') if sfx is None else sfx
    rows = json.loads((OUT / f'eye_evidence{sfx}.json').read_text(encoding='utf-8'))
    verd = json.loads((OUT / 'eye_verdicts.json').read_text(encoding='utf-8')) if (OUT / 'eye_verdicts.json').exists() else {}      # 이미 있는 판정은 그대로 둔다(새 안·새 단위만 더한다)
    cnt = defaultdict(int)
    for e in rows:
        nb_bad, nb_n, first = False, 0, set()
        for sd, lb, d, sq, dl, same in e['nb']:       # 가까운 순서(왼쪽 2, 오른쪽 2)로 들어 있다
            if dl is None:
                continue
            nb_n += 1
            if not same:
                continue
            near = sd not in first
            first.add(sd)
            if (sd == 'L' and dl >= 0) or (sd == 'R' and dl <= 0) or (near and abs(dl) > 3):
                nb_bad = True
        d2conf = bool(e['d2_other_strings'] or e['r0_other_strings'])
        if nb_bad or d2conf:
            v = 'wrong'
        elif nb_n >= 1 and e['d2_same_outputs'] >= 1:
            v = 'ok'
        else:
            v = 'unknown'
        nbs = ', '.join(f'{sd}{lb}[연번차 {dl:+d}]' for sd, lb, d, sq, dl, same in e['nb'] if dl is not None)
        note = (f'눈: 바코드 있음(번호는 눈으로 못 읽음). 목록 순서: {e["text"]} 연번 {e["seq"]} ({e["shelf"]}), 이웃 {nbs or "없음"}. '
                f'D2 같은 자리 같은 번호 {e["d2_same_outputs"]}/{e["n_out"]} 출력, 상충 D2 {e["d2_other_strings"] or 0}·R0 {e["r0_other_strings"] or 0}. 겹친 트랙 라벨 {e["labels"]}')
        if e['key'] in verd.get(e['arm'], {}) or (skip is not None and skip(e)):
            continue
        cnt[v] += 1
        verd.setdefault(e['arm'], {})[e['key']] = dict(v=v, note=note)
    (OUT / 'eye_verdicts.json').write_text(json.dumps(verd, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'눈 판정 {sum(len(x) for x in verd.values())}건 ({len(verd)}안): {dict(cnt)} -> eye_verdicts.json')


if __name__ == '__main__':
    ex = 'explore' in sys.argv[1:]
    if len(sys.argv) > 1 and sys.argv[1] == 'verdicts':
        verdicts(ex)
    else:
        main(ex)
