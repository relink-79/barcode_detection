#!/usr/bin/env python3
"""E14 14c (나2) 눈 확인: 단위 모으기, 눈 확인용 crop 판, 독립 근거, 판정. e13_eye_evidence.py 와 **같은 규칙**(E13 최종판, 12-18 수정 포함)을 E14 안(results/e14/offline, ·c 안은 <안>_c)에 적용한다. 규칙·기준은 바꾸지 않는다.

  units  <안>...      안마다 2층 전수 + 3층 표본 단위 수와, 안 전체에서 겹치는 단위(대표 프레임|문자열)를 뺀 개수
  plates <안>...      겹치지 않는 단위의 crop 판 -> results/e14/eye/plates_N.png, plates_units.json (눈으로 본다)
  evidence <안>...    단위마다 독립 근거(약한 라벨, Dynamsoft D2 같은 자리 같은 문자열·상충, R0, 목록 순서, 다른 안) -> results/e14/eye_evidence.json, eye_evidence.md
  verdicts <안>...    규칙대로 results/e14/eye_verdicts.json 에 판정을 더한다(이미 있는 판정은 그대로). 눈으로 본 결과는 results/e14/eye_plate_view.json {"<대표 프레임>|<문자열>": "bar"|"nobar"} 에서 읽는다:
                      'bar' 이어야 ok 가 될 수 있고, 'nobar' 이면 wrong, 파일에 없으면 unknown(보류)이다.
판정 규칙 (E13 13d eye_evidence.verdicts 와 같다)
  ok      = 눈: 그 자리에 바코드가 있다 ∧ 목록 순서: 출력 문자열의 4층 책 리스트 연번이 왼쪽 이웃 라벨 연번보다 크고 오른쪽 이웃 라벨 연번보다 작으며(같은 서가의 이웃 전부), 양쪽에서 가장 가까운 이웃과는 |연번 차| <= 3
            ∧ 같은 자리에서 Dynamsoft D2 가 같은 문자열을 읽었고 D2·R0 가 같은 자리에서 다른 문자열을 읽은 적이 없다
  wrong   = 목록 순서가 어긋나거나(왼쪽·오른쪽이 뒤바뀜, 또는 가장 가까운 같은 서가 이웃과 |연번 차| > 3) 같은 자리에서 D2·R0 가 다른 문자열을 읽었다, 또는 눈으로 본 자리에 바코드가 없다
  unknown = 위 어느 쪽도 아니다(근거 부족)
눈으로는 번호를 읽을 수 없다(바코드 폭이 20~30 px). 눈은 "그 자리에 바코드가 있는가"만 본다. 노트에 그대로 적는다.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e14_report as R14  # noqa: E402
import e13_report as ER  # noqa: E402
import e13_eye_evidence as EE  # noqa: E402  (hit, load_cat 만 가져다 쓴다. 읽기만)
import e13_motion  # noqa: E402
import roi_sets as RS  # noqa: E402

OUT = R14.OUT
EYE = OUT / 'eye'
VIEW = OUT / 'eye_plate_view.json'
EV_JSON, EV_MD = OUT / 'eye_evidence.json', OUT / 'eye_evidence.md'


def build_arms(names):
    arms = R14.load_all()
    PX, PY = e13_motion.load()
    out = {}
    for n in names:
        base = n[:-2] if n.endswith('_c') else n
        out[n] = R14.make_c(arms[base], PX, PY) if n.endswith('_c') else arms[base]
    return arms, out


def units_of(res, verd_arm, cx):
    outs = [dict(k=e['k'], text=e['text'], c=e['c'], roi=e['roi']) for e in res['fb_log']]
    ER.classify(outs, cx)
    units = ER.make_units(outs, cx)
    tr = ER.tier_report(units, verd_arm)
    return outs, units, tr


def cmd_units(names):
    _, sel = build_arms(names)
    cx = ER.Ctx()
    allk = {}
    for n in names:
        _, units, tr = units_of(sel[n], {}, cx)
        ks = [u['key'] for u in tr['t2'] + tr['s3']]
        for k in ks:
            allk.setdefault(k, []).append(n)
        print(f'{R14.pretty(n)}: 2층 {len(tr["t2"])} (상한 {ER.CAP2}), 3층 {len(tr["t3"])} (표본 {len(tr["s3"])}) -> 눈 확인 단위 {len(ks)}')
    print(f'겹치지 않는 단위 {len(allk)}개 (안별 합 {sum(len(v) for v in allk.values())})')


def cmd_plates(names):
    arms, sel = build_arms(names)
    cx = ER.Ctx()
    first, members = {}, defaultdict(list)
    for n in names:
        _, units, tr = units_of(sel[n], {}, cx)
        for u in tr['t2'] + tr['s3']:
            first.setdefault(u['key'], (n, u))
            members[u['key']].append(R14.pretty(n))
    EYE.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(RS.VIDEO)
    tiles, meta = [], []
    for i, (key, (n, u)) in enumerate(sorted(first.items(), key=lambda kv: (int(kv[0].split('|')[0]), kv[0]))):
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
        cv2.putText(canvas, f'#{i} {u["text"]} T{u["tier"]}', (2, h + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, f'k{o["k"]} {o["v"][:18]} n={len(u["outs"])}', (2, h + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(canvas)
        meta.append(dict(n=i, key=key, tier=u['tier'], text=u['text'], first_arm=n, arms=members[key]))
    per = 6
    for pi in range(0, len(tiles), per):
        grp = tiles[pi:pi + per]
        wmax = max(t.shape[1] for t in grp)
        rows = [np.hstack([t, np.full((t.shape[0], wmax - t.shape[1], 3), 255, np.uint8)]) for t in grp]
        cv2.imwrite(str(EYE / f'plates_{pi // per + 1}.png'), np.vstack(rows))
    (EYE / 'plates_units.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'단위 {len(tiles)}개, 판 {(len(tiles) + per - 1) // per}장 -> {EYE}/plates_N.png (한 판에 6개, #번호 순서는 plates_units.json)')
    for m in meta:
        print(f'  #{m["n"]} {m["key"]} T{m["tier"]} 안: {", ".join(m["arms"])}')


def cmd_evidence(names):
    arms, sel = build_arms(names)
    cx = ER.Ctx()
    verd = R14.J(R14.VERD) if R14.VERD.exists() else {}
    d2 = R14.J(ROOT_E12 / 'd2_loc_records.json')
    d2pts, d2all = defaultdict(list), []
    for r in d2['recs']:
        for x in r['dyn']:
            for t, p in x['outs']:
                w = cx.world(r['k'], p)
                d2pts[t].append((r['k'], w[0], w[1]))
                d2all.append((r['k'], w[0], w[1], t))
    r0all = [(g, x, y, t) for t, pts in cx.r0pts.items() for g, x, y in pts]
    raw = {n: [(e['k'], e['text'], cx.world(e['k'], e['c'])) for e in res['fb_log'] if e.get('c') is not None] for n, res in arms.items() if n not in R14.BASE_ARMS}
    cat = EE.load_cat()
    rows = []
    for arm in names:
        res = sel[arm]
        base = arm[:-2] if arm.endswith('_c') else arm
        _, units, tr = units_of(res, verd.get(arm, {}), cx)
        for u in tr['t2'] + tr['s3']:
            t = u['text']
            ev = dict(arm=arm, key=u['key'], tier=u['tier'], text=t, n_out=len(u['outs']), vs=dict(u['vs']), new=u['new'], susp=u['susp'])
            labs = sorted({cx.tracks[tid]['label'] or '-' for tid in u['tids']})
            ev['labels'], ev['label_eq'] = labs, t in labs
            d2s, d2o, r0s, r0o, oth = 0, set(), 0, set(), defaultdict(int)
            d2sf = set()
            for o in u['outs']:
                if o['c'] is None:
                    continue
                w = cx.world(o['k'], o['c'])
                h = EE.hit(d2pts[t], w, o['k'], 15, 25)
                d2s += bool(h)
                d2sf |= {g for g, _ in h}
                d2o |= {x[3] for x in d2all if abs(x[0] - o['k']) <= 3 and np.hypot(w[0] - x[1], w[1] - x[2]) <= 25 and x[3] != t}
                r0s += bool(EE.hit(cx.r0pts[t], w, o['k'], 15, 25))
                r0o |= {x[3] for x in r0all if abs(x[0] - o['k']) <= 3 and np.hypot(w[0] - x[1], w[1] - x[2]) <= 25 and x[3] != t}
                for an, lst in raw.items():
                    if an != base and not an.startswith('B2') and any(tx == t and abs(kk - o['k']) <= 15 and np.hypot(w[0] - ww[0], w[1] - ww[1]) <= 25 for kk, tx, ww in lst):
                        oth[an] += 1
            o = u['rep']
            near = []
            for tid, b, src in cx.li.idx.get(o['k'], []):
                lab = cx.tracks[tid]['label']
                if lab and o['c'] and lab != t:
                    near.append(((b[0] + b[2]) / 2 - o['c'][0], lab))
            left = sorted([x for x in near if x[0] < 0], key=lambda z: -z[0])[:2]
            right = sorted([x for x in near if x[0] >= 0], key=lambda z: z[0])[:2]
            ev['seq'], ev['shelf'] = cat.get(t, {}).get('seq'), cat.get(t, {}).get('shelf')
            ev['nb'] = [(side, lab, round(d), cat.get(lab, {}).get('seq'), None if (cat.get(lab) is None or ev['seq'] is None) else cat[lab]['seq'] - ev['seq'], cat.get(lab, {}).get('shelf') == ev['shelf'])
                        for side, lst in (('L', left), ('R', right)) for d, lab in lst]
            ev.update(d2_same_outputs=d2s, d2_same_frames=len(d2sf), d2_other_strings=sorted(d2o), r0_same_outputs=r0s, r0_other_strings=sorted(r0o), other_arms=dict(sorted(oth.items())))
            rows.append(ev)
    EV_JSON.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    L = ['# E14 14c 눈 확인 단위의 독립 근거 (눈 판정 보조; 위치 규칙·판정 기준과 무관)', '',
         '- 단위마다 겹친 트랙 라벨, Dynamsoft D2 의 같은 자리 같은 문자열 읽기(독립 해독기, E12), 같은 자리 다른 문자열 읽기(상충), R0 읽기, 같은 자리 같은 문자열을 낸 다른 안(B2·같은 안의 원 출력 제외).', '',
         '| 안 | 단위(대표 프레임\\|문자열) | 층 | 출력 | 위치 판정 | 겹친 트랙 라벨 | 라벨과 같음 | D2 같은 자리 같은 문자열 출력(프레임) | D2 같은 자리 다른 문자열 | R0 같은 자리 | R0 같은 자리 다른 문자열 | 다른 안 | 출력 연번(서가) | 이웃 라벨(왼/오, px, 연번 차 = 이웃 − 출력, 같은 서가) |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for e in rows:
        L.append(f'| {R14.pretty(e["arm"])} | {e["key"]} | {e["tier"]} | {e["n_out"]} | {e["vs"]} | {e["labels"]} | {"O" if e["label_eq"] else "X"} | {e["d2_same_outputs"]} ({e["d2_same_frames"]}) | {e["d2_other_strings"] or "-"} | {e["r0_same_outputs"]} | {e["r0_other_strings"] or "-"} | {e["other_arms"] or "-"} | {e["seq"]} ({e["shelf"]}) | '
                 + ('; '.join(f'{sd} {lb} {d}px Δ{dl:+d}' + ('' if same else ' 타서가') if dl is not None else f'{sd} {lb} {d}px 연번 없음' for sd, lb, d, sq, dl, same in e["nb"]) or '-') + ' |')
    EV_MD.write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(f'근거 {len(rows)}행 -> {EV_JSON}')


ROOT_E12 = R14.ROOT / 'results/e12'


def cmd_verdicts(names):
    rows = [e for e in json.loads(EV_JSON.read_text(encoding='utf-8')) if e['arm'] in names]
    view = json.loads(VIEW.read_text(encoding='utf-8')) if VIEW.exists() else {}
    verd = json.loads(R14.VERD.read_text(encoding='utf-8')) if R14.VERD.exists() else {}
    cnt = defaultdict(int)
    for e in rows:
        nb_bad, nb_n, first = False, 0, set()
        for sd, lb, d, sq, dl, same in e['nb']:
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
        seen = view.get(e['key'])
        if seen == 'nobar' or nb_bad or d2conf:
            v = 'wrong'
        elif seen == 'bar' and nb_n >= 1 and e['d2_same_outputs'] >= 1:
            v = 'ok'
        else:
            v = 'unknown'
        nbs = ', '.join(f'{sd}{lb}[연번차 {dl:+d}]' for sd, lb, d, sq, dl, same in e['nb'] if dl is not None)
        eye = {'bar': '눈: 바코드 있음', 'nobar': '눈: 바코드 없음', None: '눈: 아직 안 봄'}[seen]
        note = (f'{eye}(번호는 눈으로 못 읽음). 목록 순서: {e["text"]} 연번 {e["seq"]} ({e["shelf"]}), 이웃 {nbs or "없음"}. '
                f'D2 같은 자리 같은 번호 {e["d2_same_outputs"]}/{e["n_out"]} 출력, 상충 D2 {e["d2_other_strings"] or 0}·R0 {e["r0_other_strings"] or 0}. 겹친 트랙 라벨 {e["labels"]}')
        if e['key'] in verd.get(e['arm'], {}):
            continue
        cnt[v] += 1
        verd.setdefault(e['arm'], {})[e['key']] = dict(v=v, note=note)
    R14.VERD.write_text(json.dumps(verd, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'눈 판정 {sum(len(x) for x in verd.values())}건 ({len(verd)}안): 이번에 더한 것 {dict(cnt)} -> {R14.VERD}')


if __name__ == '__main__':
    cmd, names = sys.argv[1], sys.argv[2:]
    {'units': cmd_units, 'plates': cmd_plates, 'evidence': cmd_evidence, 'verdicts': cmd_verdicts}[cmd](names)
