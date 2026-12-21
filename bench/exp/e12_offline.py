#!/usr/bin/env python3
"""E12 오프라인: 영상 전체(4,337프레임)를 한 스레드로 호출(프레임 버림 없음). 계획서 plans/E12_decoder_compare_20261216.md
  smoke  : 12a 스모크. 80프레임(k 1370~1409, 3300~3339)으로 R0, D0, D1, D2, Q0, Q1, Q2 를 두 번씩 돌려 결정성, 라이선스(가림 표시), CPU 시간/경과, 연결, 안별 ms/프레임과 전체 소요 추정을 본다.
           results/e12/smoke.md 에 적는다. 어느 안이든 프레임당 1.5 초를 넘으면 계획 세션에 묻는다(이 스크립트는 경고만 출력한다).
  runs   : 12b. R0 → D0 → D1 → D2 → R0m → Q0 → Q1 → Q2 → R0b (계획서 3절). results/e12/offline/<안>.json  (단계 0 은 run_queue_e12.sh 가 안마다 앞에서 확인한다)
  report : (스모크 뒤 추가) results/e12/offline.md
실행: Dynamsoft 안은 환경변수 DYNAMSOFT_LICENSE_KEY 가 필요하다(키 파일의 내용을 실행할 때 환경변수로만 넘긴다. 이 스크립트는 키를 읽거나 쓰지 않는다).
  DYNAMSOFT_LICENSE_KEY="$(cat ~/.config/dbr/key)" venv-dbr/bin/python exp/e12_offline.py smoke
기준선 R0 = nd9 + dsc=0 (nd10 후보의 해독 옵션, 계획서 1·3절). exp/nd.py 는 고치지 않는다.
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from nd import NDPipeline  # noqa: E402
import recall  # noqa: E402
from e11_offline import frames, norm, R0S, J, others_for, OTH_MAX  # noqa: E402

OUT = ROOT / 'results/e12'
NFR = 4337
SPEC = R0S + ';dsc=0'
ORDER = ['R0', 'D0', 'D1', 'D2', 'R0m', 'Q0', 'Q1', 'Q2', 'R0b']
DESC = {'R0': 'nd9 + dsc=0 (zxing, 기준선)', 'D0': 'Dynamsoft 전체 프레임', 'D1': 'nd9 경로, ROI 해독만 Dynamsoft', 'D2': 'nd9 경로, zxing 이 못 읽은 ROI 만 Dynamsoft 이 다시',
        'R0m': 'R0 (중간 기준선)', 'Q0': 'Quagga2 전체 프레임', 'Q1': 'nd9 경로, ROI 해독만 Quagga2', 'Q2': 'nd9 경로, zxing 이 못 읽은 ROI 만 Quagga2 가 다시', 'R0b': 'R0 (뒤 기준선)'}
SMOKE_RANGES = [(1370, 40), (3300, 40)]  # E11 스모크와 같은 80프레임
MAX_S_PER_FRAME = 1.5  # 계획서 12a 4: 어느 안이든 넘으면 계획 세션에 묻는다
UNREG6 = {'0630666', '0727331', '0810276', '0810281', '0810284', '0810285'}  # 영상에 실제 있는 미등록 책 6권 (E14 계획서 0절, summary_results 3절. 프레임으로 확인한 기존 사실이고 E12 결과에서 나온 것이 아님)
E10_CAUSE = {  # E13 계획서 1절·E14 계획서 0절의 기존 분류 (R0 이 놓친 17권)
    '해독 강도 부족 (C4b)': ['0081421', '0343454', '0191833', '0250937', '0250932', '0125775', '0212787'],
    '소각도 회전': ['0390028', '0395348', '0395095'],
    '위치: ROI 없음 (C1)': ['0395094', '0395349', '0248921', '0149088'],
    '영상에 없음 (A-6 구간)': ['0810195', '0810196', '0810197'],
}
QUAGGA_MULTIPLE = True  #계획 세션 승인(E12 계획서 9-3절): Q0·Q1·Q2 모두 decoder.multiple = true, codeResult 가 있는 것만 채택


def build(arm):
    """안 이름 -> (파이프라인, reader 또는 None). Dynamsoft·Quagga2 는 여기서만 만든다."""
    base = arm[:2] if arm[:2] in ('D0', 'D1', 'D2', 'Q0', 'Q1', 'Q2') else 'R0'
    if base == 'R0':
        return NDPipeline(SPEC, 1920, 1080), None
    import dec_alt
    reader = dec_alt.DynamsoftReader() if base[0] == 'D' else dec_alt.QuaggaReader(multiple=QUAGGA_MULTIPLE)
    if base in ('D0', 'Q0'):
        return dec_alt.FullFrame(reader), reader
    return dec_alt.AltPipeline(SPEC, 1920, 1080, reader, 'replace' if base[1] == '1' else 'fallback'), reader


def _rd(reader):
    """reader 의 누적값 (호출 수, 왕복 wall, node wall, cpu)"""
    if reader is None:
        return (0, 0.0, 0.0, 0.0)
    if reader.name == 'quagga2':
        return (reader.calls, reader.wall_s, reader.node_s, reader.cpu_s())
    return (reader.calls, reader.wall_s, reader.wall_s, reader.cpu_s)


def run_arm(arm, ranges, keep=False, log=True):
    """ranges = [(시작 프레임, 개수)] 를 차례로 한 스레드로 호출한다. 워밍업은 첫 프레임을 3번(결과는 버림)."""
    pipe, reader = build(arm)
    try:
        f0 = next(iter(frames(1, ranges[0][0])))[1]
        for _ in range(3):
            pipe(f0)
        pw0 = (time.perf_counter(), time.process_time())
        r0 = _rd(reader)
        ms, calls, alt_ms, node_ms, texts, first, bytext, outs = [], [], [], [], set(), {}, collections.Counter(), []
        nfmt = 0
        oth = set(recall._GT['catalog_other'])
        unl = lambda t: t not in recall.GT and t not in oth and not recall.SHELF.fullmatch(t)  # 목록 밖 코드(11b 와 같은 분류)
        fpf = 0  # 목록 밖 코드가 하나라도 나온 프레임 수
        t_start = time.time()
        for s0, n in ranges:
            for k, f in frames(n, s0):
                a = _rd(reader)
                t = time.perf_counter()
                out = pipe(f)
                ms.append((time.perf_counter() - t) * 1e3)
                b = _rd(reader)
                calls.append(b[0] - a[0])
                alt_ms.append((b[1] - a[1]) * 1e3)
                node_ms.append((b[2] - a[2]) * 1e3)
                seen = set()
                for c in out:
                    if c['format'] != 'Code 128':
                        nfmt += 1
                    first.setdefault(c['text'], k)
                    texts.add(c['text'])
                    seen.add(c['text'])
                for tx in seen:
                    bytext[tx] += 1
                if any(unl(tx) for tx in seen):
                    fpf += 1
                if keep:
                    outs.append(norm(out))
                if log and k % 1000 == 0:
                    print(f'  k={k} 평균 {np.mean(ms):.1f} ms', flush=True)
        elapsed, cpu = time.perf_counter() - pw0[0], time.process_time() - pw0[1]
        r1 = _rd(reader)
        res = dict(ms=ms, calls=calls, alt_ms=alt_ms, node_ms=node_ms, texts=texts, first=first, by_text=bytext, outs=outs, n_other_format=nfmt, fp_frames=fpf,
                   elapsed=elapsed, proc_cpu_ratio=cpu / elapsed, t_start=t_start, t_end=time.time())
        if reader is not None:
            res['reader'] = dict(name=reader.name, version=reader.version, calls=r1[0] - r0[0], wall_s=r1[1] - r0[1], node_s=r1[2] - r0[2], cpu_s=r1[3] - r0[3],
                                 cpu_ratio=(r1[3] - r0[3]) / max(r1[1] - r0[1], 1e-9),  # Dynamsoft: 호출 안 프로세스 CPU / 호출 벽시계. Quagga2: Node 프로세스 CPU / Python 쪽 왕복 벽시계
                                 settings=getattr(reader, 'settings', None), node=getattr(reader, 'node_version', None), errors=getattr(reader, 'errors', 0),
                                 warn_calls=getattr(reader, 'warn_calls', 0))
        return res
    finally:
        if reader is not None:
            reader.close()


# ------------------------------------------------------------------ 스모크
def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def synth_roundtrip(reader):
    """합성 Code128 이미지의 해독 텍스트가 정확히 같은가(가림·변형 확인). reader 마다 [(입력, 읽힌 목록)] 를 돌려준다"""
    import zxingcpp
    rows = []
    for text in ('0372674', '0189293', '4F-1-A-1-f', '1367071507', '0329871703'):
        b = zxingcpp.write_barcode(zxingcpp.BarcodeFormat.Code128, text, width=max(400, 14 * len(text) + 150), height=120)
        a = np.array(b, dtype=np.uint8)
        a = a[..., 0] if a.ndim == 3 else a
        a = cv2.copyMakeBorder(a, 40, 40, 60, 60, cv2.BORDER_CONSTANT, value=255)
        rows.append((text, [t for f, t, v in reader.read(a)]))
    return rows


def cmd_smoke(a):
    OUT.mkdir(parents=True, exist_ok=True)
    arms = a.only.split(',') if a.only else ['R0', 'D0', 'D1', 'D2', 'Q0', 'Q1', 'Q2']
    R, L = {}, []
    for arm in arms:
        print(f'### {arm}: {DESC[arm]}', flush=True)
        r1 = run_arm(arm, SMOKE_RANGES, keep=True, log=False)
        r2 = run_arm(arm, SMOKE_RANGES, keep=True, log=False)
        R[arm] = (r1, r2)
        n = len(r1['ms'])
        same = r1['outs'] == r2['outs']
        per_frame = np.mean(r1['ms']) / 1e3
        est_s = per_frame * NFR
        rd = r1.get('reader')
        print(f'  프레임 {n}, 평균 {np.mean(r1["ms"]):.1f} ms/프레임 (2회: {np.mean(r2["ms"]):.1f}), 결정성(출력 완전 같음) {same}, 호출/프레임 {np.mean(r1["calls"]):.2f}, '
              f'reader ms/프레임 {np.mean(r1["alt_ms"]):.1f}, 프로세스 CPU/경과 {r1["proc_cpu_ratio"]:.2f}' + (f', reader CPU/경과 {rd["cpu_ratio"]:.2f}' if rd else '') +
              f', 전체 추정 {est_s / 60:.0f}분' + (' **1.5초/프레임 초과**' if per_frame > MAX_S_PER_FRAME else ''), flush=True)
    # ----------------------------------------- 점검
    oth = set(recall._GT['catalog_other'])
    known = set(recall.GT) | oth
    cat_all = sorted(known | {t for t in recall._GT.get('gt_shelves', [])})
    ref_texts = R['R0'][0]['texts'] if 'R0' in R else set()
    L += ['# E12 12a 스모크 (80프레임: k 1370~1409, 3300~3339, 안마다 2번)', '',
          f'- 시각 {time.strftime("%F %T")}. `exp/nd.py` sha256 `{hashlib.sha256((HERE / "nd.py").read_bytes()).hexdigest()}`',
          '- 시간 값은 스모크용 추정일 뿐이고 어디에도 판정에 쓰지 않는다(단계 0 없이 돈 80프레임이다).', '',
          '## 안별 요약', '',
          '| 안 | 내용 | 결정성(2회 출력 완전 같음) | ms/프레임 (1회, 2회) | 호출/프레임 | reader ms/프레임 (왕복) | 전체 4,337프레임 추정 | 1.5 s/프레임 | 프로세스 CPU/경과 | reader CPU/경과 (기준 ≤ 1.2) | 읽은 서로 다른 텍스트 | 형식 Code 128 아님 |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    flags = []
    for arm, (r1, r2) in R.items():
        same = r1['outs'] == r2['outs']
        rd = r1.get('reader')
        pf = np.mean(r1['ms']) / 1e3
        cpu_txt = '-' if not rd else f'{rd["cpu_ratio"]:.2f}' + (' **초과**' if rd['cpu_ratio'] > 1.2 else '')
        if rd and rd['cpu_ratio'] > 1.2:
            flags.append(f'{arm}: reader CPU/경과 {rd["cpu_ratio"]:.2f} > 1.2')
        if pf > MAX_S_PER_FRAME:
            flags.append(f'{arm}: {pf:.2f} s/프레임 > 1.5')
        if not same:
            flags.append(f'{arm}: 같은 안을 두 번 돌렸을 때 출력이 다르다')
        L.append(f'| {arm} | {DESC[arm]} | {"O" if same else "**X**"} | {np.mean(r1["ms"]):.1f}, {np.mean(r2["ms"]):.1f} | {np.mean(r1["calls"]):.2f} | {np.mean(r1["alt_ms"]):.1f} | {pf * NFR / 60:.0f}분 | {"**초과**" if pf > MAX_S_PER_FRAME else "O"} | '
                 f'{r1["proc_cpu_ratio"]:.2f} | {cpu_txt} | {len(r1["texts"])} | {r1["n_other_format"]} |')
    L += ['', '## 라이선스·가림 표시 확인 (평가판 키가 텍스트를 가리거나 바꾸는가)', '']
    mask_bad = []
    for arm in ('D0', 'D1', 'D2'):
        if arm not in R:
            continue
        r1 = R[arm][0]
        stars = sorted(t for t in r1['texts'] if '*' in t or not t.isprintable() or 'ttention' in t or 'valuat' in t or 'rial' in t)
        unk = sorted(t for t in r1['texts'] if t not in known and not recall.SHELF.fullmatch(t) and t not in ref_texts)
        near = []
        for t in unk:
            d, c = min((lev(t, c), c) for c in cat_all)
            if d <= 2:
                near.append((t, c, d))
        rd = r1['reader']
        L.append(f'- {arm}: 라이선스 초기화 코드는 어댑터가 0 또는 경고(−10076)만 허용한다(통과). 호출 중 경고 반환 {rd["warn_calls"]}회. 별표·제어문자·"Attention/Evaluation/Trial" 가 든 텍스트: {stars if stars else "없음"}. '
                 f'R0(zxing)이 같은 80프레임에서 읽지 않았고 목록(정답·다른 서가·서가 라벨)에도 없는 텍스트 {len(unk)}개: {unk[:12]}. 그중 목록 텍스트와 편집거리 ≤ 2 인 것(가려지거나 변형된 후보): {near if near else "없음"}')
        if stars or near:
            mask_bad.append(arm)
    # 합성 이미지 왕복
    try:
        import dec_alt
        rd = dec_alt.DynamsoftReader()
        rt = synth_roundtrip(rd)
        ok = all(t in got and len(got) == 1 for t, got in rt)
        L += ['', f'- 합성 Code128 왕복(Dynamsoft): ' + ', '.join(f'`{t}` → {got}' for t, got in rt) + f' → **{"정확히 같음" if ok else "다름(가림·변형 의심)"}**']
        if not ok:
            mask_bad.append('synth')
        L.append(f'- Dynamsoft 설정(되읽은 값): `{json.dumps(rd.settings, ensure_ascii=False)}`. SDK {rd.version}. 형식 제한 시험(합성 EAN-13·Code39·QR 은 읽히지 않아야 함)은 어댑터 개발 중 확인했다(읽히지 않음).')
    except Exception as e:  # DYNAMSOFT_LICENSE_KEY 가 없으면 여기서 멈춘다
        L.append(f'- 합성 왕복 시험을 못 했다: {type(e).__name__}: {str(e)[:120]}')
        mask_bad.append('synth-not-run')
    L += ['', '## 연결 점검 (Quagga2: 80프레임에서 아무것도 못 읽으면 연결·설정 오류부터 의심)', '']
    for arm in ('Q0', 'Q1', 'Q2'):
        if arm in R:
            r1 = R[arm][0]
            rd = r1['reader']
            L.append(f'- {arm}: 읽은 서로 다른 텍스트 {len(r1["texts"])}개, 왕복 ms/호출 {1e3 * rd["wall_s"] / max(rd["calls"], 1):.1f}, Node 안 ms/호출 {1e3 * rd["node_s"] / max(rd["calls"], 1):.1f}, 오류 응답 {rd["errors"]}, Node {rd["node"]}, Quagga2 {rd["version"]}, multiple={QUAGGA_MULTIPLE}')
    L += ['', '## 안별 읽은 텍스트 (80프레임, 목록 분류)', '']
    for arm, (r1, _) in R.items():
        gt = sorted(t for t in r1['texts'] if t in recall.GT)
        other = sorted(t for t in r1['texts'] if t in oth)
        shelf = sorted(t for t in r1['texts'] if recall.SHELF.fullmatch(t))
        unl = sorted(t for t in r1['texts'] if t not in known and not recall.SHELF.fullmatch(t))
        L.append(f'- {arm}: 정답 책 {len(gt)}, 다른 서가 책 {len(other)}, 서가 라벨 {len(shelf)}, 목록 밖 {len(unl)} {unl[:10]}')
    L += ['', '## 점검 결과', '']
    L += ([f'- **멈추고 보고할 것**: ' + '; '.join(flags)] if flags else ['- 1.5 s/프레임 초과, CPU 비율 초과, 결정성 위반 없음.'])
    L += ([f'- **평가판 가림·변형 의심: {mask_bad}** → 12b 전에 멈추고 계획 세션에 알린다.'] if mask_bad else ['- 평가판 가림·변형 의심 없음(별표·제어문자·편집거리 ≤ 2 의 새 텍스트 없음, 합성 왕복 정확히 같음).'])
    (OUT / 'smoke.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    sys.exit(7 if (flags or mask_bad) else 0)


# ------------------------------------------------------------------ 12b 실행
def cmd_runs(a):
    od = OUT / 'offline'
    od.mkdir(parents=True, exist_ok=True)
    for arm in (a.only.split(',') if a.only else ORDER):
        fn = od / f'{arm}.json'
        if fn.exists() and not a.force:
            print(f'건너뜀(이미 있음): {arm}')
            continue
        print(f'### {arm}: {DESC[arm]}', flush=True)
        r = run_arm(arm, [(0, NFR)])
        sc = recall.score(r['texts'])
        shelves = sorted(t for t in r['texts'] if recall.SHELF.fullmatch(t))
        res = dict(name=arm, desc=DESC[arm], spec=SPEC, tp=sc['tp'], other=sc['other'], false=sc['false'], missed=sc['missed'], texts=sorted(r['texts']), labels=shelves,
                   dec_mean=float(np.mean(r['ms'])), dec_p50=float(np.percentile(r['ms'], 50)), dec_p95=float(np.percentile(r['ms'], 95)),
                   calls_mean=float(np.mean(r['calls'])), alt_ms_mean=float(np.mean(r['alt_ms'])), node_ms_mean=float(np.mean(r['node_ms'])),
                   frames_by_text=dict(r['by_text']), fp_frames=r['fp_frames'], first_frame=r['first'], n_other_format=r['n_other_format'], proc_cpu_ratio=r['proc_cpu_ratio'], reader=r.get('reader'),
                   elapsed_s=round(r['elapsed']), t_start=r['t_start'], t_end=r['t_end'], nd_sha256=hashlib.sha256((HERE / 'nd.py').read_bytes()).hexdigest())
        fn.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
        np.save(od / f'{arm}_frame_ms.npy', np.array(r['ms'], dtype=np.float32))
        print(f'  {arm}: 정답 책 {sc["tp"]}/301 목록 밖 {sc["false"]} 라벨 {len(shelves)} dec 평균 {res["dec_mean"]:.1f} P95 {res["dec_p95"]:.1f} ms 호출/프레임 {res["calls_mean"]:.2f} ({res["elapsed_s"]} 초)', flush=True)
        if arm == 'R0' and not a.skip_regress:  # 회귀 확인: R0(nd9 + dsc=0) 의 코드 집합이 E11 11b 2차 B2 와 다르면 멈추고 보고한다
            b2 = J(ROOT / 'results/e11/offline_pass2/B2.json')
            same = set(res['texts']) == set(b2['texts']) and res['tp'] == b2['tp'] and sorted(res['missed']) == sorted(b2['missed'])
            print(f'  회귀 확인: R0 = E11 11b 2차 B2 (코드 {len(res["texts"])} 대 {len(b2["texts"])}, 정답 책 {res["tp"]} 대 {b2["tp"]}): {same}', flush=True)
            if not same:
                print('  !!! 회귀 실패: 멈춘다', flush=True)
                sys.exit(6)


# ------------------------------------------------------------------ 12b 보고 (계획서 4절)
E0_CACHE = ROOT / 'results/slot_cache/camera-20261126-204150-617198/frames.jsonl'


def e0_texts():
    """E0 YOLO 캐시가 읽은 텍스트 전체(박스·변형 모두). 새 문자열이 실제 바코드일 가능성을 볼 때 쓴다(E10 과 같은 방식)"""
    out = set()
    for ln in open(E0_CACHE, encoding='utf-8'):
        for bx in json.loads(ln)['boxes']:
            for v in bx['v'].values():
                out |= {r[0] for r in v['r']}
    return out


def cmd_report(a):
    od = OUT / 'offline'
    R = {v: J(od / f'{v}.json') for v in ORDER if (od / f'{v}.json').exists()}
    assert 'R0' in R, 'R0 이 없다'
    oth = set(recall._GT['catalog_other'])
    unl = lambda t: t not in recall.GT and t not in oth and not recall.SHELF.fullmatch(t)
    gt_labels = {x.upper() for x in recall._GT['gt_shelves']}
    r0 = R['R0']
    r0_unl = {t for t in r0['texts'] if unl(t)}
    nd9 = J(ROOT / 'results/e11/offline_pass2/R0.json')  # nd9 원본(dsc=0 아님)
    nd9_unl = {t for t in nd9['texts'] if unl(t)}
    dropped2 = nd9_unl - r0_unl  # dsc=0 이 내지 않게 한 문자열(0329871703, 4F-1#A#E-f)
    base_read = set(r0['texts']) & set(recall.GT)
    r0_missed = sorted(r0['missed'])
    e0 = e0_texts()
    mean2 = lambda x, y: (R[x]['dec_mean'] + R[y]['dec_mean']) / 2 if x in R and y in R else None
    drift = lambda x, y: abs(R[y]['dec_mean'] - R[x]['dec_mean']) / R[x]['dec_mean'] if x in R and y in R else None
    baseD, dD = mean2('R0', 'R0m'), drift('R0', 'R0m')
    baseQ, dQ = mean2('R0m', 'R0b'), drift('R0m', 'R0b')
    cont = {v: others_for(R[v]) for v in R}
    L = ['# E12 12b: 디코더 비교 (오프라인 영상 전체 4,337프레임, 한 스레드, 프레임 버림 없음)', '',
         f'- 생성 {time.strftime("%F %T")}. `exp/nd.py` sha256 {sorted({x.get("nd_sha256", "?") for x in R.values()})}. 기준선 R0 = nd9 + `dsc=0` (목록 밖 {len(r0_unl)}개), nd9 원본은 목록 밖 {len(nd9_unl)}개(E11 11b 2차 R0, 참고).',
         f'- 기준선 드리프트: D안 기준선 = R0·R0m 평균 {baseD if baseD is None else round(baseD, 1)} ms (R0 → R0m 차이 {dD if dD is None else f"{100 * dD:.1f}%"}). 3% 를 넘으면 시간 비교는 보류한다(계획서 3절).',
         '- **Quagga2 안(Q0·Q1·Q2)과 R0b 를 돌리지 않은 이유: 사용자 결정(2026-12-16 17:07), Q안 12b 결과를 보기 전.** Q안은 12b 에서 한 번도 돌지 않았으므로 결과를 보고 뺀 것이 아니다. 판정 기준도 바꾸지 않았다(D안 기준선은 원래 R0·R0m 평균). 계획 세션이 승인했다(계획서 9-6절). Quagga2 는 12a 스모크 값만 참고 기록으로 7절에 적고 판정 표에는 넣지 않는다.',
         f'- 회귀: R0 의 코드 집합 = E11 11b 2차 B2: {set(r0["texts"]) == set(J(ROOT / "results/e11/offline_pass2/B2.json")["texts"])}', '',
         '## 1. 안별 요약 (4-1절)', '',
         '| 안 | 내용 | 정답 책/301 | 놓친 책 | 목록 밖 문자열 | 목록 밖이 나온 프레임 | 그중 R0의 14개와 겹침 | nd9 원본 전용 2개와 겹침 | 새 문자열 | 서가 라벨 | dec 평균 ms | dec P95 ms | 호출/프레임 | 호출당 Dynamsoft ms | Dynamsoft CPU/경과 | 실험 외 CPU(others_user) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    new_of = {}
    for v, x in R.items():
        u = {t for t in x['texts'] if unl(t)}
        new_of[v] = sorted(u - r0_unl - dropped2)
        rd = x.get('reader')
        c = cont[v]
        per_call = '-' if not rd or not rd['calls'] else (f'{1e3 * rd["wall_s"] / rd["calls"]:.1f} / {1e3 * rd["node_s"] / rd["calls"]:.1f}' if rd['name'] == 'quagga2' else f'{1e3 * rd["wall_s"] / rd["calls"]:.1f}')
        L.append(f'| {v} | {DESC[v]} | **{x["tp"]}** | {len(x["missed"])} | {len(u)} | {x.get("fp_frames", "?")} | {len(u & r0_unl)} | {len(u & dropped2)} | {len(new_of[v])} | {len(x["labels"])} | {x["dec_mean"]:.1f} | {x["dec_p95"]:.1f} | '
                 f'{x["calls_mean"]:.2f} | {per_call} | {"-" if not rd else f"{rd["cpu_ratio"]:.2f}"} | {"기록 없음" if c is None else f"{c[0]:.2f}" + (" **오염**" if c[0] > OTH_MAX else "")} |')
    L += ['', f'새 문자열 = R0 의 목록 밖 {len(r0_unl)}개와 nd9 원본 전용 2개({sorted(dropped2)})에 없는 것. 실험 외 CPU 는 그 안이 돌던 구간의 `others_user` 평균(기준 {OTH_MAX} 코어, 넘으면 오염이라 다시 돈다).', '',
          '## 2. 4-3 후보 관문 (실시간 시험 후보)', '',
          '(가) R0 이 읽은 책을 모두 읽는다(상위집합) / (나) R0 의 목록 밖 코드에 없는 새 문자열이 없다 / (다) 서가 라벨 12/12 / (라) dec 평균 ≤ 기준선 + 5 ms. 기준선 드리프트가 3% 를 넘으면 (라) 보류. '
          '(라20) 은 계획서 9-4절의 다음 계획 진입 조건(기준선 + 20 ms)을 **참고로** 함께 적은 칸이고 4-3 판정에는 쓰지 않는다. 사용자가 정한 실시간 P95 ≤ 80 ms 는 이 오프라인 dec 와 다른 양이라 다음 계획에서 라이브로 본다.', '',
          '| 안 | (가) | (나) | (다) | (라) | (라20, 참고) | 기준선 ms | dec − 기준선 | R0 이 놓친 17권 중 되찾음 | R0 이 읽었는데 잃음 | 판정 | 되찾은 책 / 추가 ms |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for v in ('D0', 'D1', 'D2'):
        if v not in R:
            continue
        x = R[v]
        rd_ = set(x['texts']) & set(recall.GT)
        lost, gained = sorted(base_read - rd_), sorted((rd_ & set(r0_missed)))
        ga = not lost
        nb = not new_of[v] and not ({t for t in x['texts'] if unl(t)} - r0_unl)
        dd = len({t.upper() for t in x['labels']} & gt_labels) == len(gt_labels)
        base, dr = baseD, dD
        la = None if (base is None or dr is None or dr > 0.03) else x['dec_mean'] <= base + 5
        la20 = None if (base is None or dr is None or dr > 0.03) else x['dec_mean'] <= base + 20
        diff = None if base is None else x['dec_mean'] - base
        dirty = cont[v] is not None and cont[v][0] > OTH_MAX
        if dirty:
            verdict = '오염: 다시 돈다'
        elif la is None:
            verdict = '시간 비교 보류(드리프트 > 3% 또는 기준선 없음)'
        elif ga and nb and dd and la:
            verdict = '통과'
        elif ga and nb and dd:
            verdict = '(가)~(다) 통과, (라) 탈락 → 추가 ms 당 되찾은 책으로만 보고'
        else:
            verdict = '탈락'
        eff = '-' if (diff is None or diff <= 0 or not gained) else f'{len(gained) / diff:.3f} (+{diff:.1f} ms, {len(gained)}권)'
        L.append(f'| {v} | {"O" if ga else "X"} | {"O" if nb else "X"} | {"O" if dd else "X"} | {"보류" if la is None else ("O" if la else "X")} | {"보류" if la20 is None else ("O" if la20 else "X")} | {"-" if base is None else f"{base:.1f}"} | {"-" if diff is None else f"{diff:+.1f}"} | '
                 f'{len(gained)} {gained} | {len(lost)} {lost} | {verdict} | {eff} |')
    # 4-2
    L += ['', '## 3. "같은 영상에서 nd9보다 오탐이 적다" (4-2절: 목록 밖 서로 다른 문자열 수와 그 코드가 나온 프레임 수가 모두 R0 보다 적을 때)', '',
          '| 안 | 목록 밖 문자열 수 (R0 ' + str(len(r0_unl)) + ') | 목록 밖이 나온 프레임 수 (R0 ' + str(r0.get('fp_frames', '?')) + ') | 정답 책 (R0 ' + str(r0['tp']) + ') | 오탐이 더 적다? | 덜 읽어서인가 |', '|---|---|---|---|---|---|']
    for v, x in R.items():
        if v.startswith('R0'):
            continue
        u = {t for t in x['texts'] if unl(t)}
        fewer = len(u) < len(r0_unl) and x.get('fp_frames', 10 ** 9) < r0.get('fp_frames', 0)
        L.append(f'| {v} | {len(u)} | {x.get("fp_frames", "?")} | {x["tp"]} | {"**예**" if fewer else "아니오"} | {"정답 책이 R0 보다 적다(덜 읽은 영향 가능)" if fewer and x["tp"] < r0["tp"] else ("-" if not fewer else "정답 책이 R0 이상")} |')
    CX = [v for v in ('R0', 'D0', 'D1', 'D2') if v in R]  # 책 단위 대조표는 R0(기준)·D0·D1·D2 로만 만든다(계획서 9-6절)
    # 참고(판정 아님): 4-2 기준은 바꾸지 않는다. 영상에 실제 있는 미등록 책 6권(E10~E11 때 프레임으로 확인, summary_results 3절·E14 계획서 0절)은 목록 밖 문자열에 들어 있어 프레임 수를 키운다.
    L += ['', '### 3-1. 참고(판정 아님, 4-2 기준은 위 표 그대로): 영상에 실제 있는 미등록 책 6권을 뺀 목록 밖 문자열', '',
          f'목록 밖 문자열에는 E12 이전에 프레임으로 확인한 "영상에 있는 미등록 책 6권"({", ".join(sorted(UNREG6))})이 들어 있다. 오독이 아니라 실제 바코드라서, 읽는 힘이 센 안일수록 이 책들이 나온 프레임이 늘어 4-2 의 프레임 수 조건이 오독 수와 섞인다. '
          '아래는 이 6권을 뺀 나머지(오독일 가능성이 높은 문자열)다. **4-2 판정을 바꾸지 않고** 계획 세션이 해석할 수 있게 적는다. 프레임 수는 문자열별 프레임 수의 합(실제 프레임 수 이하의 상한)이다.', '',
          '| 안 | 6권 외 목록 밖 문자열 수 | 그 문자열의 프레임 수 합(상한) | 6권 중 읽은 수 | 6권이 나온 프레임 수 합 | 문자열 |', '|---|---|---|---|---|---|']
    for v, x in R.items():
        if v == 'R0m':
            continue
        us = sorted(t for t in x['texts'] if unl(t))
        mis = [t for t in us if t not in UNREG6]
        real = [t for t in us if t in UNREG6]
        L.append(f'| {v} | {len(mis)} | {sum(x["frames_by_text"].get(t, 0) for t in mis)} | {len(real)} | {sum(x["frames_by_text"].get(t, 0) for t in real)} | {", ".join(f"`{t}`" for t in mis) if mis else "-"} |')
    L += ['', '## 4. 책 단위 대조표 (R0·D0·D1·D2)', '', f'### R0 이 놓친 {len(r0_missed)}권 × 안 (O = 그 안이 읽음)', '', '| 책 | ' + ' | '.join(CX) + ' |', '|---|' + '---|' * len(CX)]
    for b in r0_missed:
        L.append(f'| {b} | ' + ' | '.join('O' if b in set(R[v]['texts']) else '-' for v in CX) + ' |')
    lost_rows = sorted({b for v in ('D0', 'D1', 'D2') if v in R for b in base_read - (set(R[v]['texts']) & set(recall.GT))})
    L += ['', f'### R0 이 읽었는데 D안이 못 읽은 책 ({len(lost_rows)}권)', '']
    if lost_rows:
        L += ['| 책 | ' + ' | '.join(CX) + ' |', '|---|' + '---|' * len(CX)]
        for b in lost_rows:
            L.append(f'| {b} | ' + ' | '.join('O' if b in set(R[v]['texts']) else '-' for v in CX) + ' |')
    else:
        L.append('없음(D0·D1·D2 모두 R0 이 읽은 책을 모두 읽었다).')
    L += ['', '### R0 이 놓친 17권을 E10 의 원인 분류로 묶은 되찾음 수 (분류는 E10 10a·E13 계획서 1절의 기존 값, 새 분류가 아님)', '',
          '| 분류 (R0 이 놓친 권수) | ' + ' | '.join(v for v in CX if v != 'R0') + ' | 책 |', '|---|' + '---|' * (len(CX) - 1) + '---|']
    for name, books in E10_CAUSE.items():
        L.append(f'| {name} ({len(books)}) | ' + ' | '.join(str(sum(1 for b in books if b in set(R[v]["texts"]))) for v in CX if v != 'R0') + f' | {", ".join(books)} |')
    L += ['', '- **관찰(판정 아님):** E10 이 "위치(ROI 없음)"로 분류해 해독기를 바꿔도 돌아오지 않는다고 본 4권(C1)을 D1·D2 가 읽었다. D1·D2 에서 타일은 zxing 그대로이고 ROI 해독만 Dynamsoft 이므로, 그 ROI 가 있었고 zxing 이 못 읽던 것으로 보인다. 다만 읽었다는 것이 그 ROI 가 그 책 바코드 위에 있었다는 증명은 아니다. 위치 확인(약한 라벨 대조)은 E13 13a 도구가 생긴 뒤 소급한다(계획서 9-4절).', '']
    allunl = sorted({t for v in CX for t in R[v]['texts'] if unl(t)})
    L += ['', '### 목록 밖 문자열 × 안 (칸 = 그 문자열이 나온 프레임 수, 빈칸 = 안 나옴)', '', '| 문자열 | 분류 | E0 YOLO 캐시에 있음 | ' + ' | '.join(CX) + ' |', '|---|---|---|' + '---|' * len(CX)]
    for t in allunl:
        cls = 'R0의 14' if t in r0_unl else ('nd9 원본 전용' if t in dropped2 else '새 것')
        L.append(f'| `{t}` | {cls} | {"예(실제 바코드일 가능성)" if t in e0 else "아니오(오독일 가능성)"} | ' + ' | '.join(str(R[v]['frames_by_text'].get(t, '')) for v in CX) + ' |')
    L += ['', '## 5. 시간 상세', '', '| 안 | dec 평균 | P50 | P95 | 호출/프레임 | Dynamsoft 호출당 ms | Dynamsoft 총 벽시계 s | Dynamsoft CPU s | 프로세스 CPU/경과 | 경과 s |', '|---|---|---|---|---|---|---|---|---|---|']
    for v, x in R.items():
        rd = x.get('reader')
        L.append(f'| {v} | {x["dec_mean"]:.1f} | {x["dec_p50"]:.1f} | {x["dec_p95"]:.1f} | {x["calls_mean"]:.2f} | ' +
                 ('- | - | - | ' if not rd else f'{1e3 * rd["wall_s"] / max(rd["calls"], 1):.1f} | {rd["wall_s"]:.0f} | {rd["cpu_s"]:.0f} | ') + f'{x["proc_cpu_ratio"]:.2f} | {x["elapsed_s"]} |')
    L += ['', '프로세스 CPU/경과 는 파이썬 프로세스 전체(OpenCV 가 쓰는 스레드 포함)라 R0 도 약 2 다. Dynamsoft CPU/경과 는 Dynamsoft 호출 안만 본 값이다(계획서 스모크 기준 ≤ 1.2).', '',
          '## 6. Dynamsoft 설정 기록 (키 값은 어디에도 적지 않는다)', '']
    done_cfg = False
    for v, x in R.items():
        rd = x.get('reader')
        if rd:
            if not done_cfg:
                L.append(f'- {rd["name"]} {rd["version"]}, 되읽은 설정 `{json.dumps(rd.get("settings"), ensure_ascii=False)}`')
                done_cfg = True
            L.append(f'- {v}: 호출 {rd["calls"]}회, Dynamsoft CPU/경과 {rd["cpu_ratio"]:.2f}, 경고 반환 {rd.get("warn_calls")}회, 형식 Code 128 아닌 결과 {x["n_other_format"]}개')
    L += ['- 스레드 설정: 계획서 9-3절의 `MaxParallelTasks` = 1, `IntraOpNumThreads` = 1 만으로는 80프레임 스모크에서 Dynamsoft CPU/경과가 D0 1.41, D1 2.25, D2 2.29 로 기준 1.2 를 넘었다(1차 스모크, `results/e12/smoke_run1.md`). 계획 세션 승인(9-5절)으로 `max_threads_in_one_task` = 1 을 더해 1.00~1.02 가 됐고 출력은 같았다. 대가로 스모크 속도가 D0 약 188→210 ms, D1 약 443→574 ms 로 느려졌다(전체 영상 값은 5절).',
          '- `ExpectedBarcodesCount` 는 템플릿 기본값(SDK 자동, 읽은 값 0)이다. 사용자 앱 `decoding.py` 도 같다. 그래서 **D0 은 사용자 앱과 같은 세기이고, 기대 개수를 크게 둔 최대 세기는 아니다.** 결과를 본 뒤 이 값을 바꾸거나 안을 더하지 않았다(9-3절).',
          '- 형식은 Code 128 하나로 제한했다(합성 EAN-13·Code39·QR 이 읽히지 않는 것을 확인). 사용자 앱 설정과 다르다.', '',
          '## 7. Quagga2: 12a 스모크 참고 기록 (판정 표에 넣지 않음)', '',
          '- 12b 에서 Quagga2 는 돌리지 않았다(사용자 결정 2026-12-16 17:07, Q안 12b 결과를 보기 전).',
          '- 12a 스모크(80프레임: k 1370~1409, 3300~3339, `results/e12/smoke.md`) 값: Q0(전체 프레임) 0권, Q1 11권, Q2 14권(같은 80프레임에서 R0 12권, D0 27권). 프레임당 시간은 Q0 약 1.2 s, Q1 약 1.45 s, Q2 약 1.3 s(호출당 Node 안 41~44 ms, 왕복 45~49 ms, 프레임당 호출 약 27~29회).',
          '- **80프레임은 ROI 가 많은 구간이라 영상 전체를 대표하지 않는다.** 이 값으로 읽는 힘이나 시간을 판정하지 않는다.',
          '- Q0 이 0권이었던 이유: 연결은 정상이다(같은 브리지가 ROI 크롭에서는 책을 읽는다). Node 에서 직접 `decodeSingle` 해도 `locate: true` 는 1920×1080 서가 전체 사진에서 후보 상자를 하나도 찾지 못했고, `locate: false` 는 전체 프레임 상자 하나에 해독이 실패했다. 계획 세션 지시로 locator 설정은 영상을 보고 바꾸지 않았다.', '',
          '## 한계', '',
          '영상 1개, Dynamsoft 평가 키(내부 비교용, 수치를 외부에 쓰지 않는다), 한 스레드 오프라인(실시간 아님), Quagga2 는 스모크만이고 사용자 결정으로 12b 제외. D0 은 사용자 앱과 같은 틀(ExpectedBarcodesCount 기본값)의 세기이고 기대 개수를 크게 둔 최대 세기는 아니다. 위치 확인(약한 라벨 대조)은 E13 13a 도구가 생긴 뒤 소급한다(계획서 9-4절).']
    (OUT / 'offline.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


def cmd_check(a):
    """한 안의 실험 외 CPU(others_user)를 본다. 0.5 코어를 넘으면 오염이라 exit 9 (계획서 4-1, E11 9-5절). run_queue_e12.sh 가 부른다"""
    x = J(OUT / 'offline' / f'{a.arm}.json')
    c = others_for(x)
    print(json.dumps(dict(arm=a.arm, others_user=None if c is None else round(c[0], 3), others_proc=None if c is None else round(c[1], 3), others_sys=None if c is None else round(c[2], 3),
                          n=None if c is None else c[3], dec_mean=round(x['dec_mean'], 2), tp=x['tp'], false=x['false'], contaminated=bool(c is not None and c[0] > OTH_MAX))), flush=True)
    sys.exit(9 if (c is not None and c[0] > OTH_MAX) else (10 if c is None else 0))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('smoke')
    s.add_argument('--only', default='')
    r = sub.add_parser('runs')
    r.add_argument('--only', default='')
    r.add_argument('--force', action='store_true')
    r.add_argument('--skip-regress', action='store_true')
    sub.add_parser('report')
    c = sub.add_parser('check')
    c.add_argument('arm')
    a = ap.parse_args()
    {'smoke': cmd_smoke, 'runs': cmd_runs, 'report': cmd_report, 'check': cmd_check}[a.cmd](a)
