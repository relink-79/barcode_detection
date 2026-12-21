#!/usr/bin/env python3
"""E11 오프라인: 영상 전체(4,337프레임)를 NDPipeline 으로 한 스레드 호출(프레임 버림 없음). 계획서 plans/E11_nd9_speedup_20261215.md
  smoke    : 코드 확인용 짧은 비교(프레임 몇 개). 시간을 재지 않고 결과가 같은지만 본다. results/ 에 아무것도 쓰지 않는다.
  identity : 11a. R0 대 fpar=1, fpar=1;rsplit=2, fpar=1;rsplit=2;cvt=2 의 프레임마다 출력((형식, 텍스트, 중심) 목록)이 완전히 같은가(Q1). results/e11/identity.md
             한 안이라도 다르면 버그로 보고 멈춘다. dec 시간은 함께 적지만 보고만 한다(오프라인 한 스레드 호출이라 코어 경쟁이 없다).
  runs     : 11b. R0, B1(inv=0), B2(dsc=0), B3(inv=0;dsc=0), B4(rpre=lup2), R0b [, B5 --b5 "<B1~B3 중 지난 옵션>", R0c]. results/e11/offline/<안>.json
  report   : results/e11/offline.md (관문 (가)(나)(다)(라))
사용: venv-lab/bin/python exp/e11_offline.py smoke [--frames 40] | identity | runs [--only R0,B1] [--b5 "inv=0"] [--force] | report
cvt=2 는 cv2.setNumThreads 가 프로세스 전체라서 그 안이 항상 마지막에 돈다.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from nd import NDPipeline, parse_spec  # noqa: E402
import recall  # noqa: E402

VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
OUT = ROOT / 'results/e11'
NFR = 4337
R0S = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10'  # e8_mot/e9_off 의 --nd = nd9 (E10 e10_offline.E8_SPEC 와 같음)
J = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))

IDENT = {'R0': R0S, 'A4': R0S + ';fpar=1', 'A4A5': R0S + ';fpar=1;rsplit=2', 'A4A5A1': R0S + ';fpar=1;rsplit=2;cvt=2'}  # cvt 는 마지막
BSPEC = {'R0': R0S, 'R0b': R0S, 'R0c': R0S, 'B1': R0S + ';inv=0', 'B2': R0S + ';dsc=0', 'B3': R0S + ';inv=0;dsc=0', 'B4': R0S.replace('rpre=up2', 'rpre=lup2')}
ORDER_B = ['R0', 'B1', 'B2', 'B3', 'B4', 'R0b']  # 계획서 11b 순서. B5 가 있으면 R0b 뒤에 B5 → R0c
BDESC = {'B1': 'inv=0 (try_invert 끔)', 'B2': 'dsc=0 (try_downscale 끔)', 'B3': 'inv=0;dsc=0', 'B4': 'rpre=lup2 (ROI 2배 확대를 INTER_LINEAR 로)', 'B5': 'B4 + B1~B3 중 지난 옵션'}


def norm(out):
    """한 프레임의 출력 → 비교용 목록. 형식·텍스트·중심(float 그대로)과 순서까지 본다."""
    return [(d['format'], d['text'], None if d['c'] is None else (d['c'][0], d['c'][1])) for d in out]


def frames(n=NFR, start=0):
    cap = cv2.VideoCapture(VIDEO)
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for k in range(start, start + n):
        ok, f = cap.read()
        assert ok, k
        yield k, f


def crit_of(r):
    """E11 11d: prof 기록 r(nd.py _call_fpar_prof) 한 프레임의 크리티컬 패스(ms) 두 가지와 스레드별 합.
    strict = gray + max(타일, ROI 찾기) + skipcov + max(워커 ROI, 보조 ROI) (계획서 4절 11d 의 식에 gray 를 더함. E9 의 단계 합도 gray 를 넣었다)
    lat    = strict 의 ROI 찾기·보조 ROI 에 '맡긴 뒤 보조 스레드가 시작하기까지' 를 더한 것(핸드오프 지연 포함).  thread = 모든 스레드의 일한 시간 합"""
    g = lambda nme: r.get(nme, (0.0, 0.0))[0] * 1000
    strict = g('gray') + max(g('tile'), g('roi_find')) + g('skipcov') + max(g('rdec_w'), g('rdec_a'))
    lat = g('gray') + max(g('tile'), g('find_lat') + g('roi_find')) + g('skipcov') + max(g('rdec_w'), g('odd_lat') + g('rdec_a'))
    thread = g('gray') + g('tile') + g('roi_find') + g('skipcov') + g('rdec_w') + g('rdec_a')
    return strict, lat, thread


def run_pipe(spec, keep=False, n=NFR, start=0, log=True, prof=False):
    pipe = NDPipeline(spec, 1920, 1080, prof=prof)
    cap = cv2.VideoCapture(VIDEO)
    ok, f0 = cap.read()
    for _ in range(3):  # 워밍업(첫 호출 비용은 측정에서 뺀다)
        pipe(f0)
    if prof:
        pipe.take_prof()
    pipe.stats.update(frames=0, regions=0)
    ms, nreg, texts, first, outs, crit = [], [], set(), {}, [], []
    t0 = time.time()
    for k, f in frames(n, start):
        r0 = pipe.stats['regions']
        t = time.perf_counter()
        out = pipe(f)
        ms.append((time.perf_counter() - t) * 1e3)
        if prof:
            crit.append(crit_of(pipe.take_prof()))
        nreg.append(pipe.stats['regions'] - r0)
        for c in out:
            first.setdefault(c['text'], k)
            texts.add(c['text'])
        if keep:
            outs.append(norm(out))
        if log and (k % 1000 == 0):
            print(f'  k={k} {time.time() - t0:.0f}s 평균 {np.mean(ms):.1f} ms', flush=True)
    return dict(ms=ms, nreg=nreg, texts=texts, first=first, outs=outs, elapsed=time.time() - t0, crit=crit)


def diff_report(a, b):
    """프레임마다 출력 비교: (완전히 같지 않은 프레임, 순서만 다른 프레임, 집합이 다른 프레임) 의 프레임 번호 목록"""
    exact = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    order_only = [i for i in exact if sorted(a[i], key=repr) == sorted(b[i], key=repr)]
    return exact, order_only


# ---------------------------------------------------------------- smoke
def cmd_smoke(a):
    keys = [(1370, a.frames), (3300, a.frames)]  # 책이 많은 구간 두 곳(시간은 재지 않는다)
    ref = {}
    for name, sp in IDENT.items():
        outs = []
        for s0, n in keys:
            outs += run_pipe(sp, keep=True, n=n, start=s0, log=False)['outs']
        if name == 'R0':
            ref = outs
        exact, order_only = diff_report(ref, outs)
        print(f'{name}: 프레임 {len(outs)}개, 읽은 항목 합 {sum(len(o) for o in outs)}, R0과 다른 프레임 {len(exact)} (그중 순서만 다름 {len(order_only)}) {exact[:5]}', flush=True)


# ---------------------------------------------------------------- 11a identity
def cmd_identity(a):
    OUT.mkdir(parents=True, exist_ok=True)
    ref, rows, ref_res = None, [], None
    for name, sp in IDENT.items():
        print(f'### {name}: {sp}', flush=True)
        r = run_pipe(sp, keep=True)
        if name == 'R0':
            ref, ref_res = r['outs'], r
            exact, order_only = [], []
        else:
            exact, order_only = diff_report(ref, r['outs'])
        rows.append((name, sp, r, exact, order_only))
        print(f'  {name}: dec 평균 {np.mean(r["ms"]):.1f} P95 {np.percentile(r["ms"], 95):.1f} ms, R0과 다른 프레임 {len(exact)} (순서만 다름 {len(order_only)}), 해독 ROI/프레임 {np.mean(r["nreg"]) - 2:.2f} ({r["elapsed"]:.0f}초)', flush=True)
        if exact:
            print(f'  !!! Q1 위반: {name} 이 R0과 다르다 (프레임 {exact[:10]}). 버그로 보고 멈춘다(계획서 3절)', flush=True)
            break
    e8 = [set(c['text'] for c in json.load(open(p))) for p in sorted((ROOT / 'results/exp/e8_mot').glob('rep*/codes.json'))]
    same8 = [ref_res['texts'] == s for s in e8]
    L = ['# E11 11a: A류 구현의 결과 동일성 (Q1)', '',
         '영상 전체 4,337프레임을 한 스레드로 호출(`pipe(frame)`, 프레임 버림 없음)하고, 프레임마다 출력 목록 `[(형식, 텍스트, 중심 (x, y) 또는 None)]`을 R0과 **완전히** 비교했다(중심은 float 그대로, 목록 순서까지).', '',
         f'- R0 코드 집합 = e8_mot 3회의 코드 집합과 같은가: {same8}',
         f'- 검사한 `exp/nd.py` sha256: `{hashlib.sha256((HERE / "nd.py").read_bytes()).hexdigest()}` (이 값이 바뀌면 Q1 은 다시 확인해야 한다)',
         '- 시간(dec)은 보고만 한다: 한 스레드 호출이고 보드에는 사용자 프로세스가 돌 수 있다(단계 0 점검은 측정 단계에서 한다). fpar 안은 호출 하나 안에서 스레드 2개를 쓰므로 R0보다 빠르게 나온다.', '',
         '| 안 | `--nd` | 프레임마다 R0과 완전히 같은가 | 다른 프레임 수 | 순서만 다른 프레임 수 | dec 평균 ms | dec P95 ms | 해독 ROI/프레임 |', '|---|---|---|---|---|---|---|---|']
    for name, sp, r, exact, order_only in rows:
        L.append(f'| {name} | `{sp}` | {"O" if not exact else "**X**"} | {len(exact)} | {len(order_only)} | {np.mean(r["ms"]):.1f} | {np.percentile(r["ms"], 95):.1f} | {np.mean(r["nreg"]) - 2:.2f} |')
    note = os.environ.get('E11_IDENT_NOTE')
    if note:
        L[2:2] = [f'> {note}', '']
    done = [n for n, *_ in rows]
    L += ['', f'**Q1: ' + ('통과 (모든 A류 안이 R0과 프레임마다 완전히 같다)' if len(done) == len(IDENT) and all(not e for _, _, _, e, _ in rows) else '미통과 또는 미완료') + '**']
    (OUT / 'identity.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    if any(e for _, _, _, e, _ in rows):
        sys.exit(6)


# ---------------------------------------------------------------- 11b runs
def cmd_runs(a):
    od = OUT / f'offline{getattr(a, "tag", "")}'  # --tag _pass2: 2차는 1차(offline_pass1)와 다른 디렉터리에 둔다(계획서 9-6절)
    od.mkdir(parents=True, exist_ok=True)
    specs = dict(BSPEC)
    order = a.only.split(',') if a.only else ORDER_B
    if a.b5:
        specs['B5'] = R0S.replace('rpre=up2', 'rpre=lup2') + ';' + a.b5
        BDESC['B5'] = f'B4 + {a.b5}'
    assert parse_spec(specs['R0']) == parse_spec(R0S)
    for v in order:
        fn = od / f'{v}.json'
        if fn.exists() and not a.force:
            print(f'건너뜀(이미 있음): {v}')
            continue
        sp = specs[v]
        print(f'### {v}: {sp}', flush=True)
        t_start = time.time()
        r = run_pipe(sp)
        t_end = time.time()
        sc = recall.score(r['texts'])
        shelves = sorted(t for t in r['texts'] if recall.SHELF.fullmatch(t))
        res = dict(name=v, spec=sp, tp=sc['tp'], other=sc['other'], false=sc['false'], missed=sc['missed'], texts=sorted(r['texts']), labels=shelves,
                   dec_mean=float(np.mean(r['ms'])), dec_p50=float(np.percentile(r['ms'], 50)), dec_p95=float(np.percentile(r['ms'], 95)), roi_dec_mean=float(np.mean(r['nreg']) - 2),
                   first_frame=r['first'], elapsed_s=round(r['elapsed']), t_start=t_start, t_end=t_end)
        fn.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
        np.save(od / f'{v}_frame_ms.npy', np.array(r['ms'], dtype=np.float32))
        print(f'  {v}: 정답 책 {sc["tp"]}/301 목록 밖 {sc["false"]} 라벨 {len(shelves)} dec 평균 {res["dec_mean"]:.1f} P95 {res["dec_p95"]:.1f} ms 해독 ROI/프레임 {res["roi_dec_mean"]:.1f} ({res["elapsed_s"]} 초)', flush=True)
        if v == 'R0':  # 회귀 확인: R0 의 코드 집합이 e8_mot 와 다르면 멈추고 보고한다
            e8 = [set(c['text'] for c in json.load(open(p))) for p in sorted((ROOT / 'results/exp/e8_mot').glob('rep*/codes.json'))]
            same = [r['texts'] == s for s in e8]
            print(f'  회귀 확인: R0 코드 집합 = e8_mot {len(e8)}회와 같은가: {same}', flush=True)
            if not all(same):
                print('  !!! 회귀 실패: 멈춘다', flush=True)
                sys.exit(6)


# ---------------------------------------------------------------- 11b report
OTHERS_CSV = OUT / 'others_cpu.csv'  # 계획서 9-5절: 10초마다 기록한 실험 외 프로세스 CPU(코어 수). 평균이 OTH_MAX 를 넘으면 그 회차는 오염이라 다시 돈다
OTH_MAX = 0.5


def others_for(x):
    """안 하나의 실행 구간 [t_start, t_end] 에서 실험 외 CPU 평균 (others_user = 판정값, others_proc, others_sys, 표본 수).
    판정값은 others_user(커널 스레드 제외; 계획서 9-5 보충, 계획 세션 결정). others_proc, others_sys 는 참고.
    구간 안에 통째로 들어간 표본(t >= t_start + 10, t <= t_end)만 쓴다. 기록이 없으면 None"""
    if 't_start' not in x or not OTHERS_CSV.exists():
        return None
    lines = OTHERS_CSV.read_text(encoding='utf-8').splitlines()
    col = {n: i for i, n in enumerate(lines[0].split(','))}
    rows = []
    for ln in lines[1:]:
        f = ln.split(',')
        try:
            t = float(f[col['t']])
            vals = (float(f[col['others_user']]), float(f[col['others_proc']]), float(f[col['others_sys']]))
        except (ValueError, IndexError, KeyError):
            continue
        if x['t_start'] + 10 <= t <= x['t_end']:
            rows.append(vals)
    return tuple(float(np.mean([r[i] for r in rows])) for i in range(3)) + (len(rows),) if rows else None


def cmd_report(a):
    tag = getattr(a, 'tag', '')
    R = {}
    for v in ['R0', 'B1', 'B2', 'B3', 'B4', 'R0b', 'B5', 'R0c']:
        fn = OUT / f'offline{tag}' / f'{v}.json'
        if fn.exists():
            R[v] = J(fn)
    oth = set(recall._GT['catalog_other'])
    unl = lambda t: t not in recall.GT and t not in oth and not recall.SHELF.fullmatch(t)
    allowed = set()
    for p in sorted((ROOT / 'results/exp/nd9_hyb_row2_rm10_w3').glob('rep*/codes.json')):
        allowed |= {c['text'] for c in json.load(open(p)) if isinstance(c, dict)}
    allowed = {t for t in allowed if unl(t)}
    gt_labels = {s.upper() for s in recall._GT['gt_shelves']}
    L = ['# E11 11b: zxing 옵션 오프라인 평가 (B류, 영상 전체 4,337프레임, 한 스레드, 프레임 버림 없음)', '']

    def drift(p0, p1):
        if p0 in R and p1 in R:
            d = abs(R[p1]['dec_mean'] - R[p0]['dec_mean']) / R[p0]['dec_mean']
            return f'{p0} → {p1}: {R[p0]["dec_mean"]:.2f} → {R[p1]["dec_mean"]:.2f} ms ({100 * d:.1f}%, 3% 초과면 시간 비교 보류)', d <= 0.03, (R[p0]['dec_mean'] + R[p1]['dec_mean']) / 2
        return f'{p1} 가 아직 없다', False, None
    t1, ok1, base1 = drift('R0', 'R0b')
    t2, ok2, base2 = drift('R0b', 'R0c')
    if 'R0' in R:
        e8 = [set(c['text'] for c in json.load(open(p))) for p in sorted((ROOT / 'results/exp/e8_mot').glob('rep*/codes.json'))]
        L.append('- 회귀: R0 의 코드 집합 = e8_mot 3회와 같은가: ' + ', '.join(str(set(R['R0']['texts']) == s) for s in e8))
    L += [f'- 드리프트(B1~B4 의 기준선 = R0·R0b 평균): {t1}', f'- 드리프트(B5 의 기준선 = R0b·R0c 평균): {t2}', '',
          f'| 안 | 변경 | 정답 책 | 놓친 책 수 | 목록 밖 코드 | 서가 라벨 | dec 평균 ms | dec P95 ms | 해독 ROI/프레임 | 실험 외 CPU 코어 (판정값=커널 스레드 제외 others_user; 참고 proc, sys; 표본) | 오염(>{OTH_MAX}) |', '|---|---|---|---|---|---|---|---|---|---|---|']
    cont = {v: others_for(R[v]) for v in R}
    bad = lambda v: cont.get(v) is not None and cont[v][0] > OTH_MAX
    for v in R:
        x = R[v]
        c = cont[v]
        c_txt, k_txt = ('기록 없음', '판정 보류') if c is None else (f'{c[0]:.2f} (proc {c[1]:.2f}, sys {c[2]:.2f}; {c[3]}개)', '**오염: 재실행**' if c[0] > OTH_MAX else 'O')
        L.append(f'| {v} | {BDESC.get(v, "nd9 그대로")} | **{x["tp"]}**/301 | {len(x["missed"])} | {x["false"]} | {len(x["labels"])} | {x["dec_mean"]:.1f} | {x["dec_p95"]:.1f} | {x["roi_dec_mean"]:.1f} | {c_txt} | {k_txt} |')
    L += ['', f'실험 외 CPU = 그 안이 돌던 구간에서 10초마다 잰 실험 프로세스 트리 밖 프로세스 중 커널 스레드를 뺀 CPU 합의 평균(코어 수, others_user). proc 는 커널 스레드 포함, sys 는 /proc/stat 전체 busy − 실험 트리(둘 다 참고). {OTH_MAX} 코어를 넘으면 그 회차는 오염이라 다시 돈다(계획서 9-5절). 기록: `results/e11/others_cpu.csv`.']
    L += ['', '`--nd` 문자열:', ''] + [f'- {v}: `{R[v]["spec"]}`' for v in R]
    L += ['', '### 11b 관문', '', '(가) R0 이 읽은 정답 책을 하나도 잃지 않음 / (나) 목록 밖 코드는 nd9 기존 실행(rep1~3 `codes.json` 합집합)에 있던 것만 / (다) 서가 라벨 12개 모두 / (라) 평균 dec ≤ 기준선 − 3 ms (기준선 = 안을 앞뒤로 감싼 R0 두 번의 평균, 두 값의 차이가 3% 를 넘으면 시간 비교 보류)', '',
          '| 안 | (가) | (나) | (다) | (라) | 기준선 ms | dec − 기준선 ms | 읽은 책 증감(R0 대비) | 판정 |', '|---|---|---|---|---|---|---|---|---|']
    passed = []
    if 'R0' in R:
        base_read = set(R['R0']['texts']) & set(recall.GT)
        for v in ('B1', 'B2', 'B3', 'B4', 'B5'):
            if v not in R:
                continue
            x = R[v]
            base, okd = (base2, ok2) if v == 'B5' else (base1, ok1)
            rd = set(x['texts']) & set(recall.GT)
            ga = base_read <= rd
            nb = {t for t in x['texts'] if unl(t)} <= allowed
            dd = len({t.upper() for t in x['labels']} & gt_labels) == len(gt_labels)
            la = base is not None and okd and x['dec_mean'] <= base - 3
            pair = ('R0b', 'R0c') if v == 'B5' else ('R0', 'R0b')
            dirty = [n for n in (v,) + pair if bad(n)]
            unk = [n for n in (v,) + pair if n in R and cont.get(n) is None]
            if dirty:
                verdict = f'오염({",".join(dirty)} 가 실험 외 CPU > {OTH_MAX}) → 그 회차 재실행'
            elif unk:
                verdict = f'오염 판정 보류(기록 없음: {",".join(unk)})'
            else:
                verdict = '통과' if ga and nb and dd and la else ('시간 비교 보류(드리프트 또는 R0b/R0c 없음)' if base is None or not okd else '탈락')
            if not dirty and not unk and ga and nb and dd and la:
                passed.append((v, x['dec_mean']))
            b_txt, d_txt = ('-', '-') if base is None else (f'{base:.1f}', '%+.1f' % (x['dec_mean'] - base))
            L.append(f'| {v} | {"O" if ga else "X"} | {"O" if nb else "X"} | {"O" if dd else "X"} | {"O" if la else "X"} | {b_txt} | {d_txt} | '
                     f'{len(rd) - len(base_read):+d} (잃음 {sorted(base_read - rd)}, 얻음 {sorted(rd - base_read)}) | {verdict} |')
    best = min(passed, key=lambda t: t[1])[0] if passed else None
    L += ['', f'**11c 에 쓸 B안: {best if best else "없음 (통과한 안이 없다 → e11_mfsx 는 해당 없음)"}**', '',
          '- 지난 안: ' + (', '.join(f'{v}({d:.1f} ms)' for v, d in passed) if passed else '없음')]
    if all(v in dict(passed) for v in ('B4',)) and any(v in dict(passed) for v in ('B1', 'B2', 'B3')) and 'B5' not in R:
        L.append('- B4 가 지났고 B1~B3 중에도 지난 것이 있다 → 계획서 11b 대로 B5(B4 + 지난 옵션)를 한 번 더 돌린다(순서: R0b 뒤 B5, 그다음 R0c).')
    new = {v: sorted({t for t in R[v]['texts'] if unl(t)} - allowed) for v in R if v.startswith('B')}
    L += ['', '### (나) 새로 나온 목록 밖 문자열 (nd9 기존 실행 합집합에 없던 것)', ''] + [f'- {v}: {n}' for v, n in new.items()]
    (OUT / f'offline{tag}.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


# ---------------------------------------------------------------- 1차·2차 결정성 확인 (계획서 9-6절)
def cmd_compare(a):
    """한 스레드 오프라인 출력은 시간과 무관하다. 1차와 2차의 안별 정답 책 집합·목록 밖 코드·라벨·놓친 목록(·읽은 코드 전체·처음 읽은 프레임)이 모두 같아야 한다. 다르면 버그로 보고 멈춘다(exit 6)."""
    A, B = OUT / f'offline{a.a}', OUT / f'offline{a.b}'
    L = [f'# E11 11b: 1차({A.name})와 2차({B.name})의 결정성 확인', '',
         '한 스레드 오프라인 출력은 시간과 무관하므로 안마다 아래 항목이 모두 같아야 한다. 다르면 버그로 보고 멈춘다(계획서 9-6절 3).', '',
         '| 안 | 정답 책 | 놓친 책 목록 | 목록 밖 코드 | 서가 라벨 | 읽은 코드 전체 | 처음 읽은 프레임 | 같은가 |', '|---|---|---|---|---|---|---|---|']
    bad, n = [], 0
    for v in ['R0', 'B1', 'B2', 'B3', 'B4', 'R0b', 'B5', 'R0c']:
        fa, fb = A / f'{v}.json', B / f'{v}.json'
        if not (fa.exists() and fb.exists()):
            continue
        x, y = J(fa), J(fb)
        n += 1
        same = {'tp': x['tp'] == y['tp'], 'missed': sorted(x['missed']) == sorted(y['missed']), 'false': (x['false'], x['other']) == (y['false'], y['other']),
                'labels': sorted(x['labels']) == sorted(y['labels']), 'texts': sorted(x['texts']) == sorted(y['texts']), 'first': x['first_frame'] == y['first_frame']}
        ok = all(same.values())
        if not ok:
            bad.append(v)
        mark = lambda k: 'O' if same[k] else '**X**'
        L.append(f'| {v} | {mark("tp")} | {mark("missed")} | {mark("false")} | {mark("labels")} | {mark("texts")} | {mark("first")} | {"O" if ok else "**X**"} |')
    L += ['', f'**결정성: {"통과" if n and not bad else ("미통과: " + ",".join(bad) if bad else "비교할 안이 없다")}** (비교한 안 {n}개)']
    (OUT / 'offline_determinism.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    if bad or not n:
        sys.exit(6)


# ---------------------------------------------------------------- 11d V0
def cmd_v0(a):
    """11d V0 (계획서 9-9절): nd.py 에 --prof 확장을 넣은 뒤 실시간 측정 전에 하는 코드 확인. (11a identity 는 `identity` 로 따로 다시 돌린다.)
      V0-2 (계획 세션 요청 2번): 계측을 끈 `E7;fpar=1;rsplit=2;dsc=0`(= e11_mfsx 의 --nd) 의 코드 집합·정답 책이 11b 2차 B2 와 같은가. 다르면 멈추고 보고(exit 6)
      V0-3 (추가, 기준 아님: E9 9c 와 같은 종류의 코드 점검): 같은 안을 prof 켜짐으로 돌려 프레임마다 출력이 꺼짐과 완전히 같은가(다르면 exit 6) + (크리티컬 패스 / dec) 프레임 평균(V4 미리 보기, 판정 아님)
    시간은 보고만 한다(단계 0 을 하지 않은 상태에서 한 스레드로 돌린 값이라 어디에도 쓰지 않는다)."""
    import matrix
    spec_of = lambda n: (lambda args: args[args.index('--nd') + 1])(matrix.E[n][1])
    M = R0S + ';fpar=1;rsplit=2;dsc=0'
    assert parse_spec(spec_of('e11_mfsx')) == parse_spec(M) == parse_spec(spec_of('e11_prof')), 'e11_mfsx / e11_prof 의 --nd 가 V0 안과 다르다'
    p2 = J(OUT / 'offline_pass2' / 'B2.json')
    rows = []
    print('### V0-2: 계측 끔', M, flush=True)
    off = run_pipe(M, keep=True)
    sc = recall.score(off['texts'])
    shelves = sorted(t for t in off['texts'] if recall.SHELF.fullmatch(t))
    same = {'코드 집합': sorted(off['texts']) == sorted(p2['texts']), '정답 책 수': sc['tp'] == p2['tp'], '놓친 책': sorted(sc['missed']) == sorted(p2['missed']),
            '목록 밖': (sc['false'], sc['other']) == (p2['false'], p2['other']), '서가 라벨': shelves == sorted(p2['labels']), '처음 읽은 프레임': off['first'] == p2['first_frame']}
    print(f'  코드 {len(off["texts"])}개(11b 2차 B2 {len(p2["texts"])}개), 정답 책 {sc["tp"]}(B2 {p2["tp"]}), {same}', flush=True)
    print('### V0-3: 계측 켬', M, flush=True)
    on = run_pipe(M, keep=True, prof=True)
    exact, order_only = diff_report(off['outs'], on['outs'])
    cr = np.array(on['crit'])
    dec = np.array(on['ms'])
    ratio = lambda c: float(np.mean(c / dec))
    r_strict, r_lat, r_thr = ratio(cr[:, 0]), ratio(cr[:, 1]), ratio(cr[:, 2])
    print(f'  프레임마다 출력이 꺼짐과 다른 프레임 {len(exact)} (순서만 다름 {len(order_only)}), crit/dec strict {r_strict:.4f} lat {r_lat:.4f}', flush=True)
    ok2, ok3 = all(same.values()), not exact
    L = ['# E11 11d V0: nd.py 의 --prof 확장 뒤 코드 확인 (계획서 9-9절)', '',
         f'- 검사한 `exp/nd.py` sha256: `{hashlib.sha256((HERE / "nd.py").read_bytes()).hexdigest()}` (11a identity 는 이 값으로 `identity` 를 다시 돌려 `identity.md` 에 남긴다. 이전 기록은 `identity_11a_nd_de469067.md`)',
         f'- `--nd`(= e11_mfsx = e11_prof): `{M}`', '- 시간은 보고만 한다. 단계 0 없이 한 스레드로 돌려 어디에도 쓰지 않는다.', '',
         '## V0-2: 계측을 끈 안의 결과 = 11b 2차 B2', '', '| 항목 | 이번 | 11b 2차 B2 | 같은가 |', '|---|---|---|---|',
         f'| 코드 집합(개수) | {len(off["texts"])} | {len(p2["texts"])} | {"O" if same["코드 집합"] else "**X**"} |', f'| 정답 책 | {sc["tp"]}/301 | {p2["tp"]}/301 | {"O" if same["정답 책 수"] else "**X**"} |',
         f'| 놓친 책 목록 | {len(sc["missed"])}개 | {len(p2["missed"])}개 | {"O" if same["놓친 책"] else "**X**"} |', f'| 목록 밖 (false, other) | ({sc["false"]}, {sc["other"]}) | ({p2["false"]}, {p2["other"]}) | {"O" if same["목록 밖"] else "**X**"} |',
         f'| 서가 라벨 | {len(shelves)} | {len(p2["labels"])} | {"O" if same["서가 라벨"] else "**X**"} |', f'| 코드마다 처음 읽은 프레임 | - | - | {"O" if same["처음 읽은 프레임"] else "**X**"} |', '',
         f'**V0-2: {"통과" if ok2 else "미통과 → 멈추고 보고"}**', '',
         '## V0-3 (추가 점검, 기준 아님): 같은 안을 prof 켜짐으로 한 번 더', '',
         f'- 프레임마다 출력(형식, 텍스트, 중심, 순서)이 계측 끈 실행과 완전히 같은 프레임: 4,337 중 {NFR - len(exact)} (다른 프레임 {len(exact)}, 순서만 다름 {len(order_only)}) → **{"통과" if ok3 else "미통과 → 멈추고 보고"}**',
         f'- (크리티컬 패스 / dec) 프레임 평균: strict(계획서 식 + gray) **{r_strict:.4f}**, lat(핸드오프 지연 포함) {r_lat:.4f}. 스레드별 합 / dec {r_thr:.3f} (보드 위 실시간 V4 는 11d 측정으로 본다. 여기는 미리 보기)',
         '', f'**V0-3: {"통과" if ok3 else "미통과 → 멈추고 보고"}**', '',
         f'- dec 평균(오프라인 한 스레드, 참고): 계측 끔 {np.mean(off["ms"]):.1f} ms, 켬 {np.mean(on["ms"]):.1f} ms', '']
    (OUT / 'v0.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    if not (ok2 and ok3):
        sys.exit(6)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('v0')
    s = sub.add_parser('smoke')
    s.add_argument('--frames', type=int, default=40)
    sub.add_parser('identity')
    r = sub.add_parser('runs')
    r.add_argument('--only', default='')
    r.add_argument('--b5', default='')
    r.add_argument('--force', action='store_true')
    r.add_argument('--tag', default='')  # 예: _pass2 → results/e11/offline_pass2/
    rp = sub.add_parser('report')
    rp.add_argument('--tag', default='')  # 예: _pass2 → results/e11/offline_pass2.md
    cp = sub.add_parser('compare')
    cp.add_argument('--a', default='_pass1')
    cp.add_argument('--b', default='_pass2')
    a = ap.parse_args()
    {'smoke': cmd_smoke, 'identity': cmd_identity, 'runs': cmd_runs, 'report': cmd_report, 'compare': cmd_compare, 'v0': cmd_v0}[a.cmd](a)
