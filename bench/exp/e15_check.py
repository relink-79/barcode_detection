#!/usr/bin/env python3
"""E15 15a 0단계 + 오프라인 한 스레드 계측 (계획서 plans/E15_cpu_relief_gpu_20261218.md 15a 0단계, 9-2절). 시간은 판정에 안 쓴다(0단계). 하나라도 다르면 compare 가 exit 6.
  run <이름> --spec <nd 설정> [--prof] [--old] [--out DIR]   한 스레드(워커 역할)로 영상 4,337프레임 전체에 nd 를 호출한다. expbench 워커처럼 set_frame(k)를 부른다.
        --prof : nd 의 prof=True(계측 경로). --old : results/e15/backup/nd_before_15a.py(계측 추가 전 nd.py)로. 출력 DIR/<이름>.json (프레임별 출력, 고른 ROI, 대체 해독 출력, 통계)
        --prof 이고 --out 이 있으면 DIR 에 frames_prof.csv, roi_prof.csv, fb_frames.csv, fb_prof.csv 도 쓴다(① 오프라인 한 스레드 R 계측: 혼자 잰 값)
  compare                                                    0단계 대조: 기본값(fb 없음) 새 nd 대 옛 nd, Zr·randf·2 와 ·4 각각 계측 끔 대 --prof, --prof 대 14c 오프라인. -> results/e15/check_0step.md
대조 항목: 프레임별 코드(문자열, 위치), 고른 ROI와 순서(프레임, 박스, 보조/워커), 시도 수(fb_stats), 대체 해독 문자열·위치(fb_obs). 대체 해독 시도가 0이면 통과가 아니다.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e11_offline as E  # noqa: E402
import e13_identity as I  # noqa: E402

OUT = ROOT / 'results/e15'
SPECS = dict(base=I.E13B, zr2=f'{I.E13B};fb=zr;fbk=2;fbsel=randf', zr4=f'{I.E13B};fb=zr;fbk=4;fbsel=randf')   # e13_identity.E13B 에는 cvt 가 없다(cv2 스레드 수 기본)
SPECS.update(zr2c=f'{I.E13B};cvt=2;fb=zr;fbk=2;fbsel=randf', zr4c=f'{I.E13B};cvt=2;fb=zr;fbk=4;fbsel=randf')   # 실시간 e15_r·e15_k4s 와 같은 인자(matrix.py E13B = cvt=2). 14c 오프라인·0단계 첫 판은 cvt 없이 돌았다
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
STAGES = ['gray', 'tile', 'roi_find', 'rf_resize', 'rf_grad', 'rf_thresh', 'rf_box', 'skipcov', 'roi_dec', 'call', 'find_wait', 'find_lat', 'rdec_w', 'rdec_a', 'odd_wait', 'odd_lat']


def load_nd(old):
    if not old:
        return E.NDPipeline
    spec = importlib.util.spec_from_file_location('nd_old', ROOT / 'results/e15/backup/nd_before_15a.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.NDPipeline


def cmd_run(a):
    ND = load_nd(a.old)
    p = ND(a.spec, 1920, 1080, prof=True) if a.prof else ND(a.spec, 1920, 1080)
    cap = E.cv2.VideoCapture(E.VIDEO)
    ok, f0 = cap.read()
    for _ in range(3):
        p(f0)               # set_frame 을 부르지 않은 호출 = 워밍업(순위 규칙, 기록 없음)
    p.stats.update(frames=0, regions=0)
    if a.prof:
        p.take_prof()
    use_fb = bool(getattr(p, 'fb', ''))
    if use_fb:
        p.fb_reset()
    frames, recs = [], []
    t0 = time.perf_counter()
    for k, f in E.frames():
        if a.max_frames and k >= a.max_frames:
            break
        if use_fb:
            p.set_frame(k)
        w0, c0 = time.perf_counter(), time.thread_time()
        out = p(f)
        w1, c1 = time.perf_counter(), time.thread_time()
        frames.append(sorted([c['text'], None if c['c'] is None else [round(float(c['c'][0]), 3), round(float(c['c'][1]), 3)]] for c in out))
        if a.prof:
            recs.append(dict(k=k, wid=0, rec=p.take_prof(), wall=w1 - w0, cpu=c1 - c0))
        if k % 1000 == 0:
            print(f'  {a.name} k={k} ({time.perf_counter() - t0:.0f}s)', flush=True)
    res = dict(name=a.name, spec=a.spec, prof=a.prof, old=a.old, nd_sha256=sha(HERE / 'nd.py') if not a.old else sha(ROOT / 'results/e15/backup/nd_before_15a.py'), frames=frames, wall_s=time.perf_counter() - t0)
    if use_fb:
        res['sel'] = [[d['k'], d['box'], d['th'], d['site']] for d in p.fb_sel_log]
        res['obs'] = sorted([d['k'], d['roi'], d['text'], d['c'], d['th']] for d in p.fb_obs)
        res['stats'] = {k: int(v) for k, v in p.fb_stats.items()}
    if a.prof:
        res['n_fbcalls'] = sum(len((r['rec'] or {}).get('fbcalls', [])) for r in recs)
        res['n_fbcalls_by_frame_ok'] = all(len((r['rec'] or {}).get('fbcalls', [])) == (r['rec'] or {}).get('n_fb_try', 0) for r in recs)
        if a.out and a.csv:
            write_csv(Path(a.csv), recs)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f'{a.name}.json').write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
    print(f'{a.name}: 끝 {res["wall_s"]:.0f}s, 코드 프레임 {len(frames)}', flush=True)


def write_csv(d, recs):
    """오프라인 한 스레드 계측 기록을 expbench --prof 와 같은 모양(frames_prof.csv, roi_prof.csv)으로 쓴다. 입력 스레드·큐가 없으므로 t_q/t_start/t_end/qwait/fin 은 0."""
    import csv

    import e15_io
    d.mkdir(parents=True, exist_ok=True)
    ms_ = lambda v: round(v * 1000, 4)
    TOP = ['gray', 'tile', 'roi_find', 'skipcov', 'roi_dec']
    fcols = ['k', 'wid', 't_q_ms', 't_start_ms', 't_end_ms', 'qwait_ms', 'dec_ms', 'dec_cpu_ms', 'fin_ms'] + [f'{s_}_{x}' for s_ in STAGES for x in ('w', 'c')] + \
            ['stage_sum_ms', 'n_tile_reg', 'n_cand', 'n_roi_raw', 'n_roi_dec', 'n_found', 'tile_up_w', 'tile_zx_w', 'tile_zx_c', 'roi_up_w', 'roi_up_c', 'roi_zx_w', 'roi_zx_c', 'roi_ok', 'roi_reg',
             'roi_up_aux_w', 'roi_up_aux_c', 'roi_zx_aux_w', 'roi_zx_aux_c', 'roi_reg_aux']
    with open(d / 'frames_prof.csv', 'w', newline='') as ff, open(d / 'roi_prof.csv', 'w', newline='') as fr_:
        wf, wr = csv.writer(ff), csv.writer(fr_)
        wf.writerow(fcols)
        wr.writerow(['k', 'wid', 'kind', 'idx', 'w', 'h', 'orient', 'up_ms', 'up_cpu_ms', 'zx_ms', 'zx_cpu_ms', 'nfound', 'thr'])
        for pr in recs:
            rec = pr['rec'] or dict(regions=[])
            st = {s_: rec.get(s_, (0.0, 0.0)) for s_ in STAGES}
            tile = [g for g in rec['regions'] if g[0] == 0]
            roi = [g for g in rec['regions'] if g[0] == 1]
            row = [pr['k'], 0, 0, 0, 0, 0, ms_(pr['wall']), ms_(pr['cpu']), 0] + [ms_(v) for s_ in STAGES for v in st[s_]]
            row += [ms_(sum(st[s_][0] for s_ in TOP)), len(tile), rec.get('n_cand', 0), rec.get('n_roi_raw', 0), rec.get('n_roi_dec', 0), rec.get('n_found', 0),
                    ms_(sum(g[4] for g in tile)), ms_(sum(g[6] for g in tile)), ms_(sum(g[7] for g in tile)),
                    ms_(sum(g[4] for g in roi)), ms_(sum(g[5] for g in roi)), ms_(sum(g[6] for g in roi)), ms_(sum(g[7] for g in roi)), sum(1 for g in roi if g[8] > 0), len(roi)]
            ra = [g for g in roi if len(g) > 9 and g[9] == 1]
            row += [ms_(sum(g[4] for g in ra)), ms_(sum(g[5] for g in ra)), ms_(sum(g[6] for g in ra)), ms_(sum(g[7] for g in ra)), len(ra)]
            wf.writerow(row)
            for kind, grp in (('tile', tile), ('roi', roi)):
                for i, g in enumerate(grp):
                    wr.writerow([pr['k'], 0, kind, i, g[1], g[2], g[3], ms_(g[4]), ms_(g[5]), ms_(g[6]), ms_(g[7]), g[8], g[9] if len(g) > 9 else 0])
    e15_io.write_fb(d, recs)


def cmp_runs(A, B, what):
    """두 실행 결과 A, B 의 대조. [(항목, 같은가, 설명)]"""
    rows = [('프레임별 코드(문자열, 위치)', A['frames'] == B['frames'], f'{sum(len(x) for x in A["frames"])} 개 대 {sum(len(x) for x in B["frames"])} 개')]
    if 'sel' in A and 'sel' in B:
        rows += [('고른 ROI 와 순서(프레임, 박스, 보조/워커, 자리)', A['sel'] == B['sel'], f'{len(A["sel"])} 줄 대 {len(B["sel"])} 줄'),
                 ('시도 수·통계(frames, fail_roi, tries, accepted)', all(A['stats'][k] == B['stats'][k] for k in ('frames', 'fail_roi', 'tries', 'accepted')), f'{ {k: A["stats"][k] for k in ("frames", "fail_roi", "tries", "accepted")} } 대 { {k: B["stats"][k] for k in ("frames", "fail_roi", "tries", "accepted")} }'),
                 ('대체 해독 문자열·위치(프레임, ROI, 텍스트, 중심, 보조/워커)', A['obs'] == B['obs'], f'{len(A["obs"])} 건 대 {len(B["obs"])} 건'),
                 ('대체 해독 시도가 있었다(0 아님)', A['stats']['tries'] > 0 and B['stats']['tries'] > 0, f'{A["stats"]["tries"]}, {B["stats"]["tries"]}')]
    return rows


def vs_14c(A, arm):
    off = json.loads((ROOT / f'results/e14/offline/{arm}.json').read_text(encoding='utf-8'))
    key = lambda d: (d['k'], tuple(d['roi']), d['text'], None if d['c'] is None else tuple(d['c']))
    obs = sorted((o[0], tuple(o[1]), o[2], None if o[3] is None else tuple(o[3])) for o in A['obs'])
    sel = [[s[0]] + s[1] for s in A['sel']]
    texts = sorted({t for fr in A['frames'] for t, _c in fr})
    return [('14c 오프라인과 고른 ROI(프레임, 박스, 순서)', sel == off['sel_log'], f'{len(sel)} 줄 대 {len(off["sel_log"])} 줄'),
            ('14c 오프라인과 대체 해독 원 출력', obs == sorted(key(d) for d in off['fb_log']), f'{len(obs)} 건 대 {len(off["fb_log"])} 건'),
            ('14c 오프라인과 읽힌 코드 문자열 집합', texts == off['texts'], f'{len(texts)} 개 대 {len(off["texts"])} 개')]


def cmd_compare(a):
    R = {n: json.loads((OUT / f'check/{n}.json').read_text(encoding='utf-8')) for n in ('base_old', 'base_new', 'base_prof', 'zr2_off', 'zr2_prof', 'zr4_off', 'zr4_prof')}
    L = ['# E15 15a 0단계: 계측 켬/끔 동일성 (오프라인 한 스레드, 영상 4,337프레임; 시간은 판정에 쓰지 않는다)', '',
         f'새 nd.py sha256 `{sha(HERE / "nd.py")}`(계측 경로에 대체 해독·단계 기록 추가), 옛 nd.py(계측 추가 전, E14 14d 판) sha256 `{sha(ROOT / "results/e15/backup/nd_before_15a.py")}`. `exp/e15_check.py`, 입력 폴더 `results/e15/check/`.',
         '각 실행은 expbench 워커처럼 한 스레드에서 `set_frame(k)`, `nd(frame)` 을 불렀고(`rsplit=2` 라 고른 순서의 홀수 번째는 보조 스레드), 대조 항목은 계획 15a 0단계 그대로다. NVTX 는 ③층 때 한다.', '']
    ok = True
    sections = [('1. 기본값(fb 없음) 출력 동일성: 새 nd.py(계측 끔) 대 옛 nd.py', cmp_runs(R['base_new'], R['base_old'], '')),
                ('2. 기본값(fb 없음): 새 nd.py 계측 끔 대 `prof=True`', cmp_runs(R['base_new'], R['base_prof'], '')),
                ('3. Zr·randf·2: 계측 끔 대 `prof=True`', cmp_runs(R['zr2_off'], R['zr2_prof'], '') + vs_14c(R['zr2_off'], 'Zrrandf_2') + vs_14c(R['zr2_prof'], 'Zrrandf_2')),
                ('4. Zr·randf·4: 계측 끔 대 `prof=True`', cmp_runs(R['zr4_off'], R['zr4_prof'], '') + vs_14c(R['zr4_off'], 'Zrrandf_4') + vs_14c(R['zr4_prof'], 'Zrrandf_4'))]
    for title, rows in sections:
        L += [f'## {title}', '', '| 항목 | 같은가 | 값 |', '|---|---|---|']
        for name, same, desc in rows:
            L.append(f'| {name} | {"O" if same else "**X**"} | {desc} |')
            ok = ok and same
        L.append('')
    RC = {n: json.loads((OUT / f'check/{n}.json').read_text(encoding='utf-8')) for n in ('zr2c_off', 'zr2c_prof', 'zr4c_off', 'zr4c_prof') if (OUT / f'check/{n}.json').exists()}
    if len(RC) == 4:
        sec = []
        for k_, arm in (('2', 'Zrrandf_2'), ('4', 'Zrrandf_4')):
            sec += [(f'cvt=2 Zr·randf·{k_}: 계측 끔 대 `prof=True`', cmp_runs(RC[f'zr{k_}c_off'], RC[f'zr{k_}c_prof'], '')),
                    (f'cvt=2 Zr·randf·{k_}: 계측 끔 cvt=2 대 계측 끔 cvt 기본(위 3·4절)', cmp_runs(RC[f'zr{k_}c_off'], R[f'zr{k_}_off'], '') + vs_14c(RC[f'zr{k_}c_off'], arm)),
                    (f'cvt=2 Zr·randf·{k_}: `prof=True` cvt=2 대 `prof=True` cvt 기본', cmp_runs(RC[f'zr{k_}c_prof'], R[f'zr{k_}_prof'], ''))]
        sections += sec
        L += ['(0단계 첫 판은 `e13_identity.E13B`(cvt 없음)로 돌렸고, 실시간 e15_r·e15_k4s 는 `cvt=2` 라 5절 아래에 cvt=2 로 다시 돌린 판을 더했다. 같은 점검 항목이다.)', '']
    for title, rows in sections[4:]:
        L += [f'## {title}', '', '| 항목 | 같은가 | 값 |', '|---|---|---|']
        for name, same, desc in rows:
            L.append(f'| {name} | {"O" if same else "**X**"} | {desc} |')
            ok = ok and same
        L.append('')
    pc = [('zr2_prof', R['zr2_prof']), ('zr4_prof', R['zr4_prof'])] + [(n, RC[n]) for n in ('zr2c_prof', 'zr4c_prof') if n in RC]
    L += ['## 5. 계측 경로의 대체 해독 호출 기록', '', '| 실행 | 계측이 적은 호출 수 | fb_stats 의 시도 수 | 프레임마다 호출 수 = 그 프레임 시도 수 |', '|---|---|---|---|']
    for n, r in pc:
        g = r['n_fbcalls'] == r['stats']['tries'] and r['n_fbcalls_by_frame_ok']
        ok = ok and g
        L.append(f'| {n} | {r["n_fbcalls"]} | {r["stats"]["tries"]} | {"O" if g else "**X**"} |')
    L += ['', '## 6. 실행 시간(참고, 판정 아님; 기본값 새/옛, k=2 끔/계측, k=4 끔/계측)', '', '| 실행 | 걸린 시간 s |', '|---|---|'] + [f'| {n} | {R[n]["wall_s"]:.0f} |' for n in R]
    L += ['', '(이 시간은 세 실행이 보드에서 같이 돌 수 있어 서로 영향을 준 값이다. 계측 비용은 ①의 실시간 회차에서 본다.)', '', '**0단계 동일성: ' + ('통과 (차이 0건)' if ok else '미통과 (위 X 참고)') + '**']
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'check_0step.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    if not ok:
        sys.exit(6)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('run')
    r.add_argument('name')
    r.add_argument('--spec', required=True, help='base|zr2|zr4 또는 nd 설정 문자열')
    r.add_argument('--prof', action='store_true')
    r.add_argument('--old', action='store_true')
    r.add_argument('--out', default=str(OUT / 'check'))
    r.add_argument('--csv', default='', help='prof 일 때 단계 CSV 를 쓸 폴더')
    r.add_argument('--max-frames', type=int, default=0, help='점검용: 앞 N프레임만(비교에는 쓰지 않는다)')
    sp.add_parser('compare')
    a = ap.parse_args()
    if a.cmd == 'run':
        a.spec = SPECS.get(a.spec, a.spec)
        cmd_run(a)
    else:
        cmd_compare(a)
