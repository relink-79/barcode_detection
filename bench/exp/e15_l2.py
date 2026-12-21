#!/usr/bin/env python3
"""E15 L2 async fallback identity and one-thread throughput checks."""
import argparse
import collections
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e11_offline as E
import e13_identity as I
from nd import NDPipeline

OUT = ROOT / 'results/e15/l2'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _codes(out):
    return sorted((str(c['format']), c['text'], None if c['c'] is None else (float(c['c'][0]), float(c['c'][1]))) for c in out)


def identity():
    old_path = ROOT / 'results/e15/backup/nd_before_15c_l2.py'
    spec = importlib.util.spec_from_file_location('nd_before_15c_l2', old_path)
    old_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_mod)
    old, new = old_mod.NDPipeline(I.E13B, 1920, 1080), NDPipeline(I.E13B, 1920, 1080)
    a, b = [], []
    for _k, frame in E.frames():
        a.append(_codes(old(frame)))
    for _k, frame in E.frames():
        b.append(_codes(new(frame)))
    same = len(a) == len(b) == E.NFR and a == b
    OUT.mkdir(parents=True, exist_ok=True)
    report = [
        '# E15 15c L2 default identity', '',
        f'- 영상 프레임: old {len(a)}, new {len(b)}, 계획 {E.NFR}',
        f'- old nd.py SHA256: `{sha(old_path)}`', f'- new nd.py SHA256: `{sha(HERE / "nd.py")}`',
        f'- 프레임별 기본 출력(형식·문자열·중심): **{"통과" if same else "미통과"}**', '',
    ]
    (OUT / 'default_identity.md').write_text('\n'.join(report), encoding='utf-8')
    print('\n'.join(report), flush=True)
    if not same:
        sys.exit(6)


def fbcheck(k, threads):
    off = json.loads((ROOT / 'results/e14/offline/Zrrandf_4.json').read_text(encoding='utf-8'))
    sp = f'{I.E13B};fb=zr;fbk={k};fbsel=randf;fbasync=1;fbq=0;fbthreads={threads}'
    p = NDPipeline(sp, 1920, 1080)
    cap = E.cv2.VideoCapture(E.VIDEO)
    ok, f0 = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError('영상 첫 프레임을 읽지 못했다')
    for _ in range(3):
        p(f0)
    p.fb_reset()
    normal = collections.defaultdict(set)
    t0 = time.perf_counter()
    for f, frame in E.frames():
        p.set_frame(f)
        out = p(frame)
        normal[f].update(c['text'] for c in out)
        if f % 1000 == 0:
            print(f'fbcheck k={f}', flush=True)
    p.fb_async_close()
    done = p.take_fb_async()
    for d in done:
        for e in d['outputs']:
            normal[e['k']].add(e['text'])
    elapsed = time.perf_counter() - t0
    st = p.fb_stats
    key = lambda d: (int(d['k']), tuple(d['roi']), d['text'], None if d['c'] is None else tuple(d['c']))
    live_obs = sorted(key(d) for d in p.fb_obs)
    ref_obs = sorted(key(d) for d in off['fb_log'])
    live_sel = [[d['k']] + d['box'] for d in p.fb_sel_log]
    texts = set().union(*normal.values()) if normal else set()
    first = {text: min(f for f, ts in normal.items() if text in ts) for text in texts}
    by_text = collections.Counter(text for ts in normal.values() for text in ts)
    checks = {
        'frames': len(normal) == E.NFR,
        'selection': live_sel == off['sel_log'],
        'fallback_outputs': live_obs == ref_obs,
        'combined_texts': sorted(texts) == sorted(off['texts']),
        'first_frame': first == off['first_frame'],
        'frames_by_text': dict(by_text) == off['frames_by_text'],
        'requests_nonzero': st['tries'] > 0,
        'all_completed': st['fb_async_done'] == st['tries'] == len(done),
        'no_drop_or_error': st['fb_drop'] == st['fb_async_errors'] == 0,
    }
    rate = st['fb_async_done'] / st['fb_async_service_s'] if st['fb_async_service_s'] else 0.0
    result = dict(spec=sp, frames=len(normal), elapsed_s=elapsed, stats=st, request_rate_per_busy_s=rate,
                  offline_fallback_count=len(ref_obs), live_fallback_count=len(live_obs), checks=checks)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f'fbcheck_k{k}_t{threads}'
    (OUT / f'{tag}.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    report = ['# E15 15c L2 async fbcheck', '', f'- 설정: `{sp}`', f'- 처리량(완료 요청 / 전용 해독 스레드 사용 초): **{rate:.2f} req/s** (목표 156 req/s)',
              f'- 총 요청/완료/버림/오류: {st["tries"]}/{st["fb_async_done"]}/{st["fb_drop"]}/{st["fb_async_errors"]}',
              f'- 큐 high-water: {st["fb_async_qmax"]}; queue limit 0 = unbounded offline fbcheck', '', '| 검사 | 결과 |', '|---|---|']
    report += [f'| {name} | {"통과" if passed else "미통과"} |' for name, passed in checks.items()]
    report += ['', f'**결과: {"통과" if all(checks.values()) else "미통과"}**', '']
    (OUT / f'{tag}.md').write_text('\n'.join(report), encoding='utf-8')
    print('\n'.join(report), flush=True)
    if not all(checks.values()):
        sys.exit(6)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('identity')
    f = sp.add_parser('fbcheck')
    f.add_argument('--k', type=int, choices=(2, 4), default=4)
    f.add_argument('--threads', type=int, choices=(1, 2), default=1)
    a = ap.parse_args()
    identity() if a.cmd == 'identity' else fbcheck(a.k, a.threads)
