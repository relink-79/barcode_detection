#!/usr/bin/env python3
"""E14 실시간 선택·원 출력 검사(측정 아님, 판정에 안 씀). 8-11절 스모크(14b)와 14d 회차별 기록(8-17절 1번)에 쓴다.
실시간 fbsel=randf 가 고른 ROI(fb_sel.jsonl)를 오프라인 같은 안(sel_log)과 프레임마다 대 보고, 대체 해독이 받아들인 원 출력(fb_obs.jsonl)을 오프라인 fb_log 와 대 본다. 두 검사는 따로 센다.
핵심: expbench 가 set_frame 에 넘기는 j['k'] 와 오프라인(fbcheck, FbPipeline.kmap)의 프레임 번호가 같은 체계인가. randf 는 프레임이 한 칸만 어긋나도 고른 ROI 가 전부 바뀐다.
비교 대상 프레임 = 실시간이 실제로 해독한 프레임(frames.csv 의 dec_cpu > 0, 즉 job_drop 되지 않은 프레임) 중 영상 앞 N프레임(--max-seconds). 100% 가 아니면 --strict 일 때 exit 6.
14d 고침(8-17절 1번): 비교 로직(선택 박스·순서, 원 출력 목록)은 그대로 두고, 오프라인 원본 경로와 결과 경로를 인자로 받는다. 결과는 안·회차별 새 파일에 쓴다
  (기존 results/e14/randf_live_smoke.md 는 건드리지 않는다. 결과 파일이 이미 있으면 덮어쓰지 않고 멈춘다).
사용: venv-lab/bin/python exp/e14_randf_live_check.py <실행 폴더> --off <오프라인 안 json> --out <결과 md> [--label 안 이름] [--round 회차] [--strict]
      14b 스모크와 같은 결과를 내려면: --off results/e13/offline/Zrrandf_2.json --label Zr·randf·2 --out <새 경로>
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--off', required=True, help='오프라인 안 json(sel_log, fb_log 가 들어 있는 것)')
    ap.add_argument('--out', required=True, help='결과 md 경로(이미 있으면 멈춘다)')
    ap.add_argument('--label', default=None, help='제목에 쓸 안 이름(기본: 오프라인 json 의 name)')
    ap.add_argument('--round', default='-', help='회차(머리에 적는다)')
    ap.add_argument('--strict', action='store_true', help='100% 가 아니면 exit 6')
    a = ap.parse_args()
    d = Path(a.run_dir)
    offp, outp = Path(a.off), Path(a.out)
    if not offp.is_absolute():
        offp = ROOT / offp
    if not outp.is_absolute():
        outp = ROOT / outp
    assert not outp.exists(), f'결과 파일이 이미 있다(덮어쓰지 않는다): {outp}'
    off = json.loads(offp.read_text(encoding='utf-8'))
    label = a.label or off.get('name', offp.stem)
    s = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
    f = pd.read_csv(d / 'frames.csv')
    done = set(int(k) for k, c in zip(f.k, f.dec_cpu) if c > 0)         # 해독이 끝난 프레임(job_drop 된 프레임은 dec_cpu 0)
    nmax = int(f.k.max()) + 1
    A, B = defaultdict(list), defaultdict(list)
    for k, x1, y1, x2, y2 in off['sel_log']:
        if k in done:
            A[k].append((x1, y1, x2, y2))
    sel = [json.loads(x) for x in (d / 'fb_sel.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    sel.sort(key=lambda r: (r['k'], r['t']))
    for r in sel:
        if r['k'] in done:
            B[r['k']].append(tuple(r['box']))
    ks = sorted(set(A) | set(B))
    same_seq = sum(1 for k in ks if A[k] == B[k])
    same_set = sum(1 for k in ks if set(A[k]) == set(B[k]))
    lines_a, lines_b = sum(len(v) for v in A.values()), sum(len(v) for v in B.values())
    only_live = [k for k in ks if k in B and k not in A]
    only_off = [k for k in ks if k in A and k not in B]
    # 대체 해독 출력(받아들인 것)도 같은 프레임 안에서 대 본다
    key = lambda r: (r['k'], tuple(r['roi']), r['text'])
    ol = sorted(key(r) for r in map(json.loads, (d / 'fb_obs.jsonl').read_text(encoding='utf-8').splitlines()) if r and r['k'] in done) if (d / 'fb_obs.jsonl').stat().st_size > 1 else []
    oo = sorted(key(r) for r in off['fb_log'] if r['k'] in done)
    sel_ok = (same_seq == len(ks) and len(ks) > 0)
    ok = (sel_ok and ol == oo)
    L = [f'# E14 실시간 스모크·회차 기록: fbsel 실시간 선택·원 출력 대 오프라인 {label} (측정 아님, 판정에 안 씀)', '',
         f'- 안 `{label}`, 회차 {a.round}, 오프라인 원본 `{offp.relative_to(ROOT) if ROOT in offp.parents else offp}`(그때 nd.py sha256 `{off.get("nd_sha256", "?")[:16]}…`), 실행 폴더 `{d.relative_to(ROOT) if d.is_absolute() and ROOT in d.parents else d}`',
         f'- 실시간: 영상 앞 {nmax}프레임, job_drop {s["job_drop"]}, drop {s["drop_pct"]}%, fps {s["proc_fps"]:.2f}, lag P95 {s["lag_p95_ms"]:.1f} ms(기록만, 판정에 안 씀). 해독이 끝난 프레임 {len(done)}개.',
         '- 비교: 해독이 끝난 프레임에서 (고른 ROI 박스와 고른 순서)가 오프라인 sel_log 와 같은가. job_drop 된 프레임은 뺀다. 원 출력은 ·c 전 원 출력(fb_obs.jsonl 대 fb_log)이다.', '',
         '| 항목 | 값 |', '|---|---|',
         f'| 선택이 있는 프레임(실시간 ∪ 오프라인, 해독이 끝난 것만) | {len(ks)} |',
         f'| 박스·순서까지 같은 프레임 | {same_seq} ({100 * same_seq / max(1, len(ks)):.2f}%) |',
         f'| 박스 집합이 같은 프레임 | {same_set} |',
         f'| 고른 줄 수 (실시간 / 오프라인) | {lines_b} / {lines_a} |',
         f'| 실시간에만 있는 프레임 / 오프라인에만 있는 프레임 | {len(only_live)} / {len(only_off)} |',
         f'| 대체 해독이 받아들인 원 출력 (실시간 / 오프라인) | {len(ol)} / {len(oo)} ({"같음" if ol == oo else "**다름**"}) |', '']
    if not ok:
        bad = [k for k in ks if A[k] != B[k]][:5]
        L += [f'처음 다른 프레임(앞 5): {bad}', '']
        for k in bad[:3]:
            L += [f'- k={k}: 실시간 {B[k]} / 오프라인 {A[k]}']
        if ol != oo:
            L += [f'- 원 출력 처음 다른 것: 실시간에만 {sorted(set(ol) - set(oo))[:3]} / 오프라인에만 {sorted(set(oo) - set(ol))[:3]}']
        L += ['']
    L += [f'- 선택 일치: {"통과" if sel_ok else "**미통과**"} ({same_seq}/{len(ks)}), 원 출력 일치: {"통과" if ol == oo else "**미통과**"} ({len(ol)} 대 {len(oo)}건, 목록 {"완전 일치" if ol == oo else "불일치"})', '',
          f'**실시간 선택·원 출력 = 오프라인 {label}: ' + ('통과 (프레임 번호 체계가 같고 고른 ROI·순서와 원 출력이 100% 같다)' if ok else '미통과: 스모크면 멈추고 보고한다') + '**']
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    if not ok and a.strict:
        sys.exit(6)


if __name__ == '__main__':
    main()
