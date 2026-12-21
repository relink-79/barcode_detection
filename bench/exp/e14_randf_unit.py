#!/usr/bin/env python3
"""E14 8-10절 단위 확인: fbsel=randf 는 프레임 처리 순서·스레드와 무관하게 프레임마다 같은 ROI 를 고르는가. 정확도만 본다(시간 안 잼).
영상에서 40프레임마다 한 장(약 109장)을 뽑아 같은 nd.py(fb=zr;fbk=2;fbsel=randf, 실시간 안 구조)로 세 번 처리한다.
  (가) 영상 순서, 한 스레드  (나) 무작위로 섞은 순서, 한 스레드  (다) 섞은 순서, 워커 3개가 큐에서 하나씩 가져가 한 인스턴스를 같이 씀(expbench 와 같은 구조)
프레임마다 (고른 ROI 박스 목록과 순서, 읽힌 출력, 대체 해독 출력)이 세 번 모두 같아야 한다. 참고로 같은 틀에서 fbsel=rand(E13)는 (나)·(다)에서 달라지는지도 본다(기존 동작 확인).
사용: venv-lab/bin/python exp/e14_randf_unit.py      -> results/e14/randf_unit.md
"""
import queue
import sys
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e11_offline as E  # noqa: E402
import e13_identity as I  # noqa: E402

STEP = 40
SEED_SHUF = 20261801


def load():
    return {k: f for k, f in E.frames() if k % STEP == 0}


def make(sel):
    p = E.NDPipeline(f'{I.E13B};fb=zr;fbk=2;fbsel={sel}', 1920, 1080)
    p.set_motion(lambda k: (0.0, 0.0, False))
    return p


def run(sel, fr, order, nthreads):
    p = make(sel)
    f0 = fr[order[0]]
    for _ in range(3):
        p(f0)                                   # 워밍업(set_frame 없음: 기록·난수 상태를 건드리지 않음)
    p.fb_reset()
    outs = {}
    q = queue.Queue()
    for k in order:
        q.put(k)

    def work():
        while True:
            try:
                k = q.get_nowait()
            except queue.Empty:
                return
            p.set_frame(k)
            o = p(fr[k])
            outs[k] = sorted((c['text'], tuple(np.round(np.asarray(c['center'], float), 1)) if c.get('center') is not None else None) for c in o)
    if nthreads == 1:
        work()
    else:
        ts = [threading.Thread(target=work, name=f'w{i}') for i in range(nthreads)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    sels = {}
    for d in p.fb_sel_log:
        sels.setdefault(d['k'], []).append(tuple(d['box']))
    obs = {}
    for d in p.fb_obs:
        obs.setdefault(d['k'], []).append((tuple(d['roi']), d['text']))
    obs = {k: sorted(v) for k, v in obs.items()}
    return dict(sel=sels, obs=obs, outs=outs, stats=dict(p.fb_stats))


def main():
    fr = load()
    ks = sorted(fr)
    rng = np.random.default_rng(SEED_SHUF)
    shuf = [ks[i] for i in rng.permutation(len(ks))]
    L = ['# E14 8-10절 단위 확인: fbsel=randf 는 처리 순서·스레드와 무관한가', '',
         f'- 프레임 {len(ks)}장(영상 40프레임마다 한 장, k = 0, 40, ...). nd.py sha256 `{I.sha(HERE / "nd.py")}`. `--nd` = `{I.E13B};fb=zr;fbk=2;fbsel=<값>`. 정확도만 본다(시간 안 잼).',
         f'- (가) 영상 순서 한 스레드 (나) 섞은 순서(시드 {SEED_SHUF}) 한 스레드 (다) 섞은 순서, 워커 3개가 큐에서 가져가 한 인스턴스를 같이 씀(expbench 와 같은 구조).',
         '- 비교: 프레임마다 (고른 ROI 박스와 순서 / 읽힌 출력 / 대체 해독이 낸 출력)이 같은 프레임 수.', '']
    allok = True
    for sel in ('randf', 'rand'):
        print(f'### {sel}', flush=True)
        a = run(sel, fr, ks, 1)
        b = run(sel, fr, shuf, 1)
        c = run(sel, fr, shuf, 3)
        L += [f'## fbsel={sel}', '', '| 비교 | 고른 ROI 같은 프레임 | 읽힌 출력 같은 프레임 | 대체 해독 출력 같은 프레임 | 전체 프레임 |', '|---|---|---|---|---|']
        for nm, x in (('(가) 대 (나)', b), ('(가) 대 (다)', c)):
            s_ = sum(1 for k in ks if a['sel'].get(k) == x['sel'].get(k))
            o_ = sum(1 for k in ks if a['outs'][k] == x['outs'][k])
            f_ = sum(1 for k in ks if a['obs'].get(k) == x['obs'].get(k))
            L.append(f'| {nm} | {s_} | {o_} | {f_} | {len(ks)} |')
            if sel == 'randf':
                allok &= (s_ == o_ == f_ == len(ks))
        L += ['', f'- (가) 통계: 실패 ROI {a["stats"]["fail_roi"]}, 시도 {a["stats"]["tries"]}, 받아들임 {a["stats"]["accepted"]}, 고른 줄 {sum(len(v) for v in a["sel"].values())}', '']
    L += [f'**fbsel=randf 단위 확인: ' + ('통과 (처리 순서·스레드와 무관하게 프레임마다 같은 ROI, 같은 출력)' if allok else '미통과') + '**',
          '(fbsel=rand 는 같은 확인에서 달라지는 것이 정상이다: 난수 하나를 처리 순서대로 나눠 쓰므로. 기존 동작 확인용 참고)']
    (ROOT / 'results/e14/randf_unit.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    if not allok:
        sys.exit(6)


if __name__ == '__main__':
    main()
