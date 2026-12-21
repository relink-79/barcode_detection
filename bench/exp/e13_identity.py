#!/usr/bin/env python3
"""E13 13e 구현 확인 (계획서 plans/E13_gallo_structure_decode_20261216.md 13e, 10-11절). nd.py 에 fb 옵션(기본 꺼짐)을 넣은 뒤 두 가지를 본다. 읽기만 하고 시간은 재지 않는다.
  ident        : 기본값(fb 없음) 출력이 같은가. E11 11a identity 도구의 함수(e11_offline.run_pipe·diff_report·IDENT)로 영상 전체 4,337프레임을 한 스레드로 호출한다.
                 (1) 새 nd.py 의 A류 안(R0, A4, A4A5, A4A5A1)이 R0 과 프레임마다 완전히 같은가(E11 Q1)
                 (2) 새 nd.py 대 옛 nd.py(results/e13/backup/nd_before_13e.py, sha256 8422eb30…) 가 같은 안끼리 프레임마다 완전히 같은가(R0, A4A5, 실시간 안 e13_base 의 --nd)
                 -> results/e13/identity_13e.md
  fb <안>      : fb 옵션을 켠 새 nd.py(fpar=1;rsplit=2;dsc=0 + fb=zr;fbk=2;fbsel=lru|rand|rank, 실시간 안과 같은 구조)를 expbench 워커처럼 set_frame(k)·set_motion 을 불러 영상 전체에 돌리고
                 오프라인 안(results/e13/offline/<안>.json: Zrlru_2 / Zrrand_2 / Zr2)과 비교한다: 고른 ROI 목록(sel_log, 프레임·박스·순서), 대체 해독 출력(fb_log 대 fb_obs), 읽힌 코드 집합, 코드별 첫 프레임·프레임 수
                 -> results/e13/fbcheck_13e_<안>.md
사용: venv-lab/bin/python exp/e13_identity.py ident | fb Zrlru_2
"""
import collections
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e11_offline as E  # noqa: E402
import e13_motion  # noqa: E402

OUT = ROOT / 'results/e13'
OLD = OUT / 'backup/nd_before_13e.py'
E13B = E.R0S + ';fpar=1;rsplit=2;dsc=0'     # matrix.py e13_base 의 --nd
IDENT_OUT = OUT / 'identity_13e.md'
OLD_LABEL = '옛 `nd.py`(13e 이전, 백업)'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def old_class():
    sp = importlib.util.spec_from_file_location('nd_before_13e', OLD)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m.NDPipeline


def cmd_ident():
    NEW = E.NDPipeline
    OLDC = old_class()
    L = ['# E13 13e: nd.py fb 옵션을 넣은 뒤 기본값 출력 동일성', '',
         '영상 전체 4,337프레임을 한 스레드로 호출(`pipe(frame)`, 프레임 버림 없음)하고 프레임마다 출력 `[(형식, 텍스트, 중심)]`(순서·float 그대로)을 비교했다. E11 11a 의 `run_pipe`·`diff_report`·`IDENT` 를 그대로 썼다. 시간은 적지 않는다(측정이 아님).', '',
         f'- 새 `exp/nd.py` sha256: `{sha(HERE / "nd.py")}`', f'- {OLD_LABEL} sha256: `{sha(OLD)}`', '']
    specs = dict(E.IDENT)
    specs['E13B'] = E13B            # 실시간 e13_base = e11_mfsx 의 --nd
    new = {}
    order = ['R0', 'A4', 'A4A5', 'E13B', 'A4A5A1']   # cvt=2(A4A5A1)는 cv2 스레드 수를 프로세스 전체에서 바꾼다(결과는 같고 속도만 달라진다. 시간은 안 쓴다)
    for name in order:
        print(f'### 새 nd.py {name}: {specs[name]}', flush=True)
        E.NDPipeline = NEW
        new[name] = E.run_pipe(specs[name], keep=True)['outs']
    old = {}
    for name in ['R0', 'A4A5', 'E13B']:
        print(f'### 옛 nd.py {name}: {specs[name]}', flush=True)
        E.NDPipeline = OLDC
        old[name] = E.run_pipe(specs[name], keep=True)['outs']
    E.NDPipeline = NEW
    L += ['## (1) 새 nd.py: A류 안 대 R0 (E11 Q1)', '', '| 안 | `--nd` | R0 과 프레임마다 완전히 같은가 | 다른 프레임 수 | 순서만 다른 프레임 수 |', '|---|---|---|---|---|']
    ok1 = True
    for name in ['A4', 'A4A5', 'A4A5A1']:
        ex, oo = E.diff_report(new['R0'], new[name])
        ok1 &= not ex
        L.append(f'| {name} | `{specs[name]}` | {"O" if not ex else "**X**"} | {len(ex)} | {len(oo)} |')
    L += ['', '## (2) 새 nd.py 대 옛 nd.py (같은 `--nd`, 프레임마다)', '', '| 안 | `--nd` | 프레임마다 완전히 같은가 | 다른 프레임 수 | 순서만 다른 프레임 수 | 프레임 수 | 읽은 항목 합 |', '|---|---|---|---|---|---|---|']
    ok2 = True
    for name in ['R0', 'A4A5', 'E13B']:
        ex, oo = E.diff_report(old[name], new[name])
        ok2 &= (not ex) and len(old[name]) == len(new[name]) == E.NFR
        L.append(f'| {name} | `{specs[name]}` | {"O" if not ex else "**X**"} | {len(ex)} | {len(oo)} | {len(new[name])} | {sum(len(o) for o in new[name])} |')
    L += ['', f'**기본값 동일성: ' + ('통과 (Q1 과 새·옛 nd.py 가 모두 프레임마다 완전히 같다)' if ok1 and ok2 else '미통과') + '**']
    IDENT_OUT.write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    if not (ok1 and ok2):
        sys.exit(6)


def cmd_fb(arm):
    mode, k_, sel = {'Zrlru_2': ('zr', 2, 'lru'), 'Zrrand_2': ('zr', 2, 'rand'), 'Zr2': ('zr', 2, 'rank'),
                     'Zrlru_4': ('zr', 4, 'lru'), 'Zrrand_4': ('zr', 4, 'rand'),
                     'Zrrandf_2': ('zr', 2, 'randf'), 'Zrrandf_4': ('zr', 4, 'randf')}[arm]      # E14 8-10절: 프레임별 시드 randf      # Zrlru_4·Zrrand_4·Zrrand_2(재확인): 규칙 밖 탐색(계획서 10-12절 4)
    off = json.loads((OUT / f'offline/{arm}.json').read_text(encoding='utf-8'))
    sp = f'{E13B};fb={mode};fbk={k_};fbsel={sel}'
    p = E.NDPipeline(sp, 1920, 1080)
    PX, PY = e13_motion.load()
    p.set_motion(lambda k: (float(PX[k]), float(PY[k]), False))
    cap = E.cv2.VideoCapture(E.VIDEO)
    ok, f0 = cap.read()
    for _ in range(3):
        p(f0)           # set_frame 을 부르지 않은 호출 = 워밍업(순위 규칙, 기록 없음)
    p.stats.update(frames=0, regions=0)
    p.fb_reset()
    texts, first, bytext = set(), {}, collections.Counter()
    for k, f in E.frames():
        p.set_frame(k)
        out = p(f)
        seen = set()
        for c in out:
            first.setdefault(c['text'], k)
            texts.add(c['text'])
            seen.add(c['text'])
        for t in seen:
            bytext[t] += 1
        if k % 1000 == 0:
            print(f'  k={k}', flush=True)
    rows = []
    sel_live = [[d['k']] + d['box'] for d in p.fb_sel_log]
    same_sel = (sel_live == off['sel_log']) if sel != 'rank' else None
    key = lambda d: (d['k'], tuple(d['roi']), d['text'], None if d['c'] is None else tuple(d['c']))
    fl_off = sorted(key(d) for d in off['fb_log'])
    fl_live = sorted(key(d) for d in p.fb_obs)
    same_obs = fl_off == fl_live
    same_texts = sorted(texts) == off['texts']
    same_first = first == {t: v for t, v in off['first_frame'].items()}
    same_by = dict(bytext) == off['frames_by_text']
    st = p.fb_stats
    L = [f'# E13 13e: fb 옵션(실시간 구조) 대 오프라인 {arm}', '',
         f'`--nd {sp}` 를 한 스레드(워커 역할)로 영상 전체에 호출했다(`set_frame(k)`, `set_motion` = 오프라인 누적 이동량). k=2 는 홀수 번째 ROI 를 보조 스레드가 읽는 실시간과 같은 구조다. nd.py sha256 `{sha(HERE / "nd.py")}`.', '',
         '| 항목 | 같은가 | 라이브 | 오프라인 |', '|---|---|---|---|',
         f'| 고른 ROI 목록(프레임, 박스, 순서) | {"해당 없음(rank 는 오프라인이 안 적음)" if same_sel is None else "O" if same_sel else "**X**"} | {len(sel_live)}줄 | {len(off["sel_log"]) if sel != "rank" else "-"}줄 |',
         f'| 대체 해독 출력(프레임, ROI, 텍스트, 중심) | {"O" if same_obs else "**X**"} | {len(fl_live)} | {len(fl_off)} |',
         f'| 읽힌 코드 집합 | {"O" if same_texts else "**X**"} | {len(texts)} | {len(off["texts"])} |',
         f'| 코드별 첫 프레임 | {"O" if same_first else "**X**"} | | |', f'| 코드별 읽힌 프레임 수 | {"O" if same_by else "**X**"} | | |',
         f'| 실패 ROI/프레임, 시도/프레임 | - | {st["fail_roi"] / E.NFR:.2f}, {st["tries"] / E.NFR:.2f} | {off["fail_roi_per_frame"]:.2f}, {off["try_per_frame"]:.2f} |', '']
    ok = (same_sel in (True, None)) and same_obs and same_texts and same_first and same_by
    if not same_obs:
        a, b = set(fl_off), set(fl_live)
        L += ['오프라인에만 있는 출력(앞 5):', '', f'`{sorted(a - b)[:5]}`', '', '라이브에만 있는 출력(앞 5):', '', f'`{sorted(b - a)[:5]}`', '']
    if same_sel is False:
        i = next((i for i, (x, y) in enumerate(zip(sel_live, off['sel_log'])) if x != y), None)
        L += [f'고른 ROI 가 처음 달라진 줄 {i}: 라이브 {sel_live[i] if i is not None and i < len(sel_live) else None}, 오프라인 {off["sel_log"][i] if i is not None and i < len(off["sel_log"]) else None}', '']
    L += [f'**{arm}: ' + ('통과 (같은 선택·같은 출력)' if ok else '미통과') + '**']
    (OUT / f'fbcheck_13e_{arm}.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    if not ok:
        sys.exit(6)


if __name__ == '__main__':
    if sys.argv[1] == 'ident':
        cmd_ident()
    elif sys.argv[1] == 'identr':       # E14 8-10절: fbsel=randf 를 더한 nd.py 의 기본값 동일성. 옛 판 = randf 를 더하기 전(sha 743c767e…, 13e·13f 실시간이 쓴 판)
        OLD = OUT / 'backup/nd_before_randf.py'
        IDENT_OUT = ROOT / 'results/e14/identity_randf.md'
        OLD_LABEL = '옛 `nd.py`(randf 를 더하기 전, 13e·13f 판, 백업)'
        cmd_ident()
    else:
        cmd_fb(sys.argv[2])
