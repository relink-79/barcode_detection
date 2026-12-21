#!/usr/bin/env python3
"""E14 14d 측정 전 구현 확인 (계획서 plans/E14_technique_bench_20261217.md 8-14절 14d 지시 A1·A5). 보드 측정이 아니다(시간은 안 쓴다). 하나라도 다르면 exit 6.
  ident           nd.py(fb=t3·fbc 를 더한 판)의 기본값 출력이 옛 nd.py(results/e13/backup/nd_before_13e.py, sha256 8422eb30…, 13e 이전)와 영상 4,337프레임 모두 같은지.
                  e13_identity.cmd_ident 를 그대로 부르고(읽기만) 결과 경로·라벨만 바꾼다.  -> results/e14/live/identity_14d.md
  fb <안> [fbc]   fb 옵션을 켠 nd.py 를 expbench 워커처럼(set_frame, set_motion) 한 스레드로 영상 전체에 돌려 14c 오프라인 같은 안(results/e14/offline/<안>.json)과 대조한다:
                  고른 ROI(프레임·박스·순서), 대체 해독 원 출력(fb_obs 대 fb_log), 읽힌 코드 집합·첫 프레임·프레임 수.   안: Zrrandf_2 (zr,2,randf)  T3randf_4 (t3,4,randf)
                  fbc 를 붙이면 fbc=1 로 돌려 정상 경로 출력(합치지 않음)과 take_fb() 원 출력을 따로 받아 정상 경로 문자열이 오프라인 normal_texts 와 같은지, 원 출력이 fb_obs 와 같은지 본다.
                  -> results/e14/live/check_<안>[_fbc].md
  filter          실시간 ·c 거르기(exp/e14_cfilter.py)에 14c T3randf_4 의 원 출력 463건과 motion_full.npz 움직임을 넣는다. 도착 순서 = 프레임 순서, ±3프레임 뒤섞기(시드 20261219, 5벌).
                  모든 경우에 확정된 관측 집합이 14c ·c(e14_report.make_c)와 관측 단위로 같고 책 집합이 같은지(291권).  -> results/e14/live/check_filter.md
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e11_offline as E  # noqa: E402
import e13_identity as I  # noqa: E402
import e13_motion  # noqa: E402
import e14_cfilter as CF  # noqa: E402
import e14_report as R14  # noqa: E402
import recall  # noqa: E402

OUT = ROOT / 'results/e14'
LIVE = OUT / 'live'
ARMS = {'Zrrandf_2': ('zr', 2, 'randf'), 'T3randf_4': ('t3', 4, 'randf')}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cmd_ident():
    LIVE.mkdir(parents=True, exist_ok=True)
    I.IDENT_OUT = LIVE / 'identity_14d.md'
    I.OLD_LABEL = '옛 `nd.py`(13e 이전, 백업)'
    I.cmd_ident()           # 통과가 아니면 안에서 exit 6


def cmd_fb(arm, fbc):
    mode, k_, sel = ARMS[arm]
    off = json.loads((OUT / f'offline/{arm}.json').read_text(encoding='utf-8'))
    sp = f'{I.E13B};fb={mode};fbk={k_};fbsel={sel}' + (';fbc=1' if fbc else '')
    p = E.NDPipeline(sp, 1920, 1080)
    PX, PY = e13_motion.load()
    p.set_motion(lambda k: (float(PX[k]), float(PY[k]), False))
    cap = E.cv2.VideoCapture(E.VIDEO)
    ok, f0 = cap.read()
    for _ in range(3):
        p(f0)           # set_frame 을 부르지 않은 호출 = 워밍업(순위 규칙, 기록 없음)
    p.stats.update(frames=0, regions=0)
    p.fb_reset()
    texts, first, bytext, raw = set(), {}, collections.Counter(), []
    for k, f in E.frames():
        p.set_frame(k)
        out = p(f)
        if fbc:
            raw.extend(p.take_fb())
        seen = set()
        for c in out:
            first.setdefault(c['text'], k)
            texts.add(c['text'])
            seen.add(c['text'])
        for t in seen:
            bytext[t] += 1
        if k % 1000 == 0:
            print(f'  k={k}', flush=True)
    sel_live = [[d['k']] + d['box'] for d in p.fb_sel_log]
    same_sel = sel_live == off['sel_log']
    key = lambda d: (d['k'], tuple(d['roi']), d['text'], None if d['c'] is None else tuple(d['c']))
    fl_off = sorted(key(d) for d in off['fb_log'])
    fl_live = sorted(key(d) for d in p.fb_obs)
    same_obs = fl_off == fl_live
    st = p.fb_stats
    L = [f'# E14 14d: nd.py fb={mode}{"·fbc=1" if fbc else ""} (실시간 구조) 대 14c 오프라인 {arm}', '',
         f'`--nd {sp}` 를 한 스레드(워커 역할)로 영상 전체에 호출했다(`set_frame(k)`, `set_motion` = 오프라인 누적 이동량). rsplit=2 라 고른 순서의 홀수 번째는 보조 스레드가 읽는다(실시간과 같은 구조). 시간은 재지 않았다.',
         f'- nd.py sha256 `{sha(HERE / "nd.py")}`, 오프라인 원본 `results/e14/offline/{arm}.json`(그때 nd.py sha256 `{off.get("nd_sha256", "?")[:16]}…`)', '',
         '| 항목 | 같은가 | 라이브 | 오프라인 |', '|---|---|---|---|',
         f'| 고른 ROI 목록(프레임, 박스, 순서) | {"O" if same_sel else "**X**"} | {len(sel_live)}줄 | {len(off["sel_log"])}줄 |',
         f'| 대체 해독 원 출력(프레임, ROI, 텍스트, 중심) = fb_obs 대 fb_log | {"O" if same_obs else "**X**"} | {len(fl_live)} | {len(fl_off)} |']
    ok = same_sel and same_obs
    if not fbc:
        same_texts = sorted(texts) == off['texts']
        same_first = first == {t: v for t, v in off['first_frame'].items()}
        same_by = dict(bytext) == off['frames_by_text']
        L += [f'| 읽힌 코드 집합(합친 출력) | {"O" if same_texts else "**X**"} | {len(texts)} | {len(off["texts"])} |', f'| 코드별 첫 프레임 | {"O" if same_first else "**X**"} | | |',
              f'| 코드별 읽힌 프레임 수 | {"O" if same_by else "**X**"} | | |']
        ok = ok and same_texts and same_first and same_by
    else:
        norm_ok = sorted(texts) == off['normal_texts']
        union_ok = sorted(texts | {d['text'] for d in raw}) == off['texts']
        raw_ok = sorted((d['k'], tuple(d['roi']), d['text'], None if d['c'] is None else tuple(d['c'])) for d in raw) == fl_live
        # 같은 원 출력을 실시간 ·c 거르기(정확한 움직임)에 프레임 순서로 넣어 14c ·c 와 대조
        res = json.loads((OUT / f'offline/{arm}.json').read_text(encoding='utf-8'))
        cc = R14.make_c(res, PX, PY)
        lc = CF.LiveConsensus(lambda k: (float(PX[k]), float(PY[k]), False))
        by = collections.defaultdict(list)
        for d in raw:
            by[d['k']].append(d)
        kept = []
        for k in sorted(by):
            kept.extend(lc.add(by[k]))
        kk = lambda d: (d['k'], tuple(d['roi']), d['text'], None if d['c'] is None else tuple(d['c']))
        c_ok = sorted(map(kk, kept)) == sorted(kk(d) for d in cc['fb_log'])
        books_ok = sorted(set(texts) | {d['text'] for d in kept}) == cc['texts']
        L += [f'| 정상 경로 출력 문자열(합치지 않은 p(f) 출력) = 오프라인 normal_texts | {"O" if norm_ok else "**X**"} | {len(texts)} | {len(off["normal_texts"])} |',
              f'| 정상 경로 ∪ take_fb() 문자열 = 오프라인 texts(합친 출력) | {"O" if union_ok else "**X**"} | {len(texts | {d["text"] for d in raw})} | {len(off["texts"])} |',
              f'| take_fb() 원 출력 = fb_obs | {"O" if raw_ok else "**X**"} | {len(raw)} | {len(fl_live)} |',
              f'| 거르기(프레임 순서, 정확한 움직임) 확정 관측 = 14c ·c | {"O" if c_ok else "**X**"} | {len(kept)} | {len(cc["fb_log"])} |',
              f'| 정상 경로 ∪ 확정 문자열 = 14c ·c 안 texts(책 {recall.score(cc["texts"])["tp"]}권) | {"O" if books_ok else "**X**"} | {len(set(texts) | {d["text"] for d in kept})} | {len(cc["texts"])} |']
        ok = ok and norm_ok and union_ok and raw_ok and c_ok and books_ok
    L += [f'| 실패 ROI/프레임, 시도/프레임 | - | {st["fail_roi"] / E.NFR:.2f}, {st["tries"] / E.NFR:.2f} | {off["fail_roi_per_frame"]:.2f}, {off["try_per_frame"]:.2f} |', '']
    if not same_obs:
        a, b = set(fl_off), set(fl_live)
        L += ['오프라인에만 있는 출력(앞 5):', '', f'`{sorted(a - b, key=str)[:5]}`', '', '라이브에만 있는 출력(앞 5):', '', f'`{sorted(b - a, key=str)[:5]}`', '']
    if not same_sel:
        i = next((i for i, (x, y) in enumerate(zip(sel_live, off['sel_log'])) if x != y), None)
        L += [f'고른 ROI 가 처음 달라진 줄 {i}: 라이브 {sel_live[i] if i is not None and i < len(sel_live) else None}, 오프라인 {off["sel_log"][i] if i is not None and i < len(off["sel_log"]) else None}', '']
    L += [f'**{arm}{" fbc" if fbc else ""}: ' + ('통과 (같은 선택·같은 출력)' if ok else '미통과') + '**']
    LIVE.mkdir(parents=True, exist_ok=True)
    (LIVE / f'check_{arm}{"_fbc" if fbc else ""}.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    if not ok:
        sys.exit(6)


def cmd_filter():
    arm = 'T3randf_4'
    res = json.loads((OUT / f'offline/{arm}.json').read_text(encoding='utf-8'))
    PX, PY = e13_motion.load()
    cc = R14.make_c(res, PX, PY)
    kk = lambda d: (d['k'], tuple(d['roi']), d['text'], None if d['c'] is None else tuple(d['c']))
    want = collections.Counter(kk(d) for d in cc['fb_log'])
    by = collections.defaultdict(list)
    for d in res['fb_log']:
        by[d['k']].append(dict(d, fmt='Code 128'))
    frames = sorted(by)
    rng = np.random.default_rng(20261219)
    orders = [('프레임 순서', frames)]
    for i in range(1, 6):
        key = [f + int(rng.integers(-3, 4)) for f in frames]       # 프레임 f 의 도착 자리 = f + (-3..3): 워커 3개의 완료 순서 뒤집힘을 흉내
        orders.append((f'뒤섞기 {i} (시드 20261219)', [f for _, f in sorted(zip(key, frames))]))
    want_books = recall.score(cc['texts'])['tp']
    L = ['# E14 14d: 실시간 ·c 거르기 확인 (측정 아님)', '',
         f'입력: 14c `results/e14/offline/{arm}.json` 의 대체 해독 원 출력 {len(res["fb_log"])}건({len(frames)}개 프레임), 움직임 `results/e13/motion_full.npz`(예측 없음). 비교 대상: 14c ·c(`e14_report.make_c`) 확정 관측 {sum(want.values())}건, 책 {want_books}권.',
         f'- 거르기 코드 `exp/e14_cfilter.py` sha256 `{sha(HERE / "e14_cfilter.py")}`', '',
         '| 도착 순서 | 확정 관측 | 14c ·c 와 관측 단위로 같은가 | 정상 경로 ∪ 확정 문자열 = 14c ·c texts | 책 수 | 합의 못 한 관측(위치 있음/없음) | 짝 비교 횟수 |', '|---|---|---|---|---|---|---|']
    ok = True
    for name, order in orders:
        lc = CF.LiveConsensus(lambda k: (float(PX[k]), float(PY[k]), False))
        got = []
        for f in order:
            got.extend(lc.add(by[f]))
        same = collections.Counter(kk(d) for d in got) == want
        texts = sorted(set(res['normal_texts']) | {d['text'] for d in got})
        t_same = texts == cc['texts']
        nb = recall.score(texts)['tp']
        pp, pn = lc.pending()
        good = same and t_same and nb == want_books == 291 and pp + pn == len(res['fb_log']) - len(got)
        ok &= good
        L.append(f'| {name} | {len(got)} | {"O" if same else "**X**"} | {"O" if t_same else "**X**"} | {nb} | {pp} / {pn} | {lc.pairs_checked} |')
    L += ['', f'**거르기 확인: ' + ('통과 (모든 도착 순서에서 14c ·c 와 관측 단위로 같고 영상 끝의 미합의 관측은 버려졌다)' if ok else '미통과: 측정하지 않고 멈추고 보고한다') + '**']
    LIVE.mkdir(parents=True, exist_ok=True)
    (LIVE / 'check_filter.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    if not ok:
        sys.exit(6)


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'ident':
        cmd_ident()
    elif c == 'fb':
        cmd_fb(sys.argv[2], len(sys.argv) > 3 and sys.argv[3] == 'fbc')
    elif c == 'filter':
        cmd_filter()
    else:
        raise SystemExit(__doc__)
