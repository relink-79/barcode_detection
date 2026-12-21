#!/usr/bin/env python3
"""E13 계획서 10-4절 보충(1): E12 D2 위치 확인. D2(zxing 먼저, 못 읽은 ROI 에만 Dynamsoft)를 같은 설정으로 한 번 더 돌려 Dynamsoft 가 읽은 위치와 ROI 를 기록한다.
시간 값은 쓰지 않는다.

  run      (venv-dbr, 환경변수 DYNAMSOFT_LICENSE_KEY 필요) D2 재실행 + 출력 기록 -> results/e12/d2_loc_records.json. 문자열 집합과 문자열별 프레임 수가 results/e12/offline/D2.json 과
           같은지 확인한다(다르면 종료 코드 6 으로 멈춘다, 분석하지 않는다)
  analyze  (venv-lab) 13a-2(d) 위치 규칙으로 Dynamsoft 가 읽은 출력마다 맞음/다름/확인 불가를 센다 -> results/e12/location_check.md

키는 코드·로그·결과 어디에도 쓰지 않는다(환경변수로만 받는다).
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

SPEC = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;dsc=0'
VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
REC = ROOT / 'results/e12/d2_loc_records.json'


def cmd_run(a):
    import cv2
    import dec_alt

    class Loc(dec_alt.AltPipeline):
        def __init__(self, *aa, **kk):
            super().__init__(*aa, **kk)
            self.cur = None

        def _decode_region(self, item):
            before = self.reader.calls
            res = super()._decode_region(item)
            if self._kind == 1 and self.reader.calls > before and self.cur is not None:
                g0, orient, chains, ox, oy = item
                self.cur.append(dict(roi=[int(ox), int(oy), int(ox + g0.shape[1]), int(oy + g0.shape[0])], calls=self.reader.calls - before,
                                     outs=[[t, None if c is None else [round(float(c[0]), 1), round(float(c[1]), 1)]] for (f, t), c in res.items()]))
            return res

    reader = dec_alt.DynamsoftReader()
    pipe = Loc(SPEC, 1920, 1080, reader, 'fallback')
    cap = cv2.VideoCapture(VIDEO)
    ok, f0 = cap.read()
    assert ok
    for _ in range(3):  # E12 와 같은 워밍업(결과는 버린다)
        pipe(f0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frames_by_text, recs, t0 = Counter(), [], time.time()
    for k in range(4337):
        ok, f = cap.read()
        assert ok, k
        pipe.cur = []
        out = pipe(f)
        for tx in {c['text'] for c in out}:
            frames_by_text[tx] += 1
        recs.append(dict(k=k, dyn=pipe.cur))
        if k % 500 == 0:
            print(f'  k={k} {time.time() - t0:.0f}s', flush=True)
    d2 = json.loads((ROOT / 'results/e12/offline/D2.json').read_text(encoding='utf-8'))
    same_set = set(frames_by_text) == set(d2['texts'])
    same_cnt = dict(frames_by_text) == d2['frames_by_text']
    diff = {t: (frames_by_text.get(t, 0), d2['frames_by_text'].get(t, 0)) for t in set(frames_by_text) | set(d2['frames_by_text'])
            if frames_by_text.get(t, 0) != d2['frames_by_text'].get(t, 0)}
    REC.write_text(json.dumps(dict(recs=recs, frames_by_text=dict(frames_by_text), same_set=same_set, same_counts=same_cnt, diff=diff, dyn_calls=reader.calls,
                                   settings=reader.settings, sdk=reader.version), ensure_ascii=False), encoding='utf-8')
    print(f'D2 재실행 끝 {time.time() - t0:.0f}s | 문자열 집합 같음 {same_set} ({len(frames_by_text)}개 vs {len(d2["texts"])}개) | 문자열별 프레임 수 같음 {same_cnt} | 다른 문자열 {len(diff)}개 {dict(list(diff.items())[:10])}')
    sys.exit(0 if (same_set and same_cnt) else 6)


def cmd_analyze(a):
    import roi_sets as R
    d = json.loads(REC.read_text(encoding='utf-8'))
    if not (d['same_set'] and d['same_counts']):
        print('재실행 결과가 D2.json 과 다르다: 분석하지 않는다. 계획 세션에 알린다.')
        sys.exit(6)
    fr = R.load_cache()
    tracks = R.load_tracks()
    li = R.LocIndex(tracks, fr)
    gt = json.loads((HERE / 'gt_books.json').read_text(encoding='utf-8'))
    G, O = set(gt['gt']), set(gt['catalog_other'])
    UNREG = {'0630666', '0727331', '0810276', '0810281', '0810284', '0810285'}

    def kind(t):
        return '정답책' if t in G else '다른 서가·목록 안' if t in O else '서가 라벨' if R.SHELF.fullmatch(t) else '등록 안 된 실제 책(6권)' if t in UNREG else '목록 밖 문자열'

    rows = []  # (k, text, roi, verdict, tid)
    for r in d['recs']:
        for e in r['dyn']:
            for t, c in e['outs']:
                if c is None:
                    rows.append((r['k'], t, e['roi'], '확인 불가(위치 없음)', None))
                    continue
                v, tid = li.place(r['k'], c, t)
                rows.append((r['k'], t, e['roi'], v, tid))
    V = ['맞음', '다름', '확인 불가(없음)', '확인 불가(복수)', '확인 불가(충돌)', '확인 불가(라벨 없음)', '확인 불가(위치 없음)']
    tot = Counter(v for _, _, _, v, _ in rows)
    bykind = defaultdict(Counter)
    for k, t, roi, v, tid in rows:
        bykind[kind(t)][v] += 1
    # 참조: R0(zxing)의 ROI 출력에 같은 규칙을 적용(라벨 잡음 기준선). nd9_rois.jsonl 의 ROI 읽기 중심점
    base = Counter()
    for ln in open(R.OUT / 'nd9_rois.jsonl', encoding='utf-8'):
        e = json.loads(ln)
        for r in e['rois']:
            for t, cx, cy in r[6]:
                if cx is None:
                    base['확인 불가(위치 없음)'] += 1
                else:
                    base[li.place(e['k'], (cx, cy), t)[0]] += 1
    L = ['# E12 D2 위치 확인 (E13 계획서 10-4절 보충 1, 시간 값은 쓰지 않음)', '',
         '- D2(zxing 먼저, 못 읽은 ROI 에만 Dynamsoft)를 E12 와 같은 설정(한 스레드, Dynamsoft 한 스레드 설정, 키는 환경변수)으로 다시 돌려 Dynamsoft 가 읽은 **출력(프레임, ROI, 문자열)**마다 13a-2(d) 위치 규칙을 적용했다.',
         f'- 재실행이 E12 D2 와 **같은지**: 문자열 집합 {"같음" if d["same_set"] else "다름"} ({len(d["frames_by_text"])}개), 문자열별 프레임 수 {"모두 같음" if d["same_counts"] else "다름"}. Dynamsoft 호출 {d["dyn_calls"]}회(워밍업 포함).',
         f'- 위치 규칙: 출력 위치 = 읽힌 바코드 구간의 중심(Dynamsoft 사각형 중심, 프레임 좌표). 점이 프레임 f 에서 트랙 라벨 박스 안(없으면 앞뒤 3프레임 이내 박스를 dx·dy 로 옮김)이면 그 트랙에 속한다. 약한 라벨은 평가에만 썼다.',
         '- "확인 불가(라벨 없음)" = 점이 속한 트랙에 약한 라벨이 없다(E0 의 zxing 7변형이 그 트랙에서 7자리/서가 문자열을 못 읽음). 계획서의 세 가지(없음·복수·충돌) 밖의 칸이라 따로 적는다.', '',
         f'## 1. Dynamsoft 가 읽은 출력 {len(rows)}개의 판정 (D2 안에서 zxing 이 못 읽은 ROI 에서 나온 것만)', '', '| 판정 | 출력 수 |', '|---|---|'] + [f'| {v} | {tot.get(v, 0)} |' for v in V]
    L += ['', '### 문자열 종류별', '', '| 종류 | ' + ' | '.join(V) + ' | 합계 |', '|---|' + '---|' * (len(V) + 1)]
    for kd in ['정답책', '다른 서가·목록 안', '서가 라벨', '등록 안 된 실제 책(6권)', '목록 밖 문자열']:
        c = bykind.get(kd, Counter())
        L.append(f'| {kd} | ' + ' | '.join(str(c.get(v, 0)) for v in V) + f' | {sum(c.values())} |')
    L += ['', '### 기준선: E12 R0(zxing)의 ROI 출력에 같은 규칙을 적용', '', '| 판정 | 출력 수 |', '|---|---|'] + [f'| {v} | {base.get(v, 0)} |' for v in V]
    # 목표 책 별 행 (C1 4권 + 목표 10권)
    L += ['', '## 2. 목표 10권과 C1 4권: 이 책을 읽은 출력별 판정과 ROI 가 책을 덮는지', '',
          '"덮음" = 그 책 라벨 박스의 중심이 출력을 낸 ROI 안에 있다(13a-2(d)). "맞음/다름" 은 위 위치 규칙이고, 약한 라벨이 그 책 자신인 트랙에 속해 맞으면 맞음이다.', '',
          '| 구분 | 책 | Dynamsoft 가 읽은 출력 수(프레임) | 맞음 | 다름 | 확인 불가 | ROI 가 덮음 | ROI 가 안 덮음 | Dynamsoft 가 위치 맞게 읽은 프레임 수 |', '|---|---|---|---|---|---|---|---|---|']
    for grp, bks in (('C1', R.C1), ('목표 10권', R.TARGET10)):
        for b in bks:
            rs = [(k, roi, v) for k, t, roi, v, tid in rows if t == b]
            cv = sum(1 for k, roi, v in rs if li.covers(k, roi, b))
            L.append(f'| {grp} | {b} | {len(rs)}({len({k for k, _, _ in rs})}) | {sum(1 for _, _, v in rs if v == "맞음")} | {sum(1 for _, _, v in rs if v == "다름")} | '
                     f'{sum(1 for _, _, v in rs if v.startswith("확인 불가"))} | {cv} | {len(rs) - cv} | {len({k for k, _, v in rs if v == "맞음"})} |')
    c1_cov = {b: sum(1 for k, t, roi, v, tid in rows if t == b and li.covers(k, roi, b)) for b in R.C1}
    L += ['', f'- C1 4권 중 "책을 덮는 ROI 가 Dynamsoft 읽기를 냄"이 1회 이상인 책: {sum(1 for v in c1_cov.values() if v > 0)}권 {c1_cov}',
          '- 이 칸이 1 이상이면 E10 의 C1 분류("위치(ROI 없음)")가 틀렸다고 E13 보고서에 적는다(계획서 10-4절).', '']
    # 다름 출력: 문자열별 프레임 수(눈 확인 대상)
    dif = defaultdict(set)
    for k, t, roi, v, tid in rows:
        if v == '다름':
            dif[t].add(k)
    L += ['## 3. "다름" 출력의 문자열별 프레임 (13d 에서 눈으로 볼 대상; 여기서는 세기만 한다)', '', '| 문자열 | 종류 | 프레임 수 | 프레임(앞 8개) |', '|---|---|---|---|']
    for t, ks in sorted(dif.items(), key=lambda x: -len(x[1])):
        L.append(f'| {t} | {kind(t)} | {len(ks)} | {sorted(ks)[:8]} |')
    out = R.OUT.parent / 'e12' / 'location_check.md'
    out.write_text('\n'.join(L) + '\n', encoding='utf-8')
    (R.OUT.parent / 'e12' / 'location_check.json').write_text(json.dumps([[k, t, roi, v, tid] for k, t, roi, v, tid in rows], ensure_ascii=False), encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'analyze'])
    a = ap.parse_args()
    {'run': cmd_run, 'analyze': cmd_analyze}[a.cmd](a)
