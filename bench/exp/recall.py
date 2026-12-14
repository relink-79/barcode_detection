#!/usr/bin/env python3
"""목록(4층 책 리스트.xlsx) 대비 Book Recall / Precision / 오해독 + 처리 지표를 실행 결과에서 계산한다.

정답: gt_books.json — 영상에서 서가 라벨이 읽힌 12개 서가에 속한 카탈로그 책 301권.
  (기존 TensorRT FP16 30fps 실행이 283/301 = 94.0% 인 것과 같은 기준)
분류: 읽은 값 중 서가 라벨(4F-1-A-1-f 형태)은 제외하고
  정답 책        = 정답 301권에 포함 → Recall 분자
  다른 서가 책   = 카탈로그엔 있으나 정답 밖 (목록 불일치)
  오해독 후보    = 카탈로그에 없는 값 (예: 021260{ 처럼 한 글자 깨진 값)
  Precision = 정답 책 / (정답 책 + 다른 서가 책 + 오해독 후보)   ※ 고유 값 기준
  책당 에너지 = energy_j / 정답 책 수

사용: recall.py <실행 폴더 또는 codes.json> ...
  폴더 안에 rep*/codes.json 이 있으면 반복 평균±표준편차, 폴더 자체에 codes.json 이 있으면 1회로 취급.
  예) recall.py results/exp/direct_tile2 results/exp/trt_fp16 results/exp/baseline
모듈로: from recall import score; score(texts) → dict
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).parent
_GT = json.load(open(HERE / 'gt_books.json', encoding='utf-8'))
GT, OTHER = set(_GT['gt']), set(_GT['catalog_other'])
SHELF = re.compile(r'[0-9]+F(?:-[A-Z0-9]+){2,}', re.ASCII | re.I)


def score(texts):
    """읽은 값들(문자열 목록) → Recall/Precision/오해독 집계."""
    vals = {str(t).strip() for t in texts if str(t).strip()}
    vals = {v for v in vals if not SHELF.fullmatch(v)}  # 서가 라벨은 책이 아니므로 제외
    tp, other = vals & GT, vals & OTHER
    false = vals - GT - OTHER
    n = len(tp) + len(other) + len(false)
    return dict(tp=len(tp), other=len(other), false=len(false), recall=len(tp) / len(GT),
                precision=len(tp) / n if n else float('nan'), missed=sorted(GT - tp))


def run_files(path):
    p = Path(path)
    if p.is_file():
        return [p]
    reps = sorted(p.glob('rep*/codes.json'))
    return reps or ([p / 'codes.json'] if (p / 'codes.json').exists() else [])


def evaluate(path):
    """실행 폴더 하나 → 반복별 점수 목록 (summary.json 이 옆에 있으면 속도·전력·메모리도 함께)."""
    out = []
    for f in run_files(path):
        s = score(i.get('text', '') for i in json.load(open(f)) if isinstance(i, dict))
        sj = f.parent / 'summary.json'
        if sj.exists():
            m = json.load(open(sj))
            s.update(fps=m.get('proc_fps'), p50=m.get('lag_p50_ms'), p95=m.get('lag_p95_ms'), watt=m.get('power_mean_w'),
                     ram=m.get('ram_peak_mb'), j=(m['energy_j'] / s['tp']) if m.get('energy_j') and s['tp'] else None)
        out.append(s)
    return out


def main(paths):
    ms = lambda v, f='{:.1f}': (f.format(st.mean(v)) + ('±' + f.format(st.stdev(v)) if len(v) > 1 else '')) if v else '-'
    col = lambda reps, k: [r[k] for r in reps if r.get(k) is not None]
    print(f'{"설정":24s}{"반복":>3} {"Recall%":>11} {"정답책":>6} {"타서가":>5} {"오해독":>5} {"Prec%":>6} | {"FPS":>9} {"P50ms":>6} {"P95ms":>6} {"평균W":>6} {"RAM MB":>7} {"J/책":>6}')
    for path in paths:
        reps = evaluate(path)
        if not reps:
            print(f'{Path(path).name:24s} (codes.json 없음)')
            continue
        print(f'{Path(path).name[:24]:24s}{len(reps):>3} {ms([r["recall"] * 100 for r in reps]):>11} {ms(col(reps, "tp"), "{:.0f}"):>6} '
              f'{ms(col(reps, "other"), "{:.0f}"):>5} {ms(col(reps, "false"), "{:.0f}"):>5} {ms([r["precision"] * 100 for r in reps], "{:.0f}"):>6} | '
              f'{ms(col(reps, "fps")):>9} {ms(col(reps, "p50"), "{:.0f}"):>6} {ms(col(reps, "p95"), "{:.0f}"):>6} {ms(col(reps, "watt")):>6} '
              f'{ms(col(reps, "ram"), "{:.0f}"):>7} {ms(col(reps, "j")):>6}')


if __name__ == '__main__':
    main(sys.argv[1:] or sys.exit(__doc__))
