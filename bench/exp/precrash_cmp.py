#!/usr/bin/env python3
"""E13 13d: 12-17 재부팅 뒤 다시 돈 안(R0, Z1 ...)이 꺼지기 전(offline_precrash/) 안과 같은 출력을 냈는지 비교한다. 문자열 집합, 문자열별 프레임 수, 정답·놓친 책, 라벨, 실패 ROI·시도 수, 대체 출력(프레임, ROI, 문자열, 중심, 비용 차). 시간은 참고로만 적는다.
사용: python3 precrash_cmp.py R0 Z1 ..."""
import json
import sys
from pathlib import Path

OUT = Path('/home/jetson/cho/bench/results/e13')


def compare(arm):
    a = json.loads((OUT / 'offline_precrash' / f'{arm}.json').read_text())
    b = json.loads((OUT / 'offline' / f'{arm}.json').read_text())
    chk = {
        '문자열 집합': set(a['texts']) == set(b['texts']),
        '문자열별 프레임 수': a['frames_by_text'] == b['frames_by_text'],
        '정답 책 수·놓친 책': a['tp'] == b['tp'] and sorted(a['missed']) == sorted(b['missed']),
        '목록 밖 수·라벨': a['false'] == b['false'] and a['labels'] == b['labels'],
        '첫 프레임': a['first_frame'] == b['first_frame'],
        '실패 ROI·시도 수': abs(a['fail_roi_per_frame'] - b['fail_roi_per_frame']) < 1e-12 and abs(a['try_per_frame'] - b['try_per_frame']) < 1e-12 and a['accepted'] == b['accepted'],
        '대체 출력 목록(프레임, ROI, 문자열, 중심, 비용 차)': a['fb_log'] == b['fb_log'],
    }
    return all(chk.values()), chk, a, b


if __name__ == '__main__':
    bad = 0
    for arm in sys.argv[1:]:
        ok, chk, a, b = compare(arm)
        bad += (not ok)
        print(f'{arm}: ' + ('전부 같음' if ok else '**다름**'), '| dec 평균 전 %.2f 후 %.2f ms, P95 전 %.1f 후 %.1f' % (a['dec_mean'], b['dec_mean'], a['dec_p95'], b['dec_p95']), '| 대체 출력', len(b['fb_log']))
        for k, v in chk.items():
            if not v:
                print('   다른 항목:', k)
    sys.exit(1 if bad else 0)
