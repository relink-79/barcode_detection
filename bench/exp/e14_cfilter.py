#!/usr/bin/env python3
"""E14 14d 실시간 ·c 거르기 (계획서 plans/E14_technique_bench_20261217.md 8-14·8-15절 14d 지시 3·4·5번).
14c 오프라인 ·c(exp/e14_report.py consensus_keep)와 같은 합의 규칙을 도착 순서와 무관하게 실시간으로 건다.
  규칙: 같은 문자열, 서로 다른 프레임, |Δ프레임| <= 15, 세계 좌표(화면 중심 - 누적 이동량) 거리 <= 25 px. 위치(c)가 없는 출력은 합의에 못 낀다.
  두 관측이 합의하면 두 관측을 모두 원래 프레임·위치로 내보낸다(먼저 온 쪽은 소급해서). 영상이 끝날 때까지 합의 못 한 관측은 내보내지 않는다.
  도착 순서와 무관한 이유: "합의 = 짝이 있다"는 대칭 관계라 짝 두 관측 중 늦게 도착한 쪽이 올 때 그 쌍을 확인하면 모든 쌍이 한 번씩 확인된다(오프라인은 모든 쌍을 한꺼번에 본다).
  움직임은 호출자가 준 함수 motion(k) -> (누적 x, 누적 y, 예측했는가)를 그 순간(쌍을 확인할 때) 부른다. 예측값을 쓴 쌍은 따로 센다(pred_pairs).
시간: add() 는 호출마다 걸린 시간(ms)을 add_ms 에 적는다(락 대기 포함). 합의 대기는 호출자가 확정 시각과 프레임 캡처 시각으로 계산한다.
"""
import threading
import time

import numpy as np

WIN = 15
DIST = 25.0


class LiveConsensus:
    def __init__(self, motion, win=WIN, dist=DIST):
        self.motion = motion
        self.win, self.dist = win, dist
        self.by = {}                 # 문자열 -> [항목]  항목 = dict(e=원 관측, kept=bool, id=번호)
        self.lock = threading.Lock()
        self.n_in = self.n_nopos = self.n_out = 0
        self.pred_pairs = 0          # 확정에 쓴 쌍 중 한쪽이라도 움직임을 예측값으로 쓴 횟수(쌍 비교 횟수 기준, 통과한 쌍만)
        self.pairs_checked = 0
        self.add_ms = []             # 호출마다(관측이 있는 호출만) 걸린 시간

    def add(self, entries):
        """entries = 한 프레임 작업이 낸 원 관측 [dict(k, roi, fmt, text, c, ...)]. 이번 호출로 새로 확정된 관측 목록을 돌려준다(이번 호출의 관측 + 소급되는 먼저 온 관측, 확정 순서)."""
        if not entries:
            return []
        t0 = time.perf_counter()
        out = []
        with self.lock:
            for e in entries:
                self.n_in += 1
                it = dict(e=e, kept=False, id=self.n_in)
                if e.get('c') is None:
                    self.n_nopos += 1
                    self.by.setdefault(e['text'], []).append(it)
                    continue
                lst = self.by.setdefault(e['text'], [])
                k = int(e['k'])
                x, y, pr = self.motion(k)
                wx, wy = e['c'][0] - float(x), e['c'][1] - float(y)
                for o in lst:
                    oe = o['e']
                    if oe.get('c') is None:
                        continue
                    ok_ = int(oe['k'])
                    if ok_ == k or abs(ok_ - k) > self.win:
                        continue
                    ox, oy, opr = self.motion(ok_)
                    self.pairs_checked += 1
                    if float(np.hypot(wx - (oe['c'][0] - float(ox)), wy - (oe['c'][1] - float(oy)))) <= self.dist:
                        if pr or opr:
                            self.pred_pairs += 1
                        if not o['kept']:
                            o['kept'] = True
                            out.append(o)
                        if not it['kept']:
                            it['kept'] = True
                            out.append(it)
                lst.append(it)
            self.n_out += len(out)
        self.add_ms.append((time.perf_counter() - t0) * 1000)
        return [o['e'] for o in out]

    def pending(self):
        """영상이 끝났을 때 합의 못 한 관측 수(위치 있는 것 / 위치 없는 것)"""
        with self.lock:
            p = [o for lst in self.by.values() for o in lst if not o['kept']]
        return sum(1 for o in p if o['e'].get('c') is not None), sum(1 for o in p if o['e'].get('c') is None)
