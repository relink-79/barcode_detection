# E15e 비동기 k=2 실시간 판정

- C: **A** (qualified configuration; minimum location books, then mean base P95, then R). R 적합=False, A 적합=True.
- 기본 P95 개선: **미입증**, 네 쌍 평균 A−R -14.61 ms.
- 15d 참고 회차는 비교에서 제외했다. P95/FPS는 기존 `job_done`/`t_end` 기준이고, fallback 지연은 실제 병합 시각 기준이다.

| 회차 | P95 ms | FPS | 위치/목록 책 | 요청 P95 ms | 최종 프레임 P95 ms | CPU s/영상 s | 기본 | 요청 | 출력·위치·안전 | motion | 적합 |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| e15e_r1 | 81.83 | 29.99 | 283/289 | — | 81.95 | 3.452 | False | False | False | True | False |
| e15e_r2 | 83.64 | 29.99 | 283/289 | — | 83.68 | 3.445 | False | True | True | True | False |
| e15e_r3 | 79.08 | 29.99 | 283/289 | — | 79.13 | 3.456 | True | True | True | True | True |
| e15e_r4 | 81.61 | 29.99 | 283/289 | — | 81.75 | 3.460 | False | True | True | True | False |
| e15e_a1 | 66.86 | 29.99 | 283/289 | 100.62213881319622 | 100.83 | 3.454 | True | True | True | True | True |
| e15e_a2 | 68.17 | 30.00 | 283/289 | 100.88916226522997 | 101.54 | 3.454 | True | True | True | True | True |
| e15e_a3 | 66.23 | 30.00 | 283/289 | 100.5488424008945 | 100.99 | 3.457 | True | True | True | True | True |
| e15e_a4 | 66.44 | 30.00 | 283/289 | 100.47212018689606 | 100.94 | 3.470 | True | True | True | True | True |

## 쌍별 P95 차이

| 쌍 | A−R ms | 완전 비교 |
|---|---:|---|
| 1 | -14.96 | False |
| 2 | -15.47 | True |
| 3 | -12.85 | True |
| 4 | -15.17 | True |

## 검토 파일

- `precheck.json`: direct k=2와 기존 저장 결과의 결정적 병합 확인.
- 각 실행의 `fb_async.jsonl`/`fb_merge.jsonl`: worker 완료·실제 병합·기본 기록·최종 완료 단조 시각.

## 실행부 SHA-256

- `/home/jetson/cho/bench/exp/nd.py`: `d4bd39fca22bc7623ae978b0074d1a4cf967290e8da52f63da8b2995c9189672`
- `/home/jetson/cho/bench/exp/expbench.py`: `ccc98ae4e19be0fc531014f0ce4e7b14f63c08e6ada6aefa95735b7f8647bd66`
- `/home/jetson/cho/bench/exp/e15e_async_k2.py`: `fa843b6747af43176683b580710d52d6ff1bed2b8a2849f14bd87c637f0a3f3b`
- `/home/jetson/cho/bench/exp/e15e_async_k2_report.py`: `e8ee2a432a9dd50e23d4615b0fef744ba4ea0d158e34df218c37f648ef185009`
