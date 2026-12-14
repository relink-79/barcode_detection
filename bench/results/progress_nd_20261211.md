# 진행 기록: 엔진 비교 + non-DNN 바코드 해독 실험 (nd1~nd7)

기록 시각: 2026-12-11 03:00 KST (최종 갱신; nd1~nd8 측정 완료, nd9·재측정은 run_queue9.sh 대기 중)  |  보드: Jetson Orin 7.4GB(통합 메모리, 스왑 없음)  |  영상: camera-20261126-204150-617198.avi (4337프레임, 30fps 실시간 투입)

## 0. 기준과 목표

- **Book Recall = 목록 대비.** 정답 = 서가 12개 라벨에 해당하는 목록 도서 301권(`exp/gt_books.json`). 해독한 7자리 등록번호를 정답책 / 타서가 책 / 목록에 없는 코드(오해독)로 나눔. 정밀도 = 정답 / (정답+타서가+오해독).
- **목표:** Recall ≥ 94%, ≥ 25 FPS, P95 ≤ 100ms, 평균 전력 ≤ 8W. 계획서가 제외한 것: 회전 탐색 끄기, 추적 ID 중복 제거.
- 모든 설정은 3회 반복(평균±표준편차). 비교 기준(3회): TensorRT FP16 YOLO(yolom 960) 94.1% / 13.9fps / P95 314ms / 12.6W.
- **주의:** 설정 선택과 평가에 같은 영상을 썼다(과적합 가능). 최종 보고서에 명시할 것.

## 1. 현재 상태 (자동 대기열)

| 대기열 | 내용 | 상태 |
|---|---|---|
| run_queue.sh | 엔진 재측정 + nd1~nd5(46개×3회) + hw_micro | **완료** (21:38) |
| run_queue2.sh | ET-CUDA 재시도 (autotune 켬) | 완료: 4회 모두 OOM 종료(아래 3-③) |
| run_queue3.sh | nd6 조합 15개×3회 | **완료** (23:46) |
| run_queue5.sh | nd7 조합 12개×3회 | **완료** (01:15). 단, 마지막 2개는 다른 세션 작업과 겹쳐 오염 → 재측정(아래) |
| run_queue8.sh | (01:19~02:51) nd7 재측정(실패: 아래) → **nd8 혼합 8개×3회**(완료) → queue4 → queue6 | **완료** |
| run_queue4.sh | RT-DETR TensorRT `trtexec` 960 | 실패: KTM assertion 으로 빈 엔진(0MB). 이 스크립트는 빈 엔진을 '성공'으로 처리해 640 을 시도하지 않았다(3-①) |
| run_queue6.sh | ET-CUDA 마지막 시도 (컴파일 병렬 1, 상한 6.2GB) | 4개 모두 OOM 종료 → **이 보드에서 변환 불가로 결론** |
| run_queue7.sh | queue8 의 초안 | 중단했다고 생각했으나 01:20~01:27 에 실제로 돌아 queue8 의 nd7 재측정과 겹침(이중 오염) |
| **run_queue9.sh** | (02:55 시작, 다른 세션의 `run_queue_slot.sh` 가 끝날 때까지 대기) ① 분리한 설정 채우기(nd8 row2 1회·rm10 2회, nd7 2개 3회씩) → ② **nd9 5개×3회** → ③ 요약 B2/B3/B4 재생성 → ④ RT-DETR TensorRT 재시도(960/O3→640/O1→640/O3, 엔진 크기 검사) | **대기 중** |

**02:52 부터 다른 세션(SlotMap)의 `run_queue_slot.sh` 가 같은 보드에서 실시간 30fps 측정을 한다**(대기열 8 이 끝나길 기다렸다가 시작). 겹치면 서로 오염되므로 queue9 는 그것이 끝날 때까지 기다린다.

**01:02~01:17 다른 세션의 `exp/dump_cache.py`(YOLO 캐시 덤프)가 같은 보드에서 돌았다.** nd7 의 `nd7_row2_rawup2_w3`, `nd7_tile_rawup2_c128_w4` 측정이 겹쳐 오염됨(RAM 3.1→4.4GB, 전력 ~7.6→9.4~10.3W, 전력 표준편차 ±0.5~1.8) → 이 둘의 값(90.4% / 93.0%)은 신뢰하지 말 것. 원자료는 `results/exp_contaminated/` 로 옮기고 재측정 중. 그 작업의 프로세스는 건드리지 않았고, 그와 겹칠 뻔한 `trtexec` 빌드는 내 쪽에서 중단했다. 같은 보드에서 측정이 돌 때는 다른 세션의 무거운 작업을 피해 주세요.

실행 중에는 위 스크립트 파일을 수정하지 말 것(bash 가 실행 중 읽음). 측정 중에는 보드에서 다른 작업 금지(타이밍·메모리 오염).

## 2. 결과

### 2-1. 엔진 비교 (엔진 단독, 960 입력, 100프레임; `results/mem_summary.csv` 의 tag=eng)

| 모델 | 엔진 | 중앙값 ms | P95 ms | 모델 메모리 증가 MB | 비고 |
|---|---|---|---|---|---|
| yolom | torch FP16 | 116.9 | 123.4 | 923 | |
| yolom | **TensorRT FP16** | **68.0** | 73.2 | 524 | 최고 |
| yolom | ORT CUDA | 128.6 | 133.7 | 1069 | |
| yolom | ExecuTorch XNNPACK(CPU) | 2231 | 2280 | 458 | 20프레임 |
| RT-DETR | torch FP16 | 172.9 | 183.2 | 1324 | |
| RT-DETR | ORT CUDA | 256.5 | 265.5 | 1108 | |
| RT-DETR | ExecuTorch XNNPACK(CPU) | 3628 | 3833 | 1554 | 재측정 행(eng-rerun) |
| RT-DETR | TensorRT FP16 960 | — | — | — | 빌드 실패(OOM) → queue4 에서 재시도 |
| 둘 다 | ExecuTorch CUDA | — | — | — | 변환 실패 → queue6 에서 마지막 시도 |
| 둘 다 | ORT TensorRT EP | — | — | — | onnxruntime_gpu 1.32 에 EP 없음(CUDA/CPU 만) |

- RT-DETR 은 yolom 보다 1.5~2배 느림(같은 엔진 기준).
- `mem_summary.csv` 의 **tag=eng 행 중 rtdetr XNNPACK(15:48:09, 최대 6683MB)는 오염**(내가 코드 점검용 시험 실행을 동시에 돌림) → tag=eng-rerun 행(15:55:02)을 사용. 파일을 대기열이 계속 이어 쓰므로 모든 대기열이 끝난 뒤에 오염 행에 표시할 것.
- backend 가 `torch-fp16(rect=True)` 인 6행은 .pt 가 직사각 입력으로 돌아간 불공정 비교라 폐기(정사각 `rect=False` 로 재측정한 것이 tag=eng).

### 2-2. nd 단계 A (개별 기법, 46개) — 요약 `results/nd_stageA_summary.txt`

| 구분 | 설정 | Recall | FPS | P95 | 전력 |
|---|---|---|---|---|---|
| 기준 | 2x2 타일, 겹침 15% | 76.5% | 29.8 | 54ms | 5.9W |
| 타일링 | 격자 1x2 / 2x1 / 2x3 / 3x2 | 59.8 / 75.3 / 75.9 / 63.8 | 30.0 / 30.0 / 25.6 / 29.5 | | |
| 타일링 | 겹침 10 / 20 / 30% | 75.4 / 75.4 / 75.3 | 30.0 / 28.1 / 27.1 | | |
| 타일링 | 적응형(건너뜀/쪼갬/둘 다) | 75.7 / 75.7 / 75.0 | ~24.7 | 75ms | |
| 전처리 | up2 / up3 / up4 | **88.3** / 85.5 / 86.2 | 14.4 / 8.7 / 5.9 | 105 / 150 / 207ms | |
| 전처리 | aniso2 / aniso3 | 78.2 / 79.0 | 20.0 / 15.8 | | |
| 전처리 | clahe / otsu / unsharp 단독 | 43.3 / 53.0 / 61.7 | | | 손해 |
| ROI | Sobel / Scharr / orient | 62.0 / 62.7 / 63.8 | 28.3 / 26.1 / 17.6 | | |
| ROI | 닫힘 커널 15x3 / 41x9 | **74.5** / 50.6 | 26.6 / 28.2 | | 작을수록 좋음 |
| ROI | 분석 폭 640 / 1280 | 69.4 / 69.2 | 29.0 / 18.6 | | |
| 디코더 | 코드128 전용 (타일) | 76.7% | 30.0 | **24ms** | 손해 없이 P95 절반 이하 |
| 디코더 | 방향 추정 / 추정+폴백 / 적응형 이진화 / 2단계 | 39.9 / 70.7 / 70.7 / 72.6 | | | 손해 |
| 디코더 | 영역 병렬 par2 / par3 (타일) | 76.7 / 76.7 | 30.0 | 27~29ms | |
| 하드웨어 | ROI CPU / CUDA | 73.1 / 75.7 | 26.2 / 23.4 | | CUDA 는 느리고 +1.1W |
| 하드웨어 | 타일 + 워커 1/2/3/4 | 76.5~76.7 | 30.0 | 139 / 43 / 49 / 51ms | 프레임 버림 제거 |

- 하드웨어 마이크로벤치(`results/hw_micro.txt`, 1080p, 1스레드): 닫힘 연산은 CPU 0.96ms vs CUDA 4.61ms, 호스트→GPU 업로드만 1.32ms. 이 규모의 전처리는 GPU 로 옮기는 이득이 없음. OpenCV 는 CUDA 미지원 빌드, CPU 스칼라/최적화 차이 없음(NEON 이 기본 포함).

### 2-3. nd 단계 B (조합, nd6 15개) — 요약 `results/nd_stageB_summary.txt`

| 설정 | Recall | 정밀도 | FPS | P95 | 전력 | 목표 4개 |
|---|---|---|---|---|---|---|
| nd6_tile_up2_c128_w3 (2x2 + up2 + 코드128 + 워커3) | 92.4% | 98% | 30.0 | 72ms | 7.2W | Recall 만 부족(−1.6%p) |
| nd6_tile_rawup2_c128_w3 (원본+up2 합치기) | 93.0% | 95% | 30.0 | 100ms | 7.6W | Recall 만 부족(−1.0%p), P95 경계 |
| nd6_roi_multi_rs640_w2 (ROI 4변형, 폭 640) | 93.5% | 96% | 29.9 | 331ms | 7.5W | P95 실패 |
| nd6_roi_multi_c128_w2 (폭 960) | 91.9% | 96% | 29.9 | 317ms | 7.6W | P95 실패 |
| nd6_roi_up2_c128_w2 | 90.4% | 96% | 30.0 | 162ms | 7.0W | P95 실패 |
| nd6_row2_up2_c128_w2 | 89.0% | 98% | 30.0 | 57ms | 7.0W | Recall 부족 |
| nd6_tile_up15_c128_w2 (up1.5) | 89.0% | 97% | 30.0 | 53ms | 6.7W | Recall 부족 |
| nd6_tile_c128_w2 / row2_c128_w2 | 76.7 / 75.4% | | 30.0 | 37 / 33ms | 5.5 / 5.4W | 최저 전력·지연 |
| ROI 보강: 임계 평균+2σ(ms2) | 80.6% | 95% | 25.4 | 73ms | 6.4W | ROI 단독 최고 → 이후 82.9%(ck9x3+ms2, nd7) |
| ROI 보강: ck9x3 / ck11x3 / ck15x5 / rm30 | 79.2 / 76.7 / 74.9 / 75.4% | | ~25~26 | | |

- ROI 다변형의 P95 가 큰 이유: 대부분 프레임은 바코드가 없어 ~1ms, 바코드가 많은 프레임은 영역×4변형 해독으로 ~300ms (영상이 정지-이동 반복).
- **잠정 결론:** 단일 기법으로는 94% 불가. 타일 + 확대(up2)가 목표에 가장 가까움(92~93%, 30fps, P95 ≤ 100ms, ≤ 7.6W). 94% 를 넘으려면 영역별 변형 추가 또는 타일+ROI 혼합이 필요.

### 2-4. nd 단계 B2 (nd7, 12개) — 완료(2개 재측정 중). 요약 `results/nd_stageB2_summary.txt`

| 설정 | Recall | FPS | P95 | 전력 |
|---|---|---|---|---|
| nd7_roi_ck9x3_ms2 | 82.9% | 25.0 | 74ms | 6.4W |
| nd7_roi_ms1 / ms3 | 74.6 / 75.3% | 21.8 / 29.4 | 82 / 64ms | 6.3 / 6.4W |
| nd7_roi_rs640_ms2 (+c128_w2) | 68.4% | 29.9~30.0 | 32~38ms | 5.8~6.1W |
| nd7_roi_rs640_ms2_rawup2_w2 | 83.1% | 30.0 | 60ms | 6.8W |
| nd7_roi_rs640_ms2_multi_w2 / _par3_w2 | 88.2 / 86.3% | 30.0 | 226 / 252ms | 7.8 / 7.6W |
| nd7_tile_up2_clahe_w3 | 92.2% | 29.9 | 287ms | 8.1W |
| nd7_tile_rawup2_clahe_w3 | 92.7% | 29.9 | 307ms | 8.0W |
| nd7_row2_rawup2_w3 ※두 번 오염 | (88.4%) | 30.0 | (310ms) | (8.5W) |
| nd7_tile_rawup2_c128_w4 ※두 번 오염 | (91.8~93.0%) | 30.0 | (126~367ms) | (8.4~10.3W) |

(이 두 줄의 값은 모두 오염된 측정이라 신뢰하지 말 것: 1차는 다른 세션의 dump_cache.py, 2차 재측정은 내가 중단한 줄 알았던 대기열 7 과 겹침. 원자료는 `results/exp_contaminated/`, run_queue9.sh ① 에서 다시 측정. 두 설정 모두 nd6 의 tile_rawup2_c128_w3 보다 나을 이유가 없어 후보는 아님.)

- ms2 가 ms1·ms3 보다 좋고, ms2 에서는 분석 폭 640 이 손해(68.4%). clahe 를 더해도 recall 은 그대로이고 P95 만 3배(287~307ms). 병렬(par3)은 이득 없음.
- **어떤 단일 경로도 Recall ≥94% 와 P95 ≤100ms 를 동시에 못 넘음.**

### 2-5. 오프라인 분석 (측정 아님, 기존 codes.json 으로 계산)

- 3회 합집합 기준: nd6_tile_up2 278권, nd6_roi_multi_rs640 286권, trt_fp16 290권. 전체 설정 합집합 295권(98.0%), **모든 설정이 놓친 책 6권**(0390028, 0395095, 0395348, 0810195~0810197).
- **타일 방식은 서가 4F-1-B-1 에서 11권을 놓치는데 ROI 방식은 2권만 놓침 → 서로 보완적.** 합집합: tile_up2 ∪ roi_multi = 97.3%, 같은 반복끼리 합쳐도 tile_up2 + roi_up2 95.7%, tile_c128(원본) + roi_up2 94.4%, tile_up15 + roi_up2 95.0%.
- 이 추정은 두 경로를 모두 돌린 비용이 더해지는 것을 감안하지 않음 → nd8 에서 실제 혼합 파이프라인으로 측정.

### 2-6. nd 단계 B3 (nd8, 혼합 8개) — 측정 완료(01:29~02:27), 일부 반복이 오염되어 재측정 대기. 요약 `results/nd_stageB3_summary.txt`

`nd.py` 에 `hybrid=1`(타일 → ROI 순서로 읽어 합침), `rpre=`(ROI 용 전처리 사슬), `skipcov=1`(타일이 이미 읽은 바코드의 중심이 든 ROI 는 건너뜀 = 같은 프레임 안의 공간 중복 제거, 추적 ID 와 무관) 추가. 기존 설정 결과 불변 확인(같음=True).
Recall 은 3회가 거의 같고(결정적) P95 는 반복마다 흔들린다. 아래 P95 는 반복별 값. 모두 30fps·드롭 0.

| 설정(nd8_hyb_…) | Recall | P95 (반복별, ms) | 전력 | 비고 |
|---|---|---|---|---|
| tile_roiup2_w3 (skipcov 없음) | 94.4% | 242 / 226 / 244 | 7.8~8.2W | |
| tile_roiup2_skip_w3 | 94.1% | 203 / 211 / 177 | 8.0W | skipcov 는 P95 를 거의 못 줄임 |
| tile_roiup2_skip_w2 | 94.4% | 218 / 216 / 215 | 7.85W | 워커 2 는 대기만 늘어 P50 180 |
| tileup15_roiup2_skip_w3 | 94.9% | 246 / 244 / 246 | 7.8W | |
| tileup2_roiup2_skip_w3 | 95.7% | 264 / 263 / 264 | 7.9W | 가장 높은 Recall, P95 는 2.6배 초과 |
| **tile_roiup2_asp15_skip_w3** | 93.7% | **102 / 99 / 99** | 7.3W | ROI 후보를 엄격히(asp 1.5) → P95 가 203→100 으로 절반 |
| **tile_roiup2_rm10_skip_w3** | 94.4% | **95** / (118 / 185 오염) | 7.25W | ROI 여백 10px |
| **row2_roiup2_skip_w3** (2x1) | 94.2% | (219 오염) / **100 / 98** | 7.3W | |

- **깨끗한 반복만 보면 목표 4개를 모두 넘는 반복이 있다:** row2(94.2%, 30fps, P95 98~100ms, 7.3W)와 rm10(94.4%, 30fps, P95 95ms, 7.25W). 단 P95 마진이 0~5ms 로 얇고 반복 수가 부족 → 재측정과 조합(nd9)으로 확인.
- **오염 판정 근거(RAM 평균이 다른 반복보다 높음):** row2 rep1 3891 vs 3705/3693MB (다른 세션의 `replay_policies.py` 01:53 과 겹침), rm10 rep2/3 4087/4272 vs rep1 3688MB. 이 반복들은 `results/exp_contaminated/` 로 옮기고 요약에서 제외했다(2-4 의 nd7 두 설정은 내가 중단했다고 생각한 대기열 7 이 01:20~01:27 에 대기열 8 의 재측정과 겹쳐 돌아 이중 오염 → 전부 분리).
- 나머지 nd8 설정(P95 ≥ 177ms)은 이상치 여부와 무관하게 목표 미달이라 재측정하지 않음.

### 2-7. nd 단계 B4 (nd9, 혼합 + 값싼 조정의 조합 5개) — 대기 중(run_queue9.sh)

asp15(ROI 수 ↓)와 rm10(ROI 크기 ↓)과 row2(타일 수 ↓)는 서로 다른 비용을 줄이므로 조합해 P95 마진을 만든다: row2_rm10, tile_rm10_asp15, row2_rm10_asp15, tile_rm5_asp15, tile_rm10_asp2. 전부 skipcov=1, 워커 3, 3회. 결과 `results/nd_stageB4_summary.txt`.

## 3. 실패와 원인 (재현·판단에 필요)

1. **RT-DETR TensorRT 960**: ① ultralytics 경로는 두 번 모두 빌드 7분 후 cgroup 메모리 초과로 종료(rc=137). ② `trtexec`(최적화 수준 1, workspace 512MiB, 상한 5.5GB)는 메모리는 버텼지만 117초 후 **TensorRT 10.16.2 내부 오류**로 실패: `Error[1]: Unexpected exception KTM assertion failure: caskTimingModels/convolutionTimingModel.cpp:65 shader != nullptr`(경고: "Linkable shader sm80_xmma_fprop_implicit_gemm_f16… doesn't have base shader", "Compiler backend is used during engine build"). 빈 엔진(0MB)이 저장됐고 queue4 는 이를 성공으로 처리해 640 을 시도하지 않았다(스크립트 결함; queue9 에서 크기 검사 추가, 960/O3 → 640/O1 → 640/O3 시도). **엔진은 만든 기기의 GPU 구조·TensorRT 버전에 묶여서 PC 에서 변환해 오는 방법은 불가.**
2. **ExecuTorch CUDA — 최종: 이 보드(7.4GB)에서 변환 불가.** ① `CUDA_HOME` 미설정 → venv-lab 내 CUDA 13 툴킷 지정(해결). ② `noautotune` 이면 convolution 이 `aoti_torch_cuda_convolution` ATen 폴백으로 빠지는데 ExecuTorch 1.6.0 에 그 커널이 없음 → autotune 켜야 함. ③ autotune 컴파일 중 cgroup 메모리 초과로 OOM 종료: 상한 5.5GB 4회 + (컴파일 병렬 1, 상한 6.2GB) 4회 = yolom/RT-DETR × 960/640 전부 8/8 실패(마지막 4회는 02:29~02:51, 이때 다른 세션 작업은 없었음).
3. **ORT TensorRT EP**: onnxruntime_gpu 1.32 가 CUDA/CPU provider 만 제공 → 제외.
4. 측정 오염 2건: 위 2-1 의 rtdetr XNNPACK 행, .pt rect=True 6행.

## 4. 남은 일

1. run_queue9.sh 완료 대기(다른 세션의 측정이 끝나야 시작) → B2/B3/B4 요약 분석, 목표 4개를 모두 넘는 설정 상위 2~3개 선정.
2. 상위 2~3개 전체 파이프라인 검증(깨끗한 3회 이상, 병목 분해: 타일 해독 vs ROI 추출 vs ROI 해독 vs 대기 — summary.json 의 stage_ms·lag·job_lat 으로), Pareto·ablation 정리(기법별 기여: 코드128 한정·워커·up2·ROI·skipcov·asp·rm), 설정·원자료 보존.
3. RT-DETR TensorRT 재시도 결과 반영 후 엔진 비교표 확정(ET-CUDA 는 변환 불가로 확정), 오염 행 표시(mem_summary.csv rtdetr XNNPACK 15:48:09 tag eng; 대기열이 모두 끝난 뒤).
4. 최종 보고서(목표 4개 달성 여부와 P95 마진, 94% 미달 시 가장 가까운 설정과 남은 격차, 과적합 주의: 같은 영상으로 설정 선택·평가).

## 5. 파일 위치 (모두 `/home/jetson/cho/bench/` 아래)

- 코드: `exp/nd.py`(non-DNN 파이프라인), `exp/matrix.py`(설정표 nd1~nd7), `exp/expbench.py`, `exp/run_exp.sh`, `exp/recall.py`+`exp/gt_books.json`, `exp/hw_micro.py`, `mem_probe.py`, `export_trt.py`, `export_formats.py`, `wrap_trt_meta.py`
- 대기열: `run_queue.sh`(+2~6), 로그 `results/run_queue*.log`
- 원자료: `results/exp/<설정>/rep*/{summary.json,codes.json,frames.csv,config.json,tegrastats.log}`, `results/engines/*.log`, `results/mem_summary.csv`
- 요약: `results/nd_stageA_summary.txt`, `results/nd_stageB_summary.txt`, `results/hw_micro.txt`
