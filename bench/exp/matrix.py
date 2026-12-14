#!/usr/bin/env python3
"""실험 목록 → expbench.py 명령줄. 사용: matrix.py list [그룹] | matrix.py cmd <이름>  (run_exp.sh가 사용)
Baseline(Exp0)은 옵션이 없는 설정이다. 나머지는 Baseline에 옵션 하나(또는 한 묶음)만 더한다 → Ablation.
"""
import sys

ENG16, ENG32 = 'engines/yolom_960_fp16.engine', 'engines/yolom_960_fp32.engine'
E = {}


def add(group, name, *a):
    E[name] = (group, list(a))


add('exp0', 'baseline')                                              # PyTorch FP32, 960, 여백 20, 7변형, 동기
# Exp1: YOLO 입력만 바꾸고 해독은 항상 원본 프레임의 ROI (여백 20px)
for s in (320, 480, 640, 1280):
    add('exp1', f'imgsz{s}', '--imgsz', str(s))
# Exp2: YOLO 없이 직접 해독
add('exp2', 'direct_full', '--mode', 'direct', '--direct', 'full')
add('exp2', 'direct_down', '--mode', 'direct', '--direct', 'down')
add('exp2', 'direct_tile2', '--mode', 'direct', '--direct', 'tile2')
add('exp2', 'direct_tile3', '--mode', 'direct', '--direct', 'tile3')
# Exp3: 선택적 YOLO + 추적 (interval=1은 "추적 오버헤드만" 기준)
for n in (1, 2, 3, 5, 10):
    add('exp3', f'track_i{n}', '--track', '--interval', str(n))
# Exp4: 중복 해독 제거 (추적 ID 사용). 검출 간격 1과 3에서
for n in (1, 3):
    add('exp4', f'dedup_cache_i{n}', '--track', '--interval', str(n), '--dedup', 'cache')
    add('exp4', f'dedup_retry_i{n}', '--track', '--interval', str(n), '--dedup', 'retry')
    add('exp4', f'dedup_prio_i{n}', '--track', '--interval', str(n), '--dedup', 'priority', '--budget-ms', '80')
add('exp4', 'dedup_sharp_i3', '--track', '--interval', '3', '--dedup', 'retry', '--sharp-ratio', '0.6')
add('exp4', 'audit_cache_i3', '--track', '--interval', '3', '--dedup', 'cache', '--audit')  # 진단용(타이밍 비교 제외): ID 오매칭 비율
# Exp5: 디코딩 최적화 (하나씩)
add('exp5', 'dec_code128only', '--formats', 'code128')
add('exp5', 'dec_earlyexit', '--early-exit')
add('exp5', 'dec_norotate', '--no-rotate')
add('exp5', 'dec_nodownscale', '--no-downscale')
add('exp5', 'dec_noinvert', '--no-invert')
# 병목 측정(profile_bottleneck)에서 gray·gray_4x_global은 "그 변형만 읽은 코드"가 0개였다 → 빼도 코드가 안 줄어드는지 전체 영상으로 확인
add('exp5', 'dec_sub5', '--variants', 'color,gray_4x,clahe_4x,otsu_4x,unsharp_4x')
add('exp5', 'dec_sub3', '--variants', 'color,gray_4x,clahe_4x')
add('exp5', 'dec_sub5_early', '--variants', 'color,gray_4x,clahe_4x,otsu_4x,unsharp_4x', '--early-exit')
add('exp5', 'dec_par2', '--parallel-rois', '2')
add('exp5', 'dec_par3', '--parallel-rois', '3')
add('exp5', 'dec_margin10', '--margin', '10')
add('exp5', 'dec_margin30', '--margin', '30')
# Exp6: GPU(YOLO)와 CPU(해독) 겹치기
for w in (1, 2, 3):
    add('exp6', f'async_w{w}', '--workers', str(w), '--queue', '4', '--qpolicy', 'drop_oldest')
add('exp6', 'async_w2_block', '--workers', '2', '--queue', '4', '--qpolicy', 'block')
add('exp6', 'async_w2_q1', '--workers', '2', '--queue', '1', '--qpolicy', 'drop_oldest')
# ---- 추가 실험 (non-DNN, YOLO/RT-DETR 없이): 그룹 nd1~nd5. 기존 exp0~7 과 이름이 겹치지 않게 접두사 nd 를 쓴다 ----
# nd1 타일링: 격자 방식(겹침 15% 고정) → 겹침 비율(2x2 고정). 2x2·ov15 는 같은 배치 안의 대조군(기존 direct_tile2 와 같은 설정)
for r, c in ((1, 2), (2, 1), (2, 2), (2, 3), (3, 2)):
    add('nd1', f'nd1_grid{r}x{c}_ov15', '--mode', 'direct', '--direct', f'grid{r}x{c}_ov15')
for ov in (10, 20, 30):
    add('nd1', f'nd1_grid2x2_ov{ov}', '--mode', 'direct', '--direct', f'grid2x2_ov{ov}')


def nd(group, name, spec, *extra):
    add(group, name, '--mode', 'direct', '--nd', spec, *extra)


# nd1 적응형 타일링: 6타일(2x3)에서 기울기 에너지가 낮은 타일은 건너뛰고(skip) 높은 타일은 2x2 로 쪼갬(split). 고정 2x3(nd1_grid2x3_ov15)과 비교
G6 = 'grid=2x3;ov=15'
nd('nd1', 'nd1_adapt_skip', f'{G6};adapt=1;skip=0.3')
nd('nd1', 'nd1_adapt_split', f'{G6};adapt=1;split=1.8')
nd('nd1', 'nd1_adapt_both', f'{G6};adapt=1;skip=0.3;split=1.8')
# nd2 전처리 (개별 효과): 기준 = 2x2·겹침 15% (nd1_grid2x2_ov15 가 대조군)
G4 = 'grid=2x2;ov=15'
for p in ('up2', 'up3', 'up4', 'aniso2', 'aniso3', 'clahe', 'otsu', 'unsharp'):
    nd('nd2', f'nd2_{p}', f'{G4};pre={p}')
# nd3 non-DNN ROI 추출: 원본 해상도 ROI 를 ZXing 으로 해독. 기본 = Sobel, 분석 폭 960, 닫힘 25x5, Otsu
nd('nd3', 'nd3_sobel', 'roi=sobel')
nd('nd3', 'nd3_scharr', 'roi=scharr')
nd('nd3', 'nd3_orient', 'roi=orient')
nd('nd3', 'nd3_sobel_strict', 'roi=sobel;rmin=20;asp=1.8')
nd('nd3', 'nd3_sobel_ck15x3', 'roi=sobel;ck=15x3')
nd('nd3', 'nd3_sobel_ck41x9', 'roi=sobel;ck=41x9')
nd('nd3', 'nd3_sobel_rs640', 'roi=sobel;rs=640')
nd('nd3', 'nd3_sobel_rs1280', 'roi=sobel;rs=1280')
# nd4 디코더 최적화 (개별): 타일 기반(2x2) 6개 + ROI 기반(Sobel) 5개. 대조군은 각각 nd1_grid2x2_ov15 / nd3_sobel
for n, s in (('code128', 'fmt=code128'), ('binadapt', 'bin=adapt'), ('rotest', 'rot=est'), ('rotestfb', 'rot=estfb'), ('cascade', 'cascade=1')):
    nd('nd4', f'nd4_tile_{n}', f'{G4};{s}')
nd('nd4', 'nd4_tile_par2', f'{G4};par=2')
nd('nd4', 'nd4_tile_par3', f'{G4};par=3')
for n, s in (('code128', 'fmt=code128'), ('strip', 'scan=strip'), ('rotest', 'rot=est'), ('cascade', 'cascade=1'), ('par2', 'par=2')):
    nd('nd4', f'nd4_roi_{n}', f'roi=sobel;{s}')
# nd5 하드웨어: ROI 분석 CPU(cv2, NEON) vs CUDA(torch) — 임계는 두 경로를 같게 평균+2σ. 워커 수 1~4 는 프레임 단위 비동기(큐 4, drop_oldest)
nd('nd5', 'nd5_roi_cpu', 'roi=sobel;thr=ms2')
nd('nd5', 'nd5_roi_cuda', 'roi=sobel;thr=ms2;hw=cuda')
for w in (1, 2, 3, 4):
    nd('nd5', f'nd5_tile_w{w}', G4, '--workers', str(w), '--queue', '4', '--qpolicy', 'drop_oldest')
nd('nd5', 'nd5_roi_cuda_w2', 'roi=sobel;thr=ms2;hw=cuda', '--workers', '2', '--queue', '4', '--qpolicy', 'drop_oldest')
# nd6 조합 (단계 B): 단계 A(개별)에서 이득이 확인된 기법만 묶는다. 모든 설정은 프레임 비동기 워커(큐 4, drop_oldest)로 돌려 프레임 버림을 없앤 상태.
#   이득 확인: fmt=code128(속도, 재현율 동일), 격자 2x2·2x1(3행 이상은 손해), pre=up2(+11.8%p), ROI 닫힘 커널 15x3(+12.5%p), 워커(프레임 버림 제거)
#   손해 확인(제외): rot=est/estfb, bin=adapt, cascade, clahe/otsu/unsharp 단독, 3행 이상, CUDA ROI(느리고 전력 큼)
W2 = ('--workers', '2', '--queue', '4', '--qpolicy', 'drop_oldest')
W3 = ('--workers', '3', '--queue', '4', '--qpolicy', 'drop_oldest')
C128 = 'fmt=code128'
# ROI 파라미터 보강(개별): 닫힘 커널이 작을수록 좋아지는 경향이라 더 작은 쪽과 세로 두께, 여백, 임계를 본다. 기준 = nd3_sobel_ck15x3
for n, s in (('ck9x3', 'ck=9x3'), ('ck11x3', 'ck=11x3'), ('ck15x5', 'ck=15x5'), ('ck15x3_rm30', 'ck=15x3;rm=30'), ('ck15x3_ms2', 'ck=15x3;thr=ms2')):
    nd('nd6', f'nd6_roi_{n}', f'roi=sobel;{s}')
# 타일 조합: 코드128 전용 + (확대) + 워커
nd('nd6', 'nd6_tile_c128_w2', f'{G4};{C128}', *W2)
nd('nd6', 'nd6_row2_c128_w2', f'grid=2x1;ov=15;{C128}', *W2)
nd('nd6', 'nd6_tile_up15_c128_w2', f'{G4};pre=up1.5;{C128}', *W2)
nd('nd6', 'nd6_tile_up2_c128_w3', f'{G4};pre=up2;{C128}', *W3)
nd('nd6', 'nd6_row2_up2_c128_w2', f'grid=2x1;ov=15;pre=up2;{C128}', *W2)
nd('nd6', 'nd6_tile_rawup2_c128_w3', f'{G4};pre=raw|up2;{C128}', *W3)
# ROI 조합: ROI(원본 해상도) + ROI 단위 확대/여러 변형(작은 영역이라 확대 비용이 작다) = YOLO 대신 non-DNN ROI 를 쓴 baseline 파이프라인
R = 'roi=sobel;ck=15x3'
nd('nd6', 'nd6_roi_c128_w2', f'{R};{C128}', *W2)
nd('nd6', 'nd6_roi_up2_c128_w2', f'{R};pre=up2;{C128}', *W2)
nd('nd6', 'nd6_roi_multi_c128_w2', f'{R};pre=raw|up2|clahe,up2|unsharp,up2;{C128}', *W2)
nd('nd6', 'nd6_roi_multi_rs640_w2', f'{R};rs=640;pre=raw|up2|clahe,up2|unsharp,up2;{C128}', *W2)
# nd7 (단계 B2): nd6 결과 반영. nd6 에서 ROI 임계 mean+2σ(ms2) 가 단독으로 +6%p(74.5→80.6), 분석 폭 640 이 다변형 조합에서 +1.6%p(91.9→93.5),
#   타일 up2 계열이 92~93% 로 가장 높음(P95 72~100ms). 목표(Recall ≥94%, P95 ≤100ms)에 닿는 조합을 찾는다.
W4 = ('--workers', '4', '--queue', '4', '--qpolicy', 'drop_oldest')
RB = 'roi=sobel;ck=15x3;thr=ms2'           # nd6_roi_ck15x3_ms2 (단독 80.6%) 와 같음
for n, s in (('ms1', 'roi=sobel;ck=15x3;thr=ms1'), ('ms3', 'roi=sobel;ck=15x3;thr=ms3'), ('ck9x3_ms2', 'roi=sobel;ck=9x3;thr=ms2'),
             ('rs640_ms2', f'{RB};rs=640')):
    nd('nd7', f'nd7_roi_{n}', s)
MV = 'pre=raw|up2|clahe,up2|unsharp,up2'
nd('nd7', 'nd7_roi_rs640_ms2_c128_w2', f'{RB};rs=640;{C128}', *W2)
nd('nd7', 'nd7_roi_rs640_ms2_rawup2_w2', f'{RB};rs=640;pre=raw|up2;{C128}', *W2)
nd('nd7', 'nd7_roi_rs640_ms2_multi_w2', f'{RB};rs=640;{MV};{C128}', *W2)
nd('nd7', 'nd7_roi_rs640_ms2_multi_par3_w2', f'{RB};rs=640;{MV};{C128};par=3', *W2)
nd('nd7', 'nd7_tile_up2_clahe_w3', f'{G4};pre=up2|clahe,up2;{C128}', *W3)
nd('nd7', 'nd7_tile_rawup2_clahe_w3', f'{G4};pre=raw|up2|clahe,up2;{C128}', *W3)
nd('nd7', 'nd7_row2_rawup2_w3', f'grid=2x1;ov=15;pre=raw|up2;{C128}', *W3)
nd('nd7', 'nd7_tile_rawup2_c128_w4', f'{G4};pre=raw|up2;{C128}', *W4)
# nd8 (단계 B3, 혼합): nd7 결과 — 어떤 단일 경로도 94% 와 P95 ≤100ms 를 동시에 못 넘음. 오프라인 분석에서 타일은 서가 4F-1-B-1 에서 11권을 놓치고
#   ROI 는 2권만 놓쳐 서로 보완적(두 방식의 합집합 94~97%). 그래서 타일(저비용 원본/확대) → ROI(확대) 순서로 읽어 합치고,
#   타일이 이미 읽은 바코드를 가진 ROI 는 건너뛰어(skipcov: 같은 프레임 안의 공간 중복 제거) 비용을 줄인다. ROI 기본 = nd6 의 roi_up2 (Sobel, ck15x3, Otsu).
HB = f'{G4};{C128};roi=sobel;ck=15x3;hybrid=1;rpre=up2'
nd('nd8', 'nd8_hyb_tile_roiup2_w3', HB, *W3)
nd('nd8', 'nd8_hyb_tile_roiup2_skip_w3', f'{HB};skipcov=1', *W3)
nd('nd8', 'nd8_hyb_tile_roiup2_skip_w2', f'{HB};skipcov=1', *W2)
nd('nd8', 'nd8_hyb_row2_roiup2_skip_w3', f'grid=2x1;ov=15;{C128};roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1', *W3)
nd('nd8', 'nd8_hyb_tileup15_roiup2_skip_w3', f'{G4};pre=up1.5;{C128};roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1', *W3)
nd('nd8', 'nd8_hyb_tileup2_roiup2_skip_w3', f'{G4};pre=up2;{C128};roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1', *W3)
nd('nd8', 'nd8_hyb_tile_roiup2_asp15_skip_w3', f'{HB};skipcov=1;asp=1.5', *W3)   # ROI 후보를 더 엄격히(긴 변/짧은 변 ≥1.5) → 해독할 영역 수 감소
nd('nd8', 'nd8_hyb_tile_roiup2_rm10_skip_w3', f'{HB};skipcov=1;rm=10', *W3)      # ROI 여백 10px → 확대 후 해독 비용 감소
# nd9 (단계 B4, 혼합 + 값싼 조정의 조합): nd8 에서 깨끗한 반복만 보면 — row2(94.2%, P95 98~100ms), rm10(94.4%, P95 95ms), asp15(93.7%, P95 99~102ms;
#   기본 혼합의 P95 203~211ms 를 절반으로 줄임)이 각각 한 가지 조정으로 목표 근처에 닿았다. 조정은 서로 다른 비용(ROI 수/크기/타일 수)을 줄이므로 조합해 여유(P95 ≤100ms 의 마진)를 만든다.
HS = f'{C128};roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1'
nd('nd9', 'nd9_hyb_row2_rm10_w3', f'grid=2x1;ov=15;{HS};rm=10', *W3)
nd('nd9', 'nd9_hyb_tile_rm10_asp15_w3', f'{G4};{HS};rm=10;asp=1.5', *W3)
nd('nd9', 'nd9_hyb_row2_rm10_asp15_w3', f'grid=2x1;ov=15;{HS};rm=10;asp=1.5', *W3)
nd('nd9', 'nd9_hyb_tile_rm5_asp15_w3', f'{G4};{HS};rm=5;asp=1.5', *W3)
nd('nd9', 'nd9_hyb_tile_rm10_asp2_w3', f'{G4};{HS};rm=10;asp=2', *W3)
# E7 (plans/E7_nd9_order_20261211.md): nd9_hyb_row2_rm10_w3 와 설정 문자열·워커가 같고, (a) 중심 좌표 기록 (b) 입력 스레드 이동량만 더한다. e7_base 는 같은 날 같은 보드 상태의 대조군
E7 = f'grid=2x1;ov=15;{HS};rm=10'
nd('e7', 'e7_base', E7, *W3)
nd('e7', 'e7_obs', E7, *W3, '--dump-obs')
nd('e7', 'e7_mot', E7, *W3, '--dump-obs', '--motion', 'thread')
# E8 (plans/E8_live_judge_20261213.md): e8_mot 는 e7_mot 와 인자가 같은 같은 날 대조군(e7_mot 는 이미 3회분이 있어 run_exp.sh 가 건너뛰므로 새 이름).
#   e8_live = e8_mot + 라이브 판정 스레드 + UDP 이벤트 전송(받는 프로세스 없는 로컬 포트: sendto 비용은 같고 네트워크 상태가 측정에 끼지 않게 한다)
nd('e8', 'e8_mot', E7, *W3, '--dump-obs', '--motion', 'thread')
nd('e8', 'e8_live', E7, *W3, '--dump-obs', '--motion', 'thread', '--live-judge', '--emit', '127.0.0.1:59999')
# E9 (plans/E9_profile_nd9_20261214.md): e9_off = e8_mot 와 인자가 같은 같은 날 대조군(계측 없음). e9_prof = e9_off + --prof(해독 단계별 시간 기록).
#   --prof 는 시간만 더 기록하고 해독 결과를 바꾸지 않아야 한다(9c 오프라인 점검, 9d 에서 V2 로 확인). 켠 실행은 성능 측정으로 세지 않는다.
nd('e9', 'e9_off', E7, *W3, '--dump-obs', '--motion', 'thread')
nd('e9', 'e9_prof', E7, *W3, '--dump-obs', '--motion', 'thread', '--prof')
# Exp7: TensorRT (INT8은 보정 데이터가 없어 실행하지 않음)
add('exp7', 'trt_fp32', '--model', ENG32)
add('exp7', 'trt_fp16', '--model', ENG16)

if __name__ == '__main__':
    if sys.argv[1] == 'list':
        g = sys.argv[2] if len(sys.argv) > 2 else None
        print(' '.join(n for n, (gr, _) in E.items() if g in (None, 'all', gr)))
    else:
        print(' '.join(['--name', sys.argv[2]] + E[sys.argv[2]][1]))
