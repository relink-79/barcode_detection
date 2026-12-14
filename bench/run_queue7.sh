#!/usr/bin/env bash
# 대기열 7: 다른 세션의 작업(exp/dump_cache.py)이 같은 보드에서 돌면서 nd7 의 마지막 두 설정 측정을 오염시켰다
#   (nd7_row2_rawup2_w3, nd7_tile_rawup2_c128_w4: RAM 3.1→4.4GB, 전력 ~7.6→9.4~10.3W). 그 작업이 끝나길 기다린 뒤
#   ① 오염된 두 설정을 옆으로 치우고 다시 측정 → ② nd7 요약 재생성 → ③ RT-DETR TensorRT(trtexec) → ④ ET-CUDA 마지막 시도.
# (③④ 는 메모리를 많이 쓰므로 다른 작업과 겹치면 "이 보드에서 불가능"이 아니라 "겹쳐서 실패"가 되어 결론이 흐려진다 → 그래서 기다린다.)
# 사용: nohup bash run_queue7.sh > results/run_queue7.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
log() { echo; echo "######## $(date +%H:%M:%S) $*"; }
wait_free() { while pgrep -f "exp/dump_cache.py" > /dev/null; do sleep 30; done; }

log "다른 세션의 dump_cache.py 종료 대기"
wait_free

log "오염된 nd7 두 설정을 results/exp_contaminated/ 로 옮기고 재측정"
mkdir -p results/exp_contaminated
for n in nd7_row2_rawup2_w3 nd7_tile_rawup2_c128_w4; do
  [ -d results/exp/$n ] && mv results/exp/$n results/exp_contaminated/${n}_$(date +%m%d_%H%M)
done
bash exp/run_exp.sh "nd7_row2_rawup2_w3 nd7_tile_rawup2_c128_w4" --reps 3

log "nd7 요약 재생성"
( cd results/exp && $PY -I ../../exp/recall.py direct_tile2 trt_fp16 nd2_up2 nd6_roi_ck15x3_ms2 nd6_tile_up2_c128_w3 nd6_tile_rawup2_c128_w3 nd6_roi_multi_rs640_w2 $(ls -d nd7* | sort) | tee ../nd_stageB2_summary.txt )

log "RT-DETR TensorRT (trtexec)"
wait_free
bash run_queue4.sh

log "ET-CUDA 마지막 시도"
wait_free
bash run_queue6.sh
log "대기열 7 완료"
