#!/usr/bin/env bash
# 대기열 3 (단계 B: 조합): run_queue2.sh(ET-CUDA 재시도)가 끝나길 기다린 뒤 nd6(조합 15개, 설정마다 3회)를 돌리고 요약표를 만든다.
# 측정 중에는 이 보드에서 다른 작업을 하지 말 것. 사용: nohup bash run_queue3.sh > results/run_queue3.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
log() { echo; echo "######## $(date +%H:%M:%S) $*"; }

log "run_queue2.sh 종료 대기"
while pgrep -f "run_queue2.sh" > /dev/null; do sleep 30; done

log "nd6 조합 실험 (설정마다 3회)"
bash exp/run_exp.sh "nd6" --reps 3

log "nd6 요약 (목록 대비 Book Recall) — 비교 기준: 단계 A 의 대표 설정"
cd results/exp
$PY -I ../../exp/recall.py direct_tile2 trt_fp16 nd1_grid2x2_ov15 nd1_grid2x1_ov15 nd2_up2 nd3_sobel_ck15x3 nd4_tile_code128 nd5_tile_w2 $(ls -d nd6* | sort) | tee ../nd_stageB_summary.txt
log "대기열 3 완료"
