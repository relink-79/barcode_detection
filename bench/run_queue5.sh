#!/usr/bin/env bash
# 대기열 5 (단계 B2): nd7(12개 설정, 설정마다 3회). nd6 결과를 보고 정한 추가 조합.
# 사용: nohup bash run_queue5.sh > results/run_queue5.log 2>&1 &   (측정 중에는 보드에서 다른 작업 금지)
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
log() { echo; echo "######## $(date +%H:%M:%S) $*"; }

log "nd7 실험 (설정마다 3회)"
bash exp/run_exp.sh "nd7" --reps 3

log "nd7 요약 (목록 대비 Book Recall)"
cd results/exp
$PY -I ../../exp/recall.py direct_tile2 trt_fp16 nd2_up2 nd6_roi_ck15x3_ms2 nd6_tile_up2_c128_w3 nd6_tile_rawup2_c128_w3 nd6_roi_multi_rs640_w2 $(ls -d nd7* | sort) | tee ../nd_stageB2_summary.txt
log "대기열 5 완료"
