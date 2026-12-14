#!/usr/bin/env bash
# 대기열: ① 엔진 비교(run_engines.sh)가 끝나길 기다림 → ② 오염된 측정 1건 재측정 → ③ RT-DETR TensorRT 재시도
#         → ④ 추가 실험 nd1~nd5 개별 평가(설정마다 3회) → ⑤ 하드웨어 마이크로벤치 → ⑥ 요약표
# 측정 중에는 이 보드에서 다른 작업을 하지 말 것. 사용: nohup bash run_queue.sh > results/run_queue.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
B="/home/jetson/cho/BarBeR_Models/Saved Models"
LOG=results/engines
log() { echo; echo "######## $(date +%H:%M:%S) $*"; }
run() {  # 메모리 상한(CAP, 기본 4500M) + OOM 시 이 프로세스 먼저 종료
  systemd-run --user --scope --quiet -p MemoryMax=${CAP:-4500M} -p MemorySwapMax=0 -- \
    choom -n 1000 -- env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$@"
}

log "① run_engines.sh 종료 대기"
while pgrep -f "run_engines.sh" > /dev/null; do sleep 20; done

log "② ET-XNNPACK rtdetr 재측정 (이전 측정은 코드 점검용 시험 실행과 시간이 겹쳐 CPU 경쟁으로 오염됨)"
run $PY mem_probe.py engines/rtdetr_640_0_960_executorch_model --imgsz 960 --frames 20 --warmup 2 --device cpu --tag eng-rerun --backend et-xnnpack > $LOG/probe-et-xnnpack-rtdetr-rerun.log 2>&1
grep -E "^(모델 |모델 때문|전체 증가|속도|→)" $LOG/probe-et-xnnpack-rtdetr-rerun.log | cut -c1-180

log "③ RT-DETR TensorRT 960 재시도 (workspace 1GiB, 메모리 상한 5.2GB; 첫 시도는 rc=137 로 종료됨)"
E=engines/rtdetr_640_0_960_fp16.engine
[ -e $E ] || CAP=5200M run $PY export_trt.py "$B/rtdetr_640_0.pt" --imgsz 960 --prec fp16 --workspace 1.0 > $LOG/export-trt-rtdetr-retry.log 2>&1
echo "export rc 이후 엔진: $([ -e $E ] && echo 있음 || echo 없음)"
if [ -e $E ]; then
  grep -E "엔진 생성|프레임 [0-9]+:" $LOG/export-trt-rtdetr-retry.log | cut -c1-160
  run $PY mem_probe.py $E --imgsz 960 --frames 100 --tag eng --backend trt > $LOG/probe-trt-rtdetr-retry.log 2>&1
  grep -E "^(모델 |모델 때문|전체 증가|속도|→)" $LOG/probe-trt-rtdetr-retry.log | cut -c1-180
fi

log "④ 추가 실험 nd1~nd5 (개별 평가, 설정마다 3회)"
bash exp/run_exp.sh "nd1 nd2 nd3 nd4 nd5" --reps 3

log "⑤ 하드웨어 마이크로벤치"
run $PY exp/hw_micro.py 2>&1 | grep -v WARNING | tee results/hw_micro.txt

log "⑥ nd 개별 평가 요약 (목록 대비 Book Recall)"
cd results/exp
$PY -I ../../exp/recall.py direct_tile2 trt_fp16 $(ls -d nd* | sort) | tee ../nd_stageA_summary.txt
log "대기열 완료"
