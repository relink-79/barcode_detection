#!/usr/bin/env bash
# RT-DETR(바코드 학습 Transformer)와 yolom(CNN)을 같은 조건(fold 2, FP16, 입력 480/640)으로 TensorRT 엔진으로 만들고
# mem_probe.py 로 메모리·속도를 같은 100프레임에서 잰다. 결과: results/mem_summary.csv (tag=trt-fp16)
# 변환/측정 모두 같은 안전장치(메모리 상한 + OOM 시 이 프로세스 먼저 종료). 이미 있는 엔진은 건너뛴다.
# 사용: nohup bash run_trt_rtdetr.sh > results/run_trt_rtdetr.log 2>&1 &
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
B="/home/jetson/cho/BarBeR_Models/Saved Models"
MODELS="rtdetr_480_2:480 rtdetr_640_2:640 yolom_480_2:480 yolom_640_2:640"
run() {
  echo; echo "######## $(date +%H:%M:%S) $*"
  if /usr/bin/systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- /bin/true 2>/dev/null; then
    /usr/bin/systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- \
      /usr/bin/choom -n 1000 -- /usr/bin/env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$@"
  else  # systemd 사용자 세션이 없으면 상한 없이 choom 만 적용
    /usr/bin/choom -n 1000 -- /usr/bin/env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$@"
  fi
}
for spec in $MODELS; do
  m=${spec%%:*}; s=${spec##*:}
  [ -f engines/${m}_fp16.engine ] || run $PY export_trt.py "$B/$m.pt" --imgsz $s --prec fp16 2>&1 | grep -vE "deprecated|^$"
done
for spec in $MODELS; do
  m=${spec%%:*}; s=${spec##*:}
  E=engines/${m}_fp16.engine
  [ -f $E ] || { echo "엔진 없음, 건너뜀: $E"; continue; }
  run $PY mem_probe.py $E --imgsz $s --frames 100 --tag trt-fp16 2>&1 | grep -E "^(모델 |단계|시작|import|CUDA|모델 객체|워밍업|추론|모델 때문|전체 증가|속도|→)"
done
echo; echo "######## $(date +%H:%M:%S) 전체 완료"
