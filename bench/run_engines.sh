#!/usr/bin/env bash
# 추론 엔진별 비교 (엔진 단독): yolom(기준 CNN)과 rtdetr(바코드 학습 Transformer)를 같은 영상 100프레임으로 잰다.
# 엔진: PyTorch FP16(기준) / TensorRT FP16 / ONNX Runtime CUDA / ExecuTorch CUDA / ExecuTorch XNNPACK(CPU)
# ※ ONNX Runtime TensorRT EP 는 이 venv 의 onnxruntime_gpu 에 제공자(libonnxruntime_providers_tensorrt.so)가 없어 제외.
# 모델: yolom_640_0(기존 보고서와 같은 가중치) / rtdetr_640_0(fold 0), 둘 다 입력 SZ(기본 960)로 고정.
# 결과: results/mem_summary.csv (backend 열) · 단계별 전체 로그: results/engines/<단계>.log
# 변환/측정 모두 메모리 상한 + OOM 시 이 프로세스 먼저 종료. 이미 만든 파일은 건너뛰고, 실패한 단계는 기록만 하고 다음으로 간다.
# 사용: nohup bash run_engines.sh > results/run_engines.log 2>&1 &     (SZ=640 bash run_engines.sh 처럼 입력 크기 변경 가능)
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd /home/jetson/cho/bench
PY=/home/jetson/cho/bench/venv-lab/bin/python
LABLIB=$PWD/venv-lab/lib/python3.12/site-packages/nvidia/cu13/lib   # ONNX Runtime CUDA 가 쓰는 CUDA 13 라이브러리 (run_all.sh 와 동일)
B="/home/jetson/cho/BarBeR_Models/Saved Models"
SZ=${SZ:-960}
LOG=results/engines
mkdir -p $LOG
Y=yolom_640_0
D=rtdetr_640_0
KEYS="^(모델 |단계|시작|import|CUDA|모델 객체|워밍업|추론|모델 때문|전체 증가|속도|ORT|→|엔진 생성|생성:|프레임 [0-9]+:)"

if /usr/bin/systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 -- /bin/true 2>/dev/null; then
  PRE=(/usr/bin/systemd-run --user --scope --quiet -p MemoryMax=4500M -p MemorySwapMax=0 --)
else
  PRE=()  # systemd 사용자 세션이 없으면 상한 없이 choom 만 적용
fi

step() {  # step <단계이름> <명령...>  : 전체 출력은 $LOG/<단계이름>.log, 화면엔 핵심 줄만
  name=$1; shift
  echo; echo "######## $(date +%H:%M:%S) $name"
  "${PRE[@]}" /usr/bin/choom -n 1000 -- /usr/bin/env YOLO_AUTOINSTALL=False PYTHONDONTWRITEBYTECODE=1 "$@" > $LOG/$name.log 2>&1
  rc=$?
  grep -E "$KEYS" $LOG/$name.log | cut -c1-180 | tail -n 24
  if [ $rc -eq 0 ]; then echo "[성공] $name"; else echo "[실패 rc=$rc] $name → $LOG/$name.log"; grep -E "Error|error|Killed" $LOG/$name.log | tail -n 3 | cut -c1-200; fi
  return 0  # 실패해도 다음 단계로 (호출부의 && || 가 "파일 없음"으로 오인하지 않게)
}

probe() {  # probe <단계이름> <백엔드> <모델> [mem_probe 추가 인자...]
  name=$1; be=$2; model=$3; shift 3
  step $name $PY mem_probe.py "$model" --imgsz $SZ --frames 100 --tag eng --backend $be "$@"
}

# 1) PyTorch FP16 기준선 (rect=False 로 다른 엔진과 같은 정사각 입력)
for m in $Y $D; do probe torch-$m torch-fp16 "$B/$m.pt"; done

# 2) TensorRT FP16 — yolom 은 기존 960 엔진을 이름만 맞춰 재사용
[ "$SZ" = 960 ] && [ -f engines/yolom_960_fp16.engine ] && ln -sf yolom_960_fp16.engine engines/${Y}_960_fp16.engine
for m in $Y $D; do
  E=engines/${m}_${SZ}_fp16.engine
  [ -e $E ] || step export-trt-$m $PY export_trt.py "$B/$m.pt" --imgsz $SZ --prec fp16
  [ -e $E ] && probe trt-$m trt $E || echo "엔진 없음, 건너뜀: $E"
done

# 3) ONNX Runtime CUDA (FP16 ONNX)
for m in $Y $D; do
  O=engines/${m}_${SZ}.onnx
  [ -f $O ] || step export-onnx-$m $PY export_formats.py "$B/$m.pt" --imgsz $SZ --fmt onnx
  [ -f $O ] && step ort-cuda-$m env LD_LIBRARY_PATH=$LABLIB $PY mem_probe.py $O --imgsz $SZ --frames 100 --tag eng --backend ort-cuda || echo "ONNX 없음, 건너뜀: $O"
done

# 4) ExecuTorch XNNPACK (CPU 전용이라 느려서 프레임을 20장으로 줄인다)
for m in $Y $D; do
  X=engines/${m}_${SZ}_executorch_model
  [ -d $X ] || step export-xnnpack-$m $PY export_formats.py "$B/$m.pt" --imgsz $SZ --fmt et-xnnpack
  [ -d $X ] && step probe-et-xnnpack-$m $PY mem_probe.py $X --imgsz $SZ --frames 20 --warmup 2 --device cpu --tag eng --backend et-xnnpack || echo "ExecuTorch XNNPACK 없음, 건너뜀: $X"
done

# 5) ExecuTorch CUDA (AOTInductor 컴파일이 메모리를 많이 쓴다 — 실패하면 실패 사실을 결과로 남긴다)
for m in $Y $D; do
  C=engines/${m}_${SZ}_et_cuda
  [ -d $C ] || step export-etcuda-$m $PY export_formats.py "$B/$m.pt" --imgsz $SZ --fmt et-cuda
  [ -d $C ] && probe et-cuda-$m et-cuda $C || echo "ExecuTorch CUDA 없음, 건너뜀: $C"
done

echo; echo "######## $(date +%H:%M:%S) 전체 완료"
