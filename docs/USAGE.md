# 설치 및 실행 방법

## 1. 바코드 디코더 (`decoder/`)

### 환경 설치

```bash
cd decoder
pip install -r requirements.txt
```

CUDA 12.8 환경(RTX 5060 Ti 기준)에서는 PyTorch를 먼저 설치한 뒤 나머지 패키지를 설치했습니다.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### CTC 모델 학습 및 변환 (`src_ctc`)

```bash
# 합성 데이터 기반 기본 학습
python -m src_ctc.train --epochs 40 --output-dir checkpoints/ctc_cnn

# 실제 정제 크롭 CSV를 섞어 파인튜닝
python -m src_ctc.train --resume checkpoints/ctc_cnn/best.pt --real-csv data/mined_train_clean.csv --real-mix-ratio 0.15 --epochs 10 --output-dir checkpoints/ctc_cnn_v4_clean

# 동적 너비 ONNX 변환
python -m src_ctc.export_onnx --ckpt checkpoints/ctc_cnn_v4_clean/best.pt --out exports/ctc_barcode_decoder.onnx

# 추론 테스트
python -m src_ctc.infer --ckpt checkpoints/ctc_cnn_v4_clean/best.pt --input path/to/crop_or_folder
```

### 멀티헤드 모델 학습 (`src`, 초기 버전)

```bash
# Teacher (ResNet50)
python -m src.train --backbone resnet50 --epochs 30 --batch-size 128 --samples-per-epoch 100000 --output-dir checkpoints/teacher_resnet50

# Student 지식 증류 (MobileNetV2)
python -m src.train --backbone mobilenet_v2 --epochs 30 --batch-size 192 --samples-per-epoch 100000 --teacher-ckpt checkpoints/teacher_resnet50/best.pt --output-dir checkpoints/student_mobilenetv2

# ONNX 변환
python -m src.export_onnx --ckpt checkpoints/student_mobilenetv2/best.pt --out exports/barcode_decoder_mobilenetv2.onnx
```

### 테스트 실행

```bash
cd decoder
pytest tests/
```

### Jetson Orin Nano TensorRT FP16 엔진 빌드

```bash
trtexec --onnx=ctc_barcode_decoder.onnx --saveEngine=ctc_barcode_fp16.engine --fp16
```

---

## 2. 실시간 / 영상 스캐너 (`scanner/`)

### 사전 준비
- `scanner/models/` 폴더에 바코드 검출기(YOLO ONNX/TensorRT)와 디코더 모델 파일이 있어야 합니다.
- Dynamsoft 디코더 옵션을 쓰려면 환경변수를 지정해야 합니다.

```bash
export DYNAMSOFT_LICENSE_KEY="<your-license-key>"
```

### 실행

```bash
cd scanner

# 실시간 카메라 스캔
python scanner.py

# 녹화 영상 분석
python video_scanner.py --video path/to/shelf_video.avi
```

Jetson 장비에서는 `start.sh`(실시간) / `start-video.sh`(녹화 영상) 스크립트로 실행했습니다. 다른 환경에서 쓸 경우 스크립트 상단의 가상환경 경로(`venv=...`)를 본인 환경에 맞게 수정해 주세요.
