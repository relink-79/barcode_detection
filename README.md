# 도서관 장서 점검용 바코드 디코더 & 스캐너

학술정보관 장서 관리 로봇 산학협력 프로젝트에서 작성한 코드 중 핵심 파이썬 소스만 따로 정리한 저장소입니다.  
도서관 서가를 이동하면서 찍은 영상에서 모션 블러나 조명 반사가 심한 Code128 바코드를 읽고, 서가 위치와 소장 목록을 대조해 오배열 도서를 찾는 데 사용했습니다.

> 학습된 가중치(`.pt`, `.onnx`, `.engine`), 데이터셋, 테스트 영상, 발표 자료 등은 용량 문제로 제외했습니다.

## 폴더 구성

```text
.
├── decoder/          # 흐린 Code128 바코드 디코더 학습 · 추론 · ONNX 변환
│   ├── src/          # 고정 자리수 멀티헤드 CNN (ResNet50 -> MobileNetV2 증류)
│   ├── src_ctc/      # 가변 폭 2D+1D CNN / BiGRU + CTC 디코더 및 영상 평가
│   ├── tests/        # 파이프라인 단위 테스트
│   └── requirements.txt
└── scanner/          # Jetson Orin Nano용 실시간 / 녹화 영상 스캐너 및 장서 대조
    ├── scanner.py        # AR0234 카메라 실시간 스캔 파이프라인
    ├── video_scanner.py  # 녹화 영상 오프라인 분석
    ├── detectors.py      # YOLO / RT-DETR 바코드 영역 검출
    ├── decoding.py       # ZXing, Dynamsoft, 자체 ONNX/TensorRT 디코더 연동
    ├── restormer_arch.py # 디블러링 필터용 Restormer 모델 정의
    ├── inventory.py      # 도서 바코드 - 서가 라벨 매칭
    ├── lite_shelf.py     # 경량 서가 트래커
    ├── shelf_tracking.py # 서가 이동 추적
    ├── shelf_ocr.py      # 서가 표지 OCR 보조
    ├── catalog_check.py  # 소장 도서 목록(.xlsx) 대조 및 오배열 리포트 생성
    ├── mapping.py        # 스캔 구간 파노라마 / 오버레이 생성
    ├── web_viewer.py     # 결과 확인용 로컬 웹 뷰어
    ├── start.sh          # Jetson 실시간 스캐너 실행 스크립트
    └── start-video.sh    # Jetson 영상 분석 실행 스크립트
```

## 1. 바코드 디코더 (`decoder/`)

도서관에서 쓰는 **7자리 도서 등록번호**(`0395116`)와 **서가 위치 바코드**(`4F-1-A-5-f`)가 이동 촬영 시 심하게 뭉개지는 문제를 해결하려고 두 가지 방식을 구현했습니다.

- **`src/` (멀티헤드 분류 + Smart Inference)**  
  ResNet50(Teacher)을 학습한 뒤 MobileNetV2(Student)로 지식 증류해서 경량화했습니다. Code128 Mod 103 체크섬 헤드를 같이 예측해 오인식을 걸러냅니다.
- **`src_ctc/` (가변 폭 CNN / BiGRU + CTC)**  
  가로 비율을 유지한 채 `H=64`로 리사이즈하고 2D+1D CNN(또는 BiGRU)으로 107개 Code128 심볼 시퀀스를 CTC로 디코딩합니다. 도서·서가뿐 아니라 일반 Code128도 읽을 수 있고, `mine_blur_tracks.py`로 실제 영상에서 블러 트랙을 뽑아 추가 학습하는 스크립트도 포함돼 있습니다.

### 설치 및 실행 예시

```bash
cd decoder
pip install -r requirements.txt
```

```bash
# 멀티헤드 Teacher / Student 학습
python -m src.train --backbone resnet50 --epochs 30 --batch-size 128 --output-dir checkpoints/teacher_resnet50
python -m src.train --backbone mobilenet_v2 --epochs 30 --batch-size 192 --teacher-ckpt checkpoints/teacher_resnet50/best.pt --output-dir checkpoints/student_mobilenetv2

# CTC 모델 학습 및 ONNX 변환
python -m src_ctc.train --epochs 40 --output-dir checkpoints/ctc_cnn
python -m src_ctc.export_onnx --ckpt checkpoints/ctc_cnn/best.pt --out exports/ctc_barcode.onnx

# 테스트 실행
pytest tests/
```

Jetson Orin Nano에서는 변환한 ONNX 파일을 `trtexec`로 FP16 엔진으로 빌드해 사용했습니다.

```bash
trtexec --onnx=ctc_barcode.onnx --saveEngine=ctc_barcode_fp16.engine --fp16
```

## 2. 스캐너 및 장서 대조 (`scanner/`)

Jetson Orin Nano 환경에서 카메라 입력(`scanner.py`)이나 녹화 영상(`video_scanner.py`)을 받아 아래 순서로 처리합니다.

1. YOLO 등으로 프레임 내 바코드 영역 검출 (`detectors.py`)
2. 선명도가 높은 프레임을 고른 뒤 ZXing, 자체 CTC/ResNet ONNX·TensorRT 모델, 필요 시 Restormer 디블러링 필터로 디코딩 (`decoding.py`)
3. 서가 라벨과 인접한 도서 바코드를 묶어 서가별 장서 목록 구성 (`inventory.py`, `lite_shelf.py`, `shelf_tracking.py`)
4. 도서관 소장 목록 엑셀(`.xlsx`)과 비교해 위치가 잘못된 도서 정리 (`catalog_check.py`)
5. 구간별 이미지와 매칭 결과를 HTML/웹 뷰어로 출력 (`mapping.py`, `web_viewer.py`)

### 참고 사항
- `scanner/models/` 경로에 검출기 및 디코더 ONNX/TensorRT 엔진 파일이 있어야 실행됩니다.
- Dynamsoft 디코더 옵션을 쓸 경우 환경변수 `DYNAMSOFT_LICENSE_KEY`를 설정해야 합니다.
- `start.sh`, `start-video.sh`는 Jetson 장비의 가상환경 경로에 맞춰져 있으므로 다른 환경에서 실행할 때는 경로를 수정해 주세요.
