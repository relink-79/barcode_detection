# 폴더 및 파일 구조

```text
.
├── decoder/              # 흐린 Code128 바코드 디코더 학습 · 추론 · ONNX 변환
│   ├── src/              # 1차 프로토타입: 고정 자리수 멀티헤드 CNN (ResNet50 -> MobileNetV2)
│   ├── src_ctc/          # 최종 모델: 가변 너비 2D+1D CNN / BiGRU + CTC 디코더
│   ├── tests/            # 파이프라인 단위 테스트
│   └── requirements.txt
├── scanner/              # Jetson Orin Nano용 실시간 / 영상 스캐너 및 장서 대조
└── docs/                 # 구조 · 실행 문서 및 다이어그램 이미지
```

## `decoder/`

### `src/` (고정 자리수 멀티헤드 방식)
초기 베이스라인으로, 도서 7자리(`0395116`)와 서가 10자리(`4F-1-A-5-f`)를 별도 헤드로 분류하고 Code128 Mod 103 체크섬 헤드로 검증하는 구조입니다.

- `config.py`: 입력 크기, 클래스 정의, 학습 하이퍼파라미터
- `code128.py`: Code128 인코딩 및 Mod 103 체크섬 계산
- `augment.py`, `dataset.py`: 합성 바코드 생성 및 모션 블러·노이즈 증강
- `model.py`: ResNet50 / MobileNetV2 백본 + Horizontal Strip Pooling + 멀티헤드
- `train.py`: Teacher 학습 및 Student 지식 증류
- `smart_inference.py`, `infer.py`: 체크섬 기반 0°/180° 추론 검증
- `export_onnx.py`: ONNX 변환

### `src_ctc/` (가변 너비 CTC 방식, 메인)
도서·서가뿐 아니라 일반 Code128까지 가변 길이로 읽을 수 있게 바꾼 최종 파이프라인입니다.

- `config.py`: `H=64, W=128~512` 가변 너비 설정 및 108클래스(107 심볼 + Blank) 정의
- `code128_codec.py`: ISO/IEC 15417 Code128 A/B/C 인코더·디코더 및 체크섬 검증
- `augment.py`, `dataset.py`: 실제 실패 사례 기반 6종 도메인 증강 및 실제 크롭 혼합 데이터셋
- `model.py`: 경량 2D+1D CNN + Vertical Attention Pooling (1.66M)
- `model_bigru.py`: 실패 크롭 폴백용 BiGRU 모델 (3.25M)
- `ctc_decoder.py`: CTC Prefix Beam Search + Mod 103 검증
- `train.py`: 합성/실제 혼합 학습
- `mine_blur_tracks.py`: 주행 영상에서 YOLOv8 + ByteTrack으로 블러 크롭 트랙 수집
- `eval_video.py`, `eval_video_yolo.py`: 주행 영상 기준 벤치마크 평가
- `infer.py`, `export_onnx.py`: 단일/폴더 추론 및 동적 너비 ONNX 변환

### `tests/`
- `smoke_test.py`: 멀티헤드 파이프라인 기본 동작 확인
- `test_ctc_pipeline.py`: CTC 코덱, 모델 입출력, Beam Search 검증

## `scanner/`

Jetson Orin Nano에서 카메라 입력 또는 녹화 영상을 받아 검출·디코딩·서가 매핑·목록 대조까지 처리합니다.

- `scanner.py`: AR0234 카메라 실시간 스캔 메인 스크립트
- `video_scanner.py`: 녹화 영상 오프라인 분석 메인 스크립트
- `detectors.py`: YOLO / RT-DETR 등 바코드 영역 검출 래퍼
- `decoding.py`: ZXing, Dynamsoft, 자체 ResNet50/CTC ONNX·TensorRT 디코더 및 복원 필터 연동
- `restormer_arch.py`: 디블러링 필터용 Restormer 모델 정의
- `inventory.py`: 도서 바코드와 서가 라벨 매칭
- `lite_shelf.py`, `shelf_tracking.py`: 서가 이동 추적 및 구간 배정
- `shelf_ocr.py`: 서가 표지 OCR 보조
- `catalog_check.py`: 도서관 소장 목록(`.xlsx`)과 대조해 오배열·미등록 도서 HTML 리포트 생성
- `mapping.py`: 스캔 구간 파노라마 및 오버레이 이미지 생성
- `web_viewer.py`: 실시간 스트림과 결과를 확인하는 로컬 HTTP 웹 뷰어
- `start.sh`, `start-video.sh`: Jetson 실행용 셸 스크립트
