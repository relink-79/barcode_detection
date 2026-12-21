# Barcode Detection

도서관 책장 이미지와 영상에서 바코드 위치를 검출하고, 1D 바코드 값을 읽는 Python 프로젝트입니다.

| 실행 폴더 | 역할 | 결과 |
| --- | --- | --- |
| [yolo8vs](yolo8vs/README.md) | 웹캠에서 YOLOv8s 검출 + ZXing 디코딩 | 실시간 박스, 바코드 값, 알림음 |
| [video_detection](video_detection/README.md) | 저장된 영상에서 YOLOv8s 검출 + ZXing 디코딩 | 미리보기, 영상별 고유 바코드 CSV |
| [yolo_lenet](yolo_lenet/README.md) | BarBeR YOLO 검출 → 원본 디코딩 → 실패 영역 LENet 복원 → 재디코딩 | 비교 영상, 프레임별 JSONL, CSV, 집계 JSON |
| [grounding_dino](grounding_dino/README.md) | 텍스트 프롬프트로 바코드 후보 영역 검출, CPU/CUDA 프로파일링 | 검출 영상, 위치·처리 시간 JSON, 프로파일 trace |
| [barcode-reader](barcode-reader/README.md) | Jetson + USB 카메라로 책장 바코드를 읽고 책장별로 정리, 도서 목록(xlsx)과 대조 | 인식 값, 책장별 목록, 카탈로그 대조 결과 |
| [bench](#jetson-실험) | Jetson 실험 E0–E28, 바코드 검출·해독, 서가 배정과 마감 | [실험 계획](bench/plans), [결과 종합 문서](bench/results/barcode_experiments_E00-E28_20261221.docx) |

YOLOv8s와 YOLO + LENet은 서로 다른 모델과 클래스 구성을 사용합니다. Grounding DINO는 위치를 찾으며 바코드 값을 읽지는 않습니다. 디코딩 응답은 실물 정답값과 대조하기 전까지 인식 후보입니다.

## 빠른 시작: 영상 검출

Windows PowerShell, Python 3.12 기준입니다. 저장소 루트에서 실행하세요.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\video_detection\main.py
```

`video/`의 영상을 이름순으로 처리합니다. YOLOv8s 모델은 첫 실행 때 자동으로 내려받으며 인터넷 연결이 필요합니다. 결과는 `video_detection/results/`에 저장됩니다.

```powershell
# 특정 영상, 창 없이 30프레임만 처리
.\.venv\Scripts\python.exe .\video_detection\main.py --source "video/연속촬영.mp4" --no-preview --max-frames 30

# 같은 환경에서 웹캠 실행
.\.venv\Scripts\python.exe .\yolo8vs\main_desktop.py
```

기본 입력 크기는 1280, 검출 신뢰도는 0.15입니다. 웹캠은 Windows 전용입니다. 미리보기에서 `q` / `Esc`로 종료합니다.

## YOLO + LENet / Grounding DINO

두 방식은 각 폴더의 설치·모델 준비 안내를 따릅니다. 루트 `requirements.txt`는 기본 웹캠·영상 스캐너용입니다.

- **[YOLO + LENet 실행 방법](yolo_lenet/README.md)**: 모든 선택 프레임에서 새로 검출하고, 원본에서 읽지 못한 1D 영역에 복원을 적용합니다. BarBeR YOLO 가중치, LENet 가중치, 고정 커밋의 ADNet 소스를 별도로 준비합니다. CPU / CUDA를 선택할 수 있습니다.
- **[Grounding DINO 실행 방법](grounding_dino/README.md)**: 별도 의존성 파일과 PyTorch 환경을 사용합니다. 기본 모델은 첫 실행 때 Hugging Face에서 내려받습니다.

## Jetson 실험

- [E0–E28 종합 보고서(Word)](bench/results/barcode_experiments_E00-E28_20261221.docx)에 바코드 해독 권수 순위, 실험별 결과, 채택·보류 사유를 정리했습니다.
- [E23 실측과 서가 평가](bench/results/e23/shelf_supplement/shelf_supplement.md), [E26 재해독 정정](bench/results/e26/correction/report.md), [E27 이미지 재검토](bench/results/e27/alignment_recheck/recheck_report.md)에서 회차별 수치와 안전 검토 범위를 확인할 수 있습니다.
- [E28 서가 마감 재생 계획](bench/plans/E28_shelf_close_replay_20261221.md)은 검토까지 완료했습니다. 종합 보고서는 2026년 12월 21일에 확보된 실험 결과를 기준으로 합니다.

## 저장소 구성

```text
barcode_detection/
├── README.md
├── requirements.txt           # 기본 스캐너 설치
├── docs/GITHUB_UPLOAD.md       # 업로드 범위와 Git 명령
├── image/                     # 기존 책장 사진 샘플
├── video/                     # 기존 영상 샘플
├── yolo8vs/                    # 웹캠 스캐너
├── video_detection/            # 영상 스캐너 + CSV
├── yolo_lenet/                 # 영상 검출 + 복원 실험
├── grounding_dino/             # 프롬프트 기반 검출·프로파일링
├── barcode-reader/             # Jetson 책장 스캐너 + 카탈로그 대조
└── bench/                      # Jetson 벤치마크·실험 스크립트와 보고서 (E0–E28)
```

가상환경, 모델 가중치, 다운로드한 외부 소스, 새 촬영 영상, 생성 결과, `.env`는 `.gitignore`에서 제외합니다. 기존에 추적 중이던 `image/`·`video/` 샘플은 유지합니다. 상위 작업 폴더의 대용량 영상과 실험 출력은 이 저장소에 포함하지 않습니다.

## 검증

기본 모델 다운로드 처리 테스트:

```powershell
.\.venv\Scripts\python.exe .\yolo8vs\test_model_setup.py
```

YOLO + LENet 검증은 [모듈 README](yolo_lenet/README.md#검증-기록)를 참고하세요. 모델·라이브러리 출처는 각 모듈 README에 연결되어 있습니다.
