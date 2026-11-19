# YOLO + LENet 영상 바코드 검출

기존 영상 실험을 다른 입력 영상에서도 실행할 수 있도록 정리한 모듈입니다. 상위 작업 폴더의 결과 JSON이나 저장된 검출 좌표 없이 입력 영상에서 직접 실행합니다.

처리 순서:

1. 선택한 모든 프레임에서 BarBeR YOLO로 `1D` / `2D` 영역을 검출합니다.
2. 1D 영역을 여백과 함께 잘라 ZXing으로 먼저 디코딩합니다.
3. 읽지 못한 영역만 LENet으로 복원한 뒤 같은 디코딩 조건으로 다시 읽습니다.
4. 세로 영역에서 계속 실패하면 가로 방향으로 돌려 한 번 더 복원·디코딩합니다.
5. 검출·복원 비교 영상과 프레임별 결과를 저장하고, 출력 영상을 다시 열어 모든 프레임 수와 해상도·FPS를 확인합니다.

2D 영역은 위치만 표시합니다. 이 모듈은 1D 디코딩 실험용이며, LENet의 원래 연구 대상은 QR 코드 모션 블러 복원입니다. 실물 정답값과 대조하지 않은 응답을 정확도나 복원 성공률로 해석하지 않습니다.

## 1. Python 환경

저장소 루트에서 실행합니다. Windows / Python 3.12에서 확인했습니다. 기본 스캐너와 패키지 버전이 다를 수 있어 별도 환경을 사용합니다.

```powershell
py -3.12 -m venv .venv-lenet
.\.venv-lenet\Scripts\python.exe -m pip install --upgrade pip
```

GPU를 사용하려면 [PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)에서 운영체제와 CUDA에 맞는 PyTorch 및 torchvision을 먼저 설치하세요. 아래 요구사항은 검증 환경의 PyTorch `2.14.1` / torchvision `0.29.1` 버전 쌍을 고정합니다. 검증 PC에서는 CUDA 빌드 `2.14.1+cu132` / `0.29.1+cu132`를 사용했습니다.

```powershell
.\.venv-lenet\Scripts\python.exe -m pip install -r .\yolo_lenet\requirements.txt
.\.venv-lenet\Scripts\python.exe -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

## 2. 모델과 외부 소스 준비

이 저장소에는 가중치와 ADNet 소스를 포함하지 않습니다.

| 필요한 파일 | 출처 | 기본 배치 위치 |
| --- | --- | --- |
| `yolom_640_0.pt` | [BarBeR 저장소](https://github.com/Henvezz95/BarBeR#saved-models) → [모델 다운로드](https://ditto.ing.unimore.it/barber/) | `yolo_lenet/models/yolom_640_0.pt` |
| `LENet.pth` | [ADNet 공식 README](https://github.com/leejianping/ADNet#33-download-the-lenet-model)의 LENet 체크포인트 | `yolo_lenet/models/LENet.pth` |
| LENet 아키텍처 | 아래 고정 커밋의 ADNet 저장소 | `yolo_lenet/vendor/ADNet/` |

BarBeR 다운로드 페이지에는 로그인이 필요할 수 있습니다. 압축 파일 안의 `Saved Models/yolom_640_0.pt`를 사용합니다. 기본 YOLOv8s 스캐너의 `YOLOV8s_Barcode_Detection.pt`는 클래스 이름이 달라 이 모듈에서 사용할 수 없습니다.

```powershell
New-Item -ItemType Directory -Force .\yolo_lenet\models, .\yolo_lenet\vendor
git clone https://github.com/leejianping/ADNet.git .\yolo_lenet\vendor\ADNet
git -C .\yolo_lenet\vendor\ADNet checkout 8df3dd2989b7d96f3848377e6e770d4747d0f9bc
```

로더는 해당 소스의 `LENet_arch.py` 클래스와 `arch_util.py`의 `LayerNormFunction`·`LayerNorm2d`만 사용합니다. BasicSR 학습 환경 전체는 설치하지 않습니다. 다른 위치의 가중치는 `--model`, `--lenet-weights`로 지정할 수 있습니다.

기존 실험에 사용한 파일의 SHA-256:

```text
yolom_640_0.pt  59264547a8c6cc1f64329f301e4a5c55a4b0eb965e9e18344416441d60bd2804
LENet.pth       e3e7cb1512ecf84e3b597832bc71c3181db1642a42595eb0cb304c736bc192d5
```

## 3. 실행

입력 경로는 현재 명령을 실행하는 폴더 기준입니다. 모델·출력의 기본 경로는 `yolo_lenet/` 기준입니다.

```powershell
# 처음 30프레임으로 실행 확인
.\.venv-lenet\Scripts\python.exe .\yolo_lenet\run_video.py --video "video/연속촬영.mp4" --max-frames 30 --output "yolo_lenet/outputs/smoke"

# 전체 영상 처리
.\.venv-lenet\Scripts\python.exe .\yolo_lenet\run_video.py --video "video/연속촬영.mp4" --device cuda --output "yolo_lenet/outputs/full"

# CPU에서도 실행 가능
.\.venv-lenet\Scripts\python.exe .\yolo_lenet\run_video.py --video "video/연속촬영.mp4" --device cpu --max-frames 5 --output "yolo_lenet/outputs/cpu"
```

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--video` | 필수 | 입력 영상 |
| `--device` | `auto` | CUDA 사용 가능 시 GPU, 그 외 CPU |
| `--model` | `yolo_lenet/models/yolom_640_0.pt` | `1D`, `2D` 클래스가 있는 YOLO 모델 |
| `--lenet-weights` | `yolo_lenet/models/LENet.pth` | LENet 체크포인트 |
| `--output` | `yolo_lenet/outputs/run` | 새 결과 폴더 |
| `--start-frame` | `0` | 처리 시작 프레임, 0부터 계산 |
| `--max-frames` | `0` | 처리 수, 0은 끝까지 |
| `--imgsz` | `1280` | YOLO 입력 크기, 32의 양의 배수 |
| `--confidence` | `0.25` | 검출 신뢰도 |
| `--iou` | `0.7` | NMS IoU 임계값 |

기존 `frames.jsonl`이 있는 결과 폴더에는 덮어쓰지 않습니다. 재실행할 때 새 `--output`을 지정하세요. H.264 출력에는 가로·세로가 짝수인 입력 영상이 필요합니다. 원본 오디오는 MP4에 복사 가능한 경우 함께 저장하며, 오디오가 없는 영상도 처리합니다.

## 생성 파일

- `<입력 이름>_yolo_lenet.mp4`: 원본 해상도에서 검출·복원 영역과 읽은 값 표시.
- `<입력 이름>_original_vs_lenet.mp4`: 원본/복원 영상 및 최대 4개 영역의 원본·복원·디코더 입력 비교.
- `frames.jsonl`: 프레임 번호, 검출 영역, 복원 적용 여부, 디코딩 응답, 처리 시간.
- `decoded_observations.csv`: 응답이 나온 모든 관측 기록. 프레임 사이의 반복을 포함합니다.
- `decoded_crops/`, `frames/`: 응답 영역 및 비교 이미지.
- `summary.json`: 모델 해시, 실행 설정, 집계, 처리 속도, 출력 영상 검증 결과.
- `README.md`: 해당 실행의 결과 안내.

표시 색은 주황=읽기 실패, 초록=원본 디코딩 응답, 하늘색=복원 후 응답, 보라=6자 미만의 미확인 ITF 응답, 파랑=2D 검출입니다. 처리 속도는 실행 PC의 값이며 Jetson 성능을 나타내지 않습니다.

## 검증 기록

2026-11-19에 기존 로컬 영상의 짧은 구간으로 CPU와 CUDA 실행을 확인하고, 출력 MP4를 다시 디코딩해 프레임 수·해상도·FPS를 검증했습니다. CUDA의 2프레임 테스트에서는 1D 검출 16회와 LENet 이후 Code 128 응답 1회를 확인했습니다. 이 값은 실행 확인 결과이며 정확도 측정이 아닙니다.

1×1, 3×5, 8×8, 31×17 크롭에서도 CPU 복원 후 크기가 유지되는지 확인했습니다. 테스트 영상·가중치·생성 결과는 Git에서 제외합니다. 상세 실행 환경은 각 실행의 `summary.json`에 기록됩니다.

## 출처

- [BarBeR](https://github.com/Henvezz95/BarBeR): YOLO 바코드 검출 모델.
- [ADNet](https://github.com/leejianping/ADNet/tree/8df3dd2989b7d96f3848377e6e770d4747d0f9bc): LENet 아키텍처와 체크포인트 안내. 외부 소스는 원 저장소에서 별도로 준비합니다.
- [ZXing-C++](https://github.com/zxing-cpp/zxing-cpp): 1D 바코드 디코딩.
