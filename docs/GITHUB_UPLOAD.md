# GitHub 업로드 안내

업로드 대상은 **`barcode_detection_publish` 폴더 안의 Git 저장소**입니다. 상위 `Barcode` 작업 폴더 전체를 올리지 않습니다.

현재 로컬 연결 정보:

```text
origin: https://github.com/relink-79/barcode_detection.git
branch: cho
```

## 포함하는 파일

- 웹캠·영상 스캐너와 기존 모델 다운로드 테스트.
- Grounding DINO 검출·프로파일링 코드.
- 최신 YOLO + LENet 영상 처리 코드, 별도 의존성 목록, 모델 준비 안내.
- README, `.gitignore`, `.gitattributes`.
- 이미 Git에서 추적 중인 책장 사진 5개와 영상 1개.

## 제외하는 파일

`.venv*`, 캐시, 모델 가중치, `models/`, `weights/`, `output/`, `outputs/`, `results/`, `yolo_lenet/vendor/`, 새 촬영 영상, 압축 파일, `.env`.

Git은 이미 추적 중인 샘플을 `.gitignore`로 숨기지 않습니다. 기존 샘플은 그대로 유지되며, 상위 폴더의 원본 영상·모델·실험 결과는 복사하지 않았습니다.

## 변경 검토와 업로드

아래 명령은 상위 `Barcode` 작업 폴더에서 시작합니다. 이미 저장소 안에 있다면 첫 `Set-Location`은 생략합니다.

```powershell
Set-Location .\barcode_detection_publish
git status --short
git diff --stat
git diff --check

# 새 모듈까지 포함해 업로드할 파일 확인
git add --dry-run .

# 검토한 변경을 현재 cho 브랜치에 커밋·푸시
git add .
git diff --cached --stat
git commit -m "Organize barcode detection and add YOLO LENet video pipeline"
git push origin cho
```

상위 폴더의 `git init`, `git add -f`는 필요하지 않습니다. 모델은 README의 출처에서 따로 준비하고, 실행 결과는 자동 제외되는 결과 폴더에 저장합니다.
