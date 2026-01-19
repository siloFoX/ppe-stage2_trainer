# Stage2 PPE Classification Trainer

Stage2 PPE 분류 모델 학습을 위한 패키지

---

## 전체 워크플로우

```
[로컬 서버]                      [AWS]
┌─────────────────┐             ┌─────────────────┐
│ stage2_builder  │             │ stage2_trainer  │
│ (데이터 전처리)  │             │ (모델 학습)      │
└────────┬────────┘             └────────┬────────┘
         │                               │
         ▼                               ▼
┌─────────────────┐             ┌─────────────────┐
│ Stage2 Dataset  │ ──S3 업로드→ │ S3 다운로드     │
│ crops/ labels/  │             │ → 학습 시작     │
└─────────────────┘             └─────────────────┘
```

---

## 파일 구조

```
stage2_trainer/
├── upload_to_s3.py     # 로컬 → S3 업로드 (로컬에서 실행)
├── download_from_s3.py # S3 → EC2 다운로드 (AWS에서 실행)
├── dataset.py          # PyTorch Dataset
├── model.py            # 멀티헤드 분류 모델
├── train.py            # 학습 스크립트
├── train_config.yaml   # 학습 설정
├── pyproject.toml      # Poetry 설정
└── README.md
```

---

## 1. 로컬 서버 (데이터 업로드)

### 1.1 설치

```bash
cd stage2_trainer
poetry install
```

### 1.2 S3 업로드

```bash
# AWS 자격증명 설정
export AWS_ACCESS_KEY_ID="..."
export AWS_SECRET_ACCESS_KEY="..."
export AWS_DEFAULT_REGION="ap-northeast-2"

# 업로드
poetry run python upload_to_s3.py \
    --dataset_root ../stage2_dataset \
    --bucket arps-training \
    --prefix stage2/ppe_v1
```

### 업로드 옵션

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--dataset_root` | Stage2 데이터셋 경로 | 필수 |
| `--bucket` | S3 버킷 이름 | 필수 |
| `--prefix` | S3 prefix | stage2/ppe |
| `--workers` | 병렬 업로드 수 | 8 |
| `--profile` | AWS 프로필 | None |

### S3 버전 관리 규칙 (권장)

실험 재현을 위해 prefix를 버전별로 분리하세요:

```bash
# 권장 패턴
s3://bucket/stage2/{dataset_version}/{build_hash}/
# 예:
s3://arps-training/stage2/v1.0/abc123/

# train_config.yaml에도 기록
dataset_version: "v1.0"
build_hash: "abc123"  # 또는 빌드 시각
```

---

## 2. AWS EC2/SageMaker (학습)

### 2.1 EC2 인스턴스 준비

```bash
# 권장 인스턴스 (Stage2 학습 기준)
#
# [최소 권장] g5.xlarge (A10G 24GB, $1.006/hr)
#   - batch_size=32, AMP 사용 시 가능
#   - 대규모 데이터셋에서는 I/O 병목 가능
#
# [권장] g5.2xlarge (A10G 24GB + 더 많은 vCPU/메모리, $1.212/hr)
#   - batch_size=64, AMP 사용 권장
#
# [대규모 학습] p4d.24xlarge (A100 40GB x8) 또는 p5.48xlarge (H100 x8)
#   - 수십만 샘플 이상 학습 시
#
# ⚠️ g4dn (T4 16GB)은 비권장
#   - AMP 불안정, 배치 크기 제약, 속도 느림

# CUDA 환경 확인
nvidia-smi
```

### 2.2 설치

```bash
# Poetry 설치
curl -sSL https://install.python-poetry.org | python3 -

# stage2_trainer 클론 또는 복사
git clone <repo> && cd stage2_trainer
poetry install
```

### 2.3 데이터 다운로드

```bash
# 기본 (캐시 모드: 이미 다운로드된 파일은 스킵)
poetry run python download_from_s3.py \
    --bucket arps-training \
    --prefix stage2/ppe_v1 \
    --output_root ./data

# 강제 재다운로드 (전체 덮어쓰기)
poetry run python download_from_s3.py \
    --bucket arps-training \
    --prefix stage2/ppe_v1 \
    --output_root ./data \
    --force
```

**캐시 정책**: 기본적으로 이미 존재하는 파일은 스킵합니다. 재학습/재시작 시 S3 비용과 시간을 절약합니다.

### 2.4 학습 실행

```bash
# 기본 설정으로 학습 (AMP + balanced sampler 활성화됨)
poetry run python train.py --config train_config.yaml

# CLI 인자로 오버라이드
poetry run python train.py \
    --config train_config.yaml \
    --data_root ./data \
    --batch_size 64 \
    --epochs 50 \
    --backbone convnext_tiny \
    --use_amp \
    --grad_accum 2
```

### 학습 옵션

| 옵션 | 설명 | config 키 |
|------|------|-----------|
| `--data_root` | 데이터 경로 | data_root |
| `--output_dir` | 출력 경로 | output_dir |
| `--batch_size` | 배치 크기 | batch_size |
| `--epochs` | 에폭 수 | epochs |
| `--lr` | 학습률 | lr |
| `--backbone` | timm 모델 | model.backbone |
| `--use_amp` | Mixed precision (FP16) | use_amp |
| `--grad_accum N` | Gradient accumulation | grad_accum_steps |
| `--no_sampler` | Balanced sampler 비활성화 | use_balanced_sampler |

---

## 3. 모델 아키텍처

```
┌─────────────────────────────────────────────────┐
│               Input (384x384x3)                 │
└────────────────────┬────────────────────────────┘
                     ▼
┌─────────────────────────────────────────────────┐
│           timm Backbone (EfficientNet)          │
│                  → [B, 1280]                    │
└────────────────────┬────────────────────────────┘
                     ▼
         ┌───────────┼───────────┐
         ▼           ▼           ▼
    ┌─────────┐ ┌─────────┐ ┌─────────┐
    │ Helmet  │ │  Belt   │ │  Shoes  │
    │ [B, 2]  │ │ [B, 2]  │ │ [B, 2]  │
    └─────────┘ └─────────┘ └─────────┘
        │           │           │
        ▼           ▼           ▼
   worn/not_worn worn/not_worn worn/not_worn
```

### 지원 백본

| 모델 | 파라미터 | 특징 |
|------|----------|------|
| efficientnet_b0 | 5.3M | 경량, 빠름 (기본) |
| convnext_tiny | 28.6M | 최신, 높은 정확도 |
| resnet50 | 25.6M | 안정적 |
| mobilenetv3_large | 5.4M | 모바일용 |

---

## 4. 학습 설정 (train_config.yaml)

```yaml
# 데이터
data_root: ./data
output_dir: ./output

# 모델
model:
  backbone: efficientnet_b0
  num_classes: 2
  pretrained: true
  dropout: 0.2

# 학습
epochs: 30
batch_size: 32
lr: 0.0001
weight_decay: 0.01
img_size: 384
use_class_weights: true  # not_worn 희소 보정
```

---

## 5. 출력 구조

```
output/20250119_123456/
├── config.yaml         # 학습 설정 백업
├── best_model.pth      # 최고 성능 체크포인트
├── last_model.pth      # 마지막 체크포인트
└── history.json        # 학습 히스토리
```

### 체크포인트 로드

```python
import torch
from model import MultiHeadPPEClassifier

checkpoint = torch.load("output/.../best_model.pth")
config = checkpoint["config"]

model = MultiHeadPPEClassifier(
    backbone=config["model"]["backbone"],
    num_classes=config["model"]["num_classes"],
)
model.load_state_dict(checkpoint["model_state_dict"])
```

---

## 6. unknown 처리

### 학습 시
- `unknown` 라벨은 loss 계산에서 제외 (mask_loss)
- 실제 분류는 `worn` (0) / `not_worn` (1) 2개 클래스만

### 추론 시
```python
# model.predict()에서 threshold 적용
predictions = model.predict(images, threshold=0.5)
# max_prob < 0.5 → unknown (2) 반환
```

---

## 7. 학습 후 모델 배포

학습 완료 후 best_model.pth를 S3에 업로드하거나, 직접 추론 서버로 전송:

```bash
# S3 업로드
aws s3 cp output/best_model.pth s3://arps-training/models/ppe_classifier_v1.pth

# 또는 scp로 직접 전송
scp output/best_model.pth user@server:/path/to/models/
```

---

## 8. 대규모 데이터셋 고려사항

### 파일 수가 많을 때 (수십만 개 이상)

현재 구조 (`crops/*.jpg`)는 파일 수가 많아지면 성능이 저하될 수 있습니다:
- 파일 시스템 오버헤드
- DataLoader 병목

**대안 (향후 고려):**
- WebDataset (tar 샤딩)
- LMDB 포맷
- HuggingFace datasets

현재 구현은 **수만 개 샘플까지** 효율적으로 처리됩니다. 수십만 개 이상일 경우 포맷 변환을 고려하세요.

### 권장 다운로드 순서 (비용 최적화)

1. **라벨 전체 선스캔** → not_worn 밀도 파악
2. **not_worn 밀도 높은 카테고리 우선** (예: 주차장)
3. **Stage2 빌드 → 통계 확인**
4. **부족하면 추가 카테고리** (예: 공동주택)

이 순서가 다운로드/스토리지 비용을 크게 줄입니다.
