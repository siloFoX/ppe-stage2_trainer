"""
Stage2 PPE Classification Dataset

Parquet 라벨 + crop 이미지를 로드하는 PyTorch Dataset
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


# 라벨 인코딩
LABEL_ENCODING = {
    "worn": 0,
    "not_worn": 1,
    "unknown": 2,
}

HEADS = ["helmet", "belt", "shoes"]


class Stage2Dataset(Dataset):
    """
    Stage2 PPE Classification Dataset

    Args:
        data_root: 데이터셋 루트 경로 (crops/, labels/ 포함)
        split: "train" 또는 "val"
        transform: torchvision transforms
        unknown_mask: True면 unknown 라벨에 대해 마스크 반환
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        transform=None,
        unknown_mask: bool = True,
    ):
        self.data_root = Path(data_root)
        self.split = split
        self.transform = transform
        self.unknown_mask = unknown_mask

        # 라벨 로드
        label_path = self.data_root / "labels" / f"{split}.parquet"
        if not label_path.exists():
            raise FileNotFoundError(f"Label file not found: {label_path}")

        self.df = pd.read_parquet(label_path)
        self.crops_dir = self.data_root / "crops" / split

        # 이미지 파일 존재 확인
        valid_indices = []
        for idx, row in self.df.iterrows():
            img_path = self.crops_dir / f"{row['sample_id']}.jpg"
            if img_path.exists():
                valid_indices.append(idx)

        if len(valid_indices) < len(self.df):
            print(f"Warning: {len(self.df) - len(valid_indices)} images not found")
            self.df = self.df.loc[valid_indices].reset_index(drop=True)

        print(f"Loaded {len(self.df)} samples for {split}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]

        # 이미지 로드
        img_path = self.crops_dir / f"{row['sample_id']}.jpg"
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)
        else:
            # 기본 변환: PIL -> Tensor
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

        # 라벨 인코딩
        labels = {}
        masks = {}

        for head in HEADS:
            label_str = row.get(head, "unknown")
            label_idx = LABEL_ENCODING.get(label_str, LABEL_ENCODING["unknown"])
            labels[head] = torch.tensor(label_idx, dtype=torch.long)

            # unknown 마스크 (True = loss 계산에 포함)
            if self.unknown_mask:
                masks[head] = torch.tensor(label_str != "unknown", dtype=torch.bool)

        result = {
            "image": image,
            "labels": labels,
            "sample_id": row["sample_id"],
        }

        if self.unknown_mask:
            result["masks"] = masks

        return result


def get_class_weights(data_root: str, split: str = "train") -> Dict[str, torch.Tensor]:
    """
    클래스 불균형 보정을 위한 가중치 계산

    Returns:
        각 head별 클래스 가중치 텐서 (worn, not_worn 2개 클래스용)
    """
    label_path = Path(data_root) / "labels" / f"{split}.parquet"
    df = pd.read_parquet(label_path)

    weights = {}

    for head in HEADS:
        counts = df[head].value_counts()
        worn_count = counts.get("worn", 0)
        not_worn_count = counts.get("not_worn", 0)

        total = worn_count + not_worn_count
        if total == 0:
            weights[head] = torch.tensor([1.0, 1.0])
        else:
            # 역빈도 가중치
            w_worn = total / (2 * worn_count) if worn_count > 0 else 1.0
            w_not_worn = total / (2 * not_worn_count) if not_worn_count > 0 else 1.0
            weights[head] = torch.tensor([w_worn, w_not_worn])

    return weights


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """커스텀 collate 함수"""
    images = torch.stack([item["image"] for item in batch])

    labels = {head: torch.stack([item["labels"][head] for item in batch]) for head in HEADS}

    result = {
        "image": images,
        "labels": labels,
        "sample_ids": [item["sample_id"] for item in batch],
    }

    if "masks" in batch[0]:
        masks = {head: torch.stack([item["masks"][head] for item in batch]) for head in HEADS}
        result["masks"] = masks

    return result


def get_balanced_sampler(
    data_root: str,
    split: str = "train",
    target_head: str = "helmet",
    oversample_factor: float = 5.0,
) -> torch.utils.data.WeightedRandomSampler:
    """
    not_worn 샘플을 오버샘플링하는 WeightedRandomSampler 생성

    Args:
        data_root: 데이터셋 루트 경로
        split: "train" 또는 "val"
        target_head: 밸런싱 기준 헤드 (기본: helmet)
        oversample_factor: not_worn 오버샘플링 배율 (기본: 5x)

    Returns:
        WeightedRandomSampler
    """
    label_path = Path(data_root) / "labels" / f"{split}.parquet"
    df = pd.read_parquet(label_path)

    # 샘플별 가중치 계산
    weights = []
    for _, row in df.iterrows():
        label = row.get(target_head, "unknown")
        if label == "not_worn":
            # not_worn은 oversample_factor 배 가중치
            weights.append(oversample_factor)
        elif label == "worn":
            weights.append(1.0)
        else:
            # unknown도 학습에 포함 (다른 헤드에서 유효할 수 있음)
            weights.append(1.0)

    weights = torch.tensor(weights, dtype=torch.float)

    # replacement=True로 오버샘플링 허용
    sampler = torch.utils.data.WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )

    return sampler


def get_multi_head_balanced_sampler(
    data_root: str,
    split: str = "train",
    oversample_factor: float = 5.0,
) -> torch.utils.data.WeightedRandomSampler:
    """
    모든 헤드의 not_worn을 고려한 밸런싱 샘플러

    샘플에 하나라도 not_worn이 있으면 오버샘플링

    Args:
        data_root: 데이터셋 루트 경로
        split: "train" 또는 "val"
        oversample_factor: not_worn 오버샘플링 배율

    Returns:
        WeightedRandomSampler
    """
    label_path = Path(data_root) / "labels" / f"{split}.parquet"
    df = pd.read_parquet(label_path)

    weights = []
    for _, row in df.iterrows():
        # 어느 헤드든 not_worn이 있으면 오버샘플링
        has_not_worn = any(row.get(head, "unknown") == "not_worn" for head in HEADS)
        if has_not_worn:
            weights.append(oversample_factor)
        else:
            weights.append(1.0)

    weights = torch.tensor(weights, dtype=torch.float)

    sampler = torch.utils.data.WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )

    return sampler
