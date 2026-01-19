"""
Stage2 PPE Multi-Head Classification Model

timm backbone + 3개 분류 헤드 (helmet, belt, shoes)
"""

from typing import Dict, Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


HEADS = ["helmet", "belt", "shoes"]


class MultiHeadPPEClassifier(nn.Module):
    """
    멀티헤드 PPE 분류 모델

    Args:
        backbone: timm 모델 이름 (예: "efficientnet_b0", "convnext_tiny")
        num_classes: 각 헤드의 출력 클래스 수 (기본: 2 = worn/not_worn)
        pretrained: 사전학습 가중치 사용 여부
        dropout: 드롭아웃 비율
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()

        # Backbone
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,  # feature extractor만
        )
        feature_dim = self.backbone.num_features

        # 분류 헤드들
        self.heads = nn.ModuleDict()
        for head in HEADS:
            self.heads[head] = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(feature_dim, num_classes),
            )

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: [B, C, H, W] 입력 이미지

        Returns:
            각 헤드별 logits {head: [B, num_classes]}
        """
        features = self.backbone(x)  # [B, feature_dim]

        outputs = {}
        for head in HEADS:
            outputs[head] = self.heads[head](features)

        return outputs

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> Dict[str, torch.Tensor]:
        """
        추론용 예측

        Args:
            x: 입력 이미지
            threshold: unknown 판정 임계값 (최대 확률이 이보다 낮으면 unknown)

        Returns:
            각 헤드별 예측 {head: [B]} (0=worn, 1=not_worn, 2=unknown)
        """
        logits = self.forward(x)

        predictions = {}
        for head in HEADS:
            probs = F.softmax(logits[head], dim=-1)  # [B, 2]
            max_probs, pred_classes = probs.max(dim=-1)  # [B]

            # confidence가 낮으면 unknown (2)
            pred_classes = torch.where(
                max_probs < threshold,
                torch.full_like(pred_classes, 2),  # unknown
                pred_classes,
            )
            predictions[head] = pred_classes

        return predictions


class MultiHeadLoss(nn.Module):
    """
    멀티헤드 손실 함수

    unknown 마스킹 + 클래스 가중치 지원
    """

    def __init__(
        self,
        class_weights: Optional[Dict[str, torch.Tensor]] = None,
        head_weights: Optional[Dict[str, float]] = None,
    ):
        """
        Args:
            class_weights: 각 헤드별 클래스 가중치 {head: [w_worn, w_not_worn]}
            head_weights: 각 헤드별 손실 가중치 {head: weight}
        """
        super().__init__()

        self.class_weights = class_weights or {}
        self.head_weights = head_weights or {head: 1.0 for head in HEADS}

        # CrossEntropy (reduction='none'으로 마스킹 지원)
        self.criterions = nn.ModuleDict()
        for head in HEADS:
            weight = self.class_weights.get(head, None)
            self.criterions[head] = nn.CrossEntropyLoss(
                weight=weight,
                reduction="none",
                ignore_index=2,  # unknown (2) 무시
            )

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor],
        masks: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            outputs: 모델 출력 {head: [B, num_classes]}
            labels: 타겟 라벨 {head: [B]} (0=worn, 1=not_worn, 2=unknown)
            masks: unknown 마스크 {head: [B]} (True = 유효한 라벨)

        Returns:
            {"loss": total_loss, "losses": {head: loss}, "head_losses": {head: loss}}
        """
        losses = {}
        total_loss = 0.0

        for head in HEADS:
            logits = outputs[head]
            target = labels[head]

            # unknown (2)인 샘플 마스킹
            if masks is not None and head in masks:
                mask = masks[head]
                valid_count = mask.sum()

                if valid_count > 0:
                    # 마스크된 샘플만 손실 계산
                    loss = self.criterions[head](logits, target)
                    loss = (loss * mask.float()).sum() / valid_count
                else:
                    loss = torch.tensor(0.0, device=logits.device)
            else:
                loss = self.criterions[head](logits, target).mean()

            losses[head] = loss
            total_loss = total_loss + self.head_weights[head] * loss

        return {
            "loss": total_loss,
            "losses": losses,
        }


def create_model(config: dict) -> MultiHeadPPEClassifier:
    """설정에서 모델 생성"""
    return MultiHeadPPEClassifier(
        backbone=config.get("backbone", "efficientnet_b0"),
        num_classes=config.get("num_classes", 2),
        pretrained=config.get("pretrained", True),
        dropout=config.get("dropout", 0.2),
    )
