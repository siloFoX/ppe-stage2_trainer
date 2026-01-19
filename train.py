#!/usr/bin/env python3
"""
Stage2 PPE Classification Model Training Script

Usage:
    poetry run python train.py --config train_config.yaml

    # 또는 CLI 인자로 오버라이드
    poetry run python train.py --config train_config.yaml --batch_size 64 --epochs 50
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import yaml

from dataset import (
    Stage2Dataset,
    collate_fn,
    get_class_weights,
    get_multi_head_balanced_sampler,
    HEADS,
)
from model import MultiHeadPPEClassifier, MultiHeadLoss


def get_transforms(config: dict):
    """학습/검증용 transforms 생성"""
    img_size = config.get("img_size", 384)

    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, val_transform


def compute_metrics(
    outputs: Dict[str, torch.Tensor],
    labels: Dict[str, torch.Tensor],
    masks: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, float]:
    """헤드별 정확도 계산"""
    metrics = {}

    for head in HEADS:
        logits = outputs[head]
        target = labels[head]

        pred = logits.argmax(dim=-1)

        if masks is not None and head in masks:
            mask = masks[head]
            valid = mask.sum().item()
            if valid > 0:
                correct = ((pred == target) & mask).sum().item()
                acc = correct / valid
            else:
                acc = 0.0
        else:
            # unknown (2) 제외
            valid_mask = target != 2
            valid = valid_mask.sum().item()
            if valid > 0:
                correct = ((pred == target) & valid_mask).sum().item()
                acc = correct / valid
            else:
                acc = 0.0

        metrics[f"{head}_acc"] = acc

    # 평균 정확도
    metrics["avg_acc"] = sum(metrics.values()) / len(metrics)

    return metrics


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    grad_accum_steps: int = 1,
) -> Dict[str, float]:
    """
    단일 에폭 학습

    Args:
        scaler: AMP GradScaler (None이면 FP32 학습)
        grad_accum_steps: gradient accumulation 스텝 수
    """
    model.train()

    total_loss = 0.0
    all_metrics = {f"{head}_acc": 0.0 for head in HEADS}
    all_metrics["avg_acc"] = 0.0
    num_batches = 0
    use_amp = scaler is not None

    pbar = tqdm(dataloader, desc="Training")
    for step, batch in enumerate(pbar):
        images = batch["image"].to(device)
        labels = {h: batch["labels"][h].to(device) for h in HEADS}
        masks = {h: batch["masks"][h].to(device) for h in HEADS} if "masks" in batch else None

        # AMP forward
        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(images)
            loss_dict = criterion(outputs, labels, masks)
            loss = loss_dict["loss"] / grad_accum_steps  # gradient accumulation 보정

        # Backward
        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # Optimizer step (grad_accum_steps마다)
        if (step + 1) % grad_accum_steps == 0:
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps  # 원래 스케일로 복원
        metrics = compute_metrics(outputs, labels, masks)
        for k, v in metrics.items():
            all_metrics[k] += v

        num_batches += 1
        pbar.set_postfix(loss=loss.item() * grad_accum_steps, acc=metrics["avg_acc"])

    # 평균 계산
    avg_loss = total_loss / num_batches
    for k in all_metrics:
        all_metrics[k] /= num_batches

    return {"loss": avg_loss, **all_metrics}


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> Dict[str, float]:
    """검증 (AMP 지원)"""
    model.eval()

    total_loss = 0.0
    all_metrics = {f"{head}_acc": 0.0 for head in HEADS}
    all_metrics["avg_acc"] = 0.0
    num_batches = 0

    for batch in tqdm(dataloader, desc="Validation"):
        images = batch["image"].to(device)
        labels = {h: batch["labels"][h].to(device) for h in HEADS}
        masks = {h: batch["masks"][h].to(device) for h in HEADS} if "masks" in batch else None

        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(images)
            loss_dict = criterion(outputs, labels, masks)

        total_loss += loss_dict["loss"].item()
        metrics = compute_metrics(outputs, labels, masks)
        for k, v in metrics.items():
            all_metrics[k] += v

        num_batches += 1

    # 평균 계산
    avg_loss = total_loss / num_batches
    for k in all_metrics:
        all_metrics[k] /= num_batches

    return {"loss": avg_loss, **all_metrics}


def main():
    parser = argparse.ArgumentParser(description="Train Stage2 PPE Classifier")
    parser.add_argument("--config", type=str, default="train_config.yaml",
                        help="설정 파일 경로")
    parser.add_argument("--data_root", type=str, default=None,
                        help="데이터 루트 (config 오버라이드)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="출력 디렉토리 (config 오버라이드)")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--use_amp", action="store_true",
                        help="Mixed precision training (FP16)")
    parser.add_argument("--grad_accum", type=int, default=None,
                        help="Gradient accumulation steps")
    parser.add_argument("--no_sampler", action="store_true",
                        help="Balanced sampler 비활성화 (기본: 사용)")
    args = parser.parse_args()

    # 설정 로드
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # CLI 오버라이드
    if args.data_root:
        config["data_root"] = args.data_root
    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.batch_size:
        config["batch_size"] = args.batch_size
    if args.epochs:
        config["epochs"] = args.epochs
    if args.lr:
        config["lr"] = args.lr
    if args.backbone:
        config["model"]["backbone"] = args.backbone
    if args.use_amp:
        config["use_amp"] = True
    if args.grad_accum:
        config["grad_accum_steps"] = args.grad_accum
    if args.no_sampler:
        config["use_balanced_sampler"] = False

    # 출력 디렉토리 생성
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(config.get("output_dir", "./output")) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    # 설정 저장
    with open(output_dir / "config.yaml", "w") as f:
        yaml.dump(config, f)

    print(f"Output directory: {output_dir}")
    print(f"Config: {json.dumps(config, indent=2)}")

    # 디바이스
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Transforms
    train_transform, val_transform = get_transforms(config)

    # 데이터셋
    data_root = config["data_root"]
    train_dataset = Stage2Dataset(data_root, split="train", transform=train_transform)
    val_dataset = Stage2Dataset(data_root, split="val", transform=val_transform)

    # DataLoader
    batch_size = config.get("batch_size", 32)
    num_workers = config.get("num_workers", 4)
    use_balanced_sampler = config.get("use_balanced_sampler", True)
    oversample_factor = config.get("oversample_factor", 5.0)

    # 밸런싱 샘플러 (not_worn 오버샘플링)
    if use_balanced_sampler:
        train_sampler = get_multi_head_balanced_sampler(
            data_root, split="train", oversample_factor=oversample_factor
        )
        print(f"Using balanced sampler (oversample_factor={oversample_factor})")
        shuffle = False  # sampler 사용 시 shuffle=False
    else:
        train_sampler = None
        shuffle = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # 모델
    model_config = config.get("model", {})
    model = MultiHeadPPEClassifier(
        backbone=model_config.get("backbone", "efficientnet_b0"),
        num_classes=model_config.get("num_classes", 2),
        pretrained=model_config.get("pretrained", True),
        dropout=model_config.get("dropout", 0.2),
    )
    model = model.to(device)

    # 클래스 가중치
    if config.get("use_class_weights", True):
        class_weights = get_class_weights(data_root, split="train")
        class_weights = {h: w.to(device) for h, w in class_weights.items()}
        print(f"Class weights: {class_weights}")
    else:
        class_weights = None

    # 손실 함수
    criterion = MultiHeadLoss(class_weights=class_weights)

    # Optimizer
    lr = config.get("lr", 1e-4)
    weight_decay = config.get("weight_decay", 0.01)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Scheduler
    epochs = config.get("epochs", 30)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    # AMP (Mixed Precision)
    use_amp = config.get("use_amp", False)
    if use_amp and device.type == "cuda":
        scaler = torch.cuda.amp.GradScaler()
        print("Using AMP (Mixed Precision)")
    else:
        scaler = None
        if use_amp:
            print("Warning: AMP requires CUDA, falling back to FP32")

    # Gradient Accumulation
    grad_accum_steps = config.get("grad_accum_steps", 1)
    if grad_accum_steps > 1:
        print(f"Using gradient accumulation (steps={grad_accum_steps})")
        print(f"Effective batch size: {batch_size * grad_accum_steps}")

    # 학습 루프
    best_val_acc = 0.0
    history = []

    for epoch in range(1, epochs + 1):
        print(f"\n=== Epoch {epoch}/{epochs} ===")

        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler=scaler, grad_accum_steps=grad_accum_steps
        )
        val_metrics = validate(model, val_loader, criterion, device, use_amp=use_amp)

        scheduler.step()

        # 로깅
        print(f"Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['avg_acc']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['avg_acc']:.4f}")
        for head in HEADS:
            print(f"  {head}: train={train_metrics[f'{head}_acc']:.4f}, val={val_metrics[f'{head}_acc']:.4f}")

        # 히스토리 저장
        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "lr": scheduler.get_last_lr()[0],
        })

        # 최고 성능 모델 저장
        if val_metrics["avg_acc"] > best_val_acc:
            best_val_acc = val_metrics["avg_acc"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "config": config,
            }, output_dir / "best_model.pth")
            print(f"  -> Saved best model (acc: {best_val_acc:.4f})")

        # 마지막 모델 저장
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_metrics": val_metrics,
            "config": config,
        }, output_dir / "last_model.pth")

    # 히스토리 저장
    with open(output_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n=== Training Complete ===")
    print(f"Best Val Accuracy: {best_val_acc:.4f}")
    print(f"Output saved to: {output_dir}")


if __name__ == "__main__":
    main()
