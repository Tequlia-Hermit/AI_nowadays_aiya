"""训练脚本：CIFAR-10 图像分类。

用法示例：
    python src/train.py --model se_resnet18 --aug strong --epochs 60 --tag se_resnet18_strong
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR

from data import get_loaders
from models import build_model, count_parameters

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(ROOT, "results", "checkpoints")
HIST_DIR = os.path.join(ROOT, "results", "history")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_scheduler(optimizer, epochs: int, warmup_epochs: int):
    """线性 warmup + 余弦退火。"""
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / max(warmup_epochs, 1)
        progress = (epoch - warmup_epochs) / max(epochs - warmup_epochs, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, targets in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        outputs = model(images)
        total_loss += criterion(outputs, targets).item() * targets.size(0)
        correct += (outputs.argmax(1) == targets).sum().item()
        total += targets.size(0)
    return total_loss / total, correct / total


def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, targets in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            outputs = model(images)
            loss = criterion(outputs, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * targets.size(0)
        correct += (outputs.argmax(1) == targets).sum().item()
        total += targets.size(0)
    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 训练")
    parser.add_argument("--model", default="se_resnet18",
                        choices=["baseline", "resnet18", "se_resnet18"])
    parser.add_argument("--aug", default="strong", choices=["none", "basic", "strong"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=20,
                        help="验证集准确率连续多少个 epoch 不提升则早停")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="se_resnet18_strong")
    args = parser.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(HIST_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    train_loader, val_loader, _ = get_loaders(
        batch_size=args.batch_size, num_workers=args.num_workers,
        augment=args.aug, seed=args.seed)

    model = build_model(args.model).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=args.weight_decay, nesterov=True)
    scheduler = get_scheduler(optimizer, args.epochs, args.warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    print(f"[{args.tag}] model={args.model} params={count_parameters(model)/1e6:.2f}M "
          f"aug={args.aug} epochs={args.epochs} device={device}")

    history = {
        "config": vars(args),
        "epochs": [],
        "best_val_acc": 0.0,
        "best_epoch": 0,
        "train_time": 0.0,
    }
    best_acc, best_epoch, bad_epochs = 0.0, 0, 0
    start = time.time()

    for epoch in range(args.epochs):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        dt = time.time() - t0

        history["epochs"].append({
            "epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc, "lr": lr, "time": dt,
        })
        print(f"epoch {epoch+1:3d}/{args.epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} "
              f"| val loss {val_loss:.4f} acc {val_acc:.4f} | lr {lr:.4f} | {dt:.1f}s", flush=True)

        if val_acc > best_acc:
            best_acc, best_epoch, bad_epochs = val_acc, epoch + 1, 0
            torch.save({"model": model.state_dict(), "config": vars(args),
                        "epoch": epoch + 1, "val_acc": val_acc},
                       os.path.join(CKPT_DIR, f"{args.tag}.pt"))
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"验证集准确率连续 {args.patience} 个 epoch 未提升，提前停止。")
                break

    history["best_val_acc"] = best_acc
    history["best_epoch"] = best_epoch
    history["train_time"] = time.time() - start
    with open(os.path.join(HIST_DIR, f"{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"[{args.tag}] 最佳验证准确率 {best_acc:.4f} (epoch {best_epoch})，"
          f"总训练时间 {history['train_time']/60:.1f} min")


if __name__ == "__main__":
    main()
