"""在测试集上评估模型：总/每类准确率、混淆矩阵、误分类样本分析。

用法：
    python src/evaluate.py --ckpt results/checkpoints/se_resnet18_strong.pt --tag se_resnet18_strong
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

from data import CLASSES, CLASSES_CN, get_test_set
from models import build_model
from utils import denormalize, setup_matplotlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "results", "figures")
MET_DIR = os.path.join(ROOT, "results", "metrics")


@torch.no_grad()
def predict(model, loader, device):
    all_probs, all_targets = [], []
    model.eval()
    for images, targets in loader:
        images = images.to(device)
        probs = model(images).softmax(1)
        all_probs.append(probs.cpu())
        all_targets.append(targets)
    return torch.cat(all_probs), torch.cat(all_targets)


def plot_confusion_matrix(cm, tag, normalize=False):
    if normalize:
        show = cm / cm.sum(axis=1, keepdims=True)
        name = "confusion_matrix_norm"
        fmt = ".2f"
        title = "归一化混淆矩阵"
    else:
        show = cm
        name = "confusion_matrix"
        fmt = "d"
        title = "混淆矩阵（测试集，共 10000 张）"

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(show, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = [f"{en}\n{cn}" for en, cn in zip(CLASSES, CLASSES_CN)]
    ax.set_xticks(range(10), ticks, fontsize=7)
    ax.set_yticks(range(10), ticks, fontsize=7)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title)
    thresh = show.max() / 2.0
    for i in range(10):
        for j in range(10):
            ax.text(j, i, format(show[i, j], fmt), ha="center", va="center", fontsize=6.5,
                    color="white" if show[i, j] > thresh else "black")
    fig.savefig(os.path.join(FIG_DIR, f"{name}_{tag}.png"))
    plt.close(fig)


def plot_per_class(per_class, tag, acc):
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    x = np.arange(10)
    bars = ax.bar(x, np.array(per_class) * 100, color="#4C78A8", width=0.65)
    ax.axhline(acc * 100, color="#E45756", linestyle="--", linewidth=1.2,
               label=f"总体准确率 {acc*100:.2f}%")
    ax.set_xticks(x, [f"{en}\n{cn}" for en, cn in zip(CLASSES, CLASSES_CN)], fontsize=7.5)
    ax.set_ylabel("准确率 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("各类别测试准确率")
    ax.legend(loc="lower right", fontsize=8)
    for b, v in zip(bars, per_class):
        ax.text(b.get_x() + b.get_width() / 2, v * 100 + 1.2, f"{v*100:.1f}",
                ha="center", fontsize=7)
    fig.savefig(os.path.join(FIG_DIR, f"per_class_acc_{tag}.png"))
    plt.close(fig)


def plot_misclassified(test_set, probs, targets, tag, n=16, only_confident=True):
    preds = probs.argmax(1)
    wrong = (preds != targets).nonzero(as_tuple=True)[0]
    conf = probs[wrong, preds[wrong]]
    if only_confident:
        order = torch.argsort(conf, descending=True)[:n]
    else:
        order = torch.randperm(len(wrong))[:n]
    idx = wrong[order]

    cols, rows = 8, 2
    fig, axes = plt.subplots(rows, cols, figsize=(13, 4.4))
    for ax, i in zip(axes.ravel(), idx.tolist()):
        img = denormalize(test_set[i][0])
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(f"真实: {CLASSES_CN[targets[i]]}\n预测: {CLASSES_CN[preds[i]]} "
                     f"({probs[i, preds[i]]*100:.0f}%)", fontsize=7.5, color="#B22222")
    fig.suptitle("高置信度误分类样本（标题为真实/预测类别及预测置信度）", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"misclassified_{tag}.png"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(MET_DIR, exist_ok=True)
    setup_matplotlib()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    tag = args.tag or os.path.splitext(os.path.basename(args.ckpt))[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(ckpt["config"]["model"]).to(device)
    model.load_state_dict(ckpt["model"])

    test_set = get_test_set()
    from torch.utils.data import DataLoader
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    probs, targets = predict(model, test_loader, device)
    preds = probs.argmax(1)
    acc = (preds == targets).float().mean().item()

    cm = confusion_matrix(targets.numpy(), preds.numpy(), labels=list(range(10)))
    per_class = cm.diagonal() / cm.sum(axis=1)
    f1 = f1_score(targets.numpy(), preds.numpy(), average="macro")

    # 统计最容易混淆的类别对
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = []
    for i in range(10):
        for j in range(10):
            if i != j and off[i, j] > 0:
                pairs.append((int(off[i, j]), CLASSES_CN[i], CLASSES_CN[j]))
    pairs.sort(reverse=True)

    metrics = {
        "tag": tag,
        "model": ckpt["config"]["model"],
        "epoch": ckpt["epoch"],
        "val_acc": ckpt["val_acc"],
        "test_acc": acc,
        "macro_f1": f1,
        "per_class_acc": {CLASSES[i]: float(per_class[i]) for i in range(10)},
        "confusion_pairs": pairs[:10],
        "confusion_matrix": cm.tolist(),
    }
    with open(os.path.join(MET_DIR, f"{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    plot_confusion_matrix(cm, tag)
    plot_confusion_matrix(cm, tag, normalize=True)
    plot_per_class(per_class, tag, acc)
    plot_misclassified(test_set, probs, targets, tag)

    print(f"[{tag}] 测试准确率 {acc*100:.2f}% | Macro-F1 {f1*100:.2f}%")
    for name, v in zip(CLASSES_CN, per_class):
        print(f"  {name}: {v*100:.2f}%")
    print("最常见混淆（真实->预测）:", pairs[:5])


if __name__ == "__main__":
    main()
