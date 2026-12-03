"""绘制训练曲线：单个实验的 loss/accuracy 曲线与多模型对比曲线。"""
import argparse
import json
import os

import matplotlib.pyplot as plt

from utils import setup_matplotlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIST_DIR = os.path.join(ROOT, "results", "history")
FIG_DIR = os.path.join(ROOT, "results", "figures")


def load_history(tag):
    with open(os.path.join(HIST_DIR, f"{tag}.json"), encoding="utf-8") as f:
        return json.load(f)


def plot_single(tag, label=None):
    h = load_history(tag)
    ep = [e["epoch"] for e in h["epochs"]]
    tr_loss = [e["train_loss"] for e in h["epochs"]]
    va_loss = [e["val_loss"] for e in h["epochs"]]
    tr_acc = [e["train_acc"] * 100 for e in h["epochs"]]
    va_acc = [e["val_acc"] * 100 for e in h["epochs"]]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(ep, tr_loss, label="训练损失")
    axes[0].plot(ep, va_loss, label="验证损失")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("损失")
    axes[0].set_title("损失曲线")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ep, tr_acc, label="训练准确率")
    axes[1].plot(ep, va_acc, label="验证准确率")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("准确率 (%)")
    axes[1].set_title("准确率曲线")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(label or f"训练过程（{tag}）")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"curves_{tag}.png"))
    plt.close(fig)
    print(f"已保存 curves_{tag}.png")


def plot_comparison(runs: dict):
    """runs: {tag: label}"""
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for tag, label in runs.items():
        h = load_history(tag)
        ax.plot([e["epoch"] for e in h["epochs"]],
                [e["val_acc"] * 100 for e in h["epochs"]], label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("验证准确率 (%)")
    ax.set_title("不同模型验证准确率对比")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(FIG_DIR, "comparison_val_acc.png"))
    plt.close(fig)
    print("已保存 comparison_val_acc.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tags", nargs="+", required=True)
    args = parser.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_matplotlib()
    labels = {
        "baseline_basic": "基线 CNN",
        "resnet18_basic": "ResNet18",
        "se_resnet18_basic": "SE-ResNet18（基础增强）",
        "se_resnet18_strong": "SE-ResNet18（强增强）",
    }
    for t in args.tags:
        plot_single(t)
    plot_comparison({t: labels.get(t, t) for t in args.tags if
                     os.path.exists(os.path.join(HIST_DIR, f"{t}.json"))})
