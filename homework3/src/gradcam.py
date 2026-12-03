"""Grad-CAM 可视化：展示模型关注的区域。

用法：
    python src/gradcam.py --ckpt results/checkpoints/se_resnet18_strong.pt --tag se_resnet18_strong
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from data import CLASSES, CLASSES_CN, get_test_set
from models import build_model
from utils import denormalize, setup_matplotlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "results", "figures")


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, outputs):
        self.activations = outputs.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, image, class_idx=None):
        """image: [1, 3, H, W]；返回归一化到 [0,1] 的 CAM。"""
        logits = self.model(image)
        if class_idx is None:
            class_idx = logits.argmax(1).item()
        self.model.zero_grad()
        logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx


def find_samples(model, test_set, device, samples_per_class=1, seed=0):
    """每个类别挑一张预测正确的样本，再补两张误分类样本。"""
    g = torch.Generator().manual_seed(seed)
    idx_pool = torch.randperm(len(test_set), generator=g)[:3000]
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(test_set, idx_pool.tolist()), batch_size=128, shuffle=False)

    model.eval()
    correct_by_class, wrong_pool = {}, []
    with torch.no_grad():
        offset = 0
        for images, targets in loader:
            probs = model(images.to(device)).softmax(1).cpu()
            preds = probs.argmax(1)
            conf = probs.max(1).values
            for k in range(len(targets)):
                gi = idx_pool[offset + k].item()
                if preds[k] == targets[k]:
                    c = targets[k].item()
                    if c not in correct_by_class or conf[k] > correct_by_class[c][1]:
                        correct_by_class[c] = (gi, conf[k].item())
                else:
                    wrong_pool.append((gi, conf[k].item(), targets[k].item(), preds[k].item()))
            offset += len(targets)

    chosen = [correct_by_class[c][0] for c in sorted(correct_by_class)]
    wrong_pool.sort(key=lambda t: -t[1])
    chosen += [w[0] for w in wrong_pool[:2]]
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    setup_matplotlib()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    tag = args.tag or os.path.splitext(os.path.basename(args.ckpt))[0]

    model = build_model(ckpt["config"]["model"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    cam = GradCAM(model, model.layer4[-1])

    test_set = get_test_set()
    indices = find_samples(model, test_set, device)
    n = len(indices)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols * 2, figsize=(9.5, 2.2 * rows))

    for r, gi in enumerate(indices):
        image, target = test_set[gi]
        inp = image.unsqueeze(0).to(device)
        heat, pred = cam(inp)
        img = denormalize(image)

        ax_img = axes[r // cols, (r % cols) * 2]
        ax_cam = axes[r // cols, (r % cols) * 2 + 1]
        ax_img.imshow(img)
        ax_img.axis("off")
        ax_img.set_title(f"真实: {CLASSES_CN[target]}", fontsize=8)
        ax_cam.imshow(img)
        ax_cam.imshow(heat, cmap="jet", alpha=0.45)
        ax_cam.axis("off")
        color = "#2E7D32" if pred == target else "#C62828"
        ax_cam.set_title(f"预测: {CLASSES_CN[pred]}", fontsize=8, color=color)

    for ax in axes.ravel()[n * 2:]:
        ax.axis("off")
    fig.suptitle(f"Grad-CAM 可视化（{ckpt['config']['model']}）——左：原图，右：关注区域", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"gradcam_{tag}.png"))
    plt.close(fig)
    print(f"已保存 Grad-CAM 图：results/figures/gradcam_{tag}.png，共 {n} 个样本")


if __name__ == "__main__":
    main()
