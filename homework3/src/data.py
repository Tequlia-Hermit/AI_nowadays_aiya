"""CIFAR-10 数据加载与预处理。"""
import os
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

# CIFAR-10 三个通道的均值与标准差（按训练集统计）
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.2010, 0.2021)

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
CLASSES_CN = (
    "飞机", "汽车", "鸟", "猫", "鹿",
    "狗", "青蛙", "马", "船", "卡车",
)

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
NPZ_PATH = os.path.join(DATA_ROOT, "cifar10.npz")


class CIFARDataset(Dataset):
    """基于本地 npz 的 CIFAR-10 数据集（可用 prepare_cifar.py 生成）。"""

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = Image.fromarray(self.images[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])


def build_transforms(augment: str = "strong") -> Tuple[transforms.Compose, transforms.Compose]:
    """返回 (训练变换, 验证/测试变换)。

    augment:
        none   -- 仅 ToTensor + Normalize
        basic  -- 随机裁剪 + 水平翻转
        strong -- 随机裁剪 + 水平翻转 + 颜色抖动 + 随机旋转 + RandomErasing
    """
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    if augment == "none":
        train_tf = test_tf
    elif augment == "basic":
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    elif augment == "strong":
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), value="random"),
        ])
    else:
        raise ValueError(f"未知的数据增强方式: {augment}")
    return train_tf, test_tf


def get_datasets(augment: str = "strong", val_ratio: float = 0.1, seed: int = 42):
    """下载/加载 CIFAR-10，并按固定随机种子划分训练集/验证集。"""
    train_tf, test_tf = build_transforms(augment)

    if os.path.exists(NPZ_PATH):
        data = np.load(NPZ_PATH)
        full_train = CIFARDataset(data["train_images"], data["train_labels"], train_tf)
        val_base = CIFARDataset(data["train_images"], data["train_labels"], test_tf)
        test_set = CIFARDataset(data["test_images"], data["test_labels"], test_tf)
    else:
        full_train = datasets.CIFAR10(DATA_ROOT, train=True, download=True, transform=train_tf)
        test_set = datasets.CIFAR10(DATA_ROOT, train=False, download=True, transform=test_tf)
        # 用独立的 Dataset 实例保证验证集不经过数据增强
        val_base = datasets.CIFAR10(DATA_ROOT, train=True, download=True, transform=test_tf)

    n_total = len(full_train)
    n_val = int(n_total * val_ratio)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=g).tolist()
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_set = Subset(full_train, train_idx)
    val_set = Subset(val_base, val_idx)
    return train_set, val_set, test_set


def get_loaders(batch_size: int = 128, num_workers: int = 6, augment: str = "strong",
                val_ratio: float = 0.1, seed: int = 42):
    train_set, val_set, test_set = get_datasets(augment, val_ratio, seed)
    # persistent_workers 避免每个 epoch 重新创建进程（Windows 上尤其重要）
    persistent = num_workers > 0
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True,
                              persistent_workers=persistent)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False,
                            num_workers=num_workers, pin_memory=True,
                            persistent_workers=persistent)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False,
                             num_workers=num_workers, pin_memory=True,
                             persistent_workers=persistent)
    return train_loader, val_loader, test_loader


def get_test_set():
    _, test_tf = build_transforms("none")
    if os.path.exists(NPZ_PATH):
        data = np.load(NPZ_PATH)
        return CIFARDataset(data["test_images"], data["test_labels"], test_tf)
    return datasets.CIFAR10(DATA_ROOT, train=False, download=True, transform=test_tf)
