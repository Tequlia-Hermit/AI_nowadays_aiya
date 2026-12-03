# CIFAR-10 图像分类（当代人工智能作业三）

本项目在 CIFAR-10 上完成图像分类模型的**设计、训练、评估与可视化分析**，包含：

- 基线模型：VGG 风格的小型 CNN
- 改进模型：为 32×32 输入改造的 **SE-ResNet18**（残差连接 + 通道注意力）
- 训练策略：数据增强、Label Smoothing、余弦退火 + warmup、早停、混合精度
- 评估分析：训练曲线、混淆矩阵、每类准确率、高置信度误分类样本、Grad-CAM

## 目录结构

```
P3/
├── src/
│   ├── data.py          # CIFAR-10 加载、训练/验证集划分、数据增强
│   ├── prepare_cifar.py # 将 CIFAR-10 parquet 转换为本地 npz（可选）
│   ├── models.py        # BaselineCNN、ResNet18CIFAR、SE-ResNet18
│   ├── train.py         # 训练脚本
│   ├── evaluate.py      # 测试集评估（准确率/混淆矩阵/误分类样本）
│   ├── gradcam.py       # Grad-CAM 可视化
│   ├── plot_curves.py   # 训练曲线绘制
│   └── make_report.py   # 自动生成实验报告（docx）
├── data/                # CIFAR-10（首次运行自动下载）
├── results/
│   ├── checkpoints/     # 最优模型权重
│   ├── history/         # 每个 epoch 的训练日志
│   ├── metrics/         # 测试集指标
│   └── figures/         # 曲线、混淆矩阵、Grad-CAM 等图片
├── 实验报告_尚金朝.docx
└── README.md
```

## 环境

- Python 3.13，PyTorch 2.11 + CUDA 12.8，NVIDIA RTX 4060 Laptop (8 GB)
- 安装依赖：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install matplotlib scikit-learn pandas tqdm python-docx
```

## 数据准备

首次运行 `train.py` 时会通过 torchvision 自动下载 CIFAR-10 到 `data/`（需要较好的网络环境）。
若官方下载地址较慢，可先手动下载 CIFAR-10 的 parquet 文件（HuggingFace 镜像 `uoft-cs/cifar10` 的
`plain_text/train-00000-of-00001.parquet` 与 `test-00000-of-00001.parquet`），再转换为本地 npz：

```bash
python src/prepare_cifar.py --train train.parquet --test test.parquet
```

生成的 `data/cifar10.npz` 会被 `data.py` 自动识别，无需重复下载。

## 运行

所有脚本在项目根目录执行（`src/` 已通过脚本所在目录解析路径）。

1. 训练基线模型（30 epoch）：

```bash
python src/train.py --model baseline --aug basic --epochs 30 --tag baseline_basic
```

2. 训练 ResNet18（无注意力，40 epoch）：

```bash
python src/train.py --model resnet18 --aug basic --epochs 40 --tag resnet18_basic
```

3. 训练 SE-ResNet18（基础增强，40 epoch，用于消融对比）：

```bash
python src/train.py --model se_resnet18 --aug basic --epochs 40 --tag se_resnet18_basic
```

4. 训练最终模型 SE-ResNet18（强增强，80 epoch）：

```bash
python src/train.py --model se_resnet18 --aug strong --epochs 80 --tag se_resnet18_strong
```

5. 在测试集上评估并生成混淆矩阵、每类准确率、误分类样本图：

```bash
python src/evaluate.py --ckpt results/checkpoints/se_resnet18_strong.pt --tag se_resnet18_strong
```

6. 生成 Grad-CAM 可视化：

```bash
python src/gradcam.py --ckpt results/checkpoints/se_resnet18_strong.pt --tag se_resnet18_strong
```

7. 绘制训练曲线：

```bash
python src/plot_curves.py --tags baseline_basic resnet18_basic se_resnet18_basic se_resnet18_strong
```

8. 自动生成实验报告：

```bash
python src/make_report.py
```

## 可复现性

- 固定随机种子（默认 42）用于数据划分与训练；
- 验证集从官方训练集中按 9:1 随机划分（固定随机种子）；
- 测试集仅用于最终评估，不参与调参；
- 所有超参、每个 epoch 的 loss/accuracy 均保存在 `results/history/*.json`。
