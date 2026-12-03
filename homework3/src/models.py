"""模型定义：基线 CNN 与面向 32x32 输入的 SE-ResNet18。"""
import torch
import torch.nn as nn


class BaselineCNN(nn.Module):
    """一个结构简单的 VGG 风格卷积网络，作为性能基线。"""

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()

        def conv_block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            conv_block(3, 32),    # 32 -> 16
            conv_block(32, 64),   # 16 -> 8
            conv_block(64, 128),  # 8  -> 4
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x).flatten(1)
        return self.classifier(x)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力。"""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(self.pool(x))
        return x * w


class BasicBlock(nn.Module):
    """ResNet 基础残差块，可选加入 SE 注意力。"""

    def __init__(self, c_in: int, c_out: int, stride: int = 1, use_se: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(c_out) if use_se else nn.Identity()

        self.shortcut = nn.Sequential()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        out += self.shortcut(x)
        return self.relu(out)


class ResNet18CIFAR(nn.Module):
    """为 32x32 图像调整的 ResNet18：3x3 stem、无 maxpool，可选 SE 注意力。"""

    def __init__(self, num_classes: int = 10, use_se: bool = True, dropout: float = 0.0):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(64, 64, 2, stride=1, use_se=use_se)
        self.layer2 = self._make_layer(64, 128, 2, stride=2, use_se=use_se)
        self.layer3 = self._make_layer(128, 256, 2, stride=2, use_se=use_se)
        self.layer4 = self._make_layer(256, 512, 2, stride=2, use_se=use_se)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(512, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _make_layer(c_in, c_out, num_blocks, stride, use_se):
        blocks = [BasicBlock(c_in, c_out, stride, use_se)]
        for _ in range(1, num_blocks):
            blocks.append(BasicBlock(c_out, c_out, 1, use_se))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.gap(x).flatten(1)
        return self.fc(self.dropout(x))


def build_model(name: str, num_classes: int = 10) -> nn.Module:
    if name == "baseline":
        return BaselineCNN(num_classes)
    if name == "resnet18":
        return ResNet18CIFAR(num_classes, use_se=False)
    if name == "se_resnet18":
        return ResNet18CIFAR(num_classes, use_se=True)
    raise ValueError(f"未知模型: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
