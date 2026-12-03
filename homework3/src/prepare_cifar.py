"""把 CIFAR-10 的 parquet 文件转换为项目使用的 npz 格式。

数据来源：HuggingFace 镜像上的 uoft-cs/cifar10（与官方 CIFAR-10 完全一致），
下载 train/test 两个 parquet 文件后运行：
    python src/prepare_cifar.py --train path/to/train.parquet --test path/to/test.parquet
"""
import argparse
import io
import os

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def load_split(path):
    table = pq.read_table(path)
    images = table.column("img").to_pylist()
    labels = table.column("label").to_pylist()
    arr = np.stack([
        np.asarray(Image.open(io.BytesIO(b["bytes"] if isinstance(b, dict) else b))
                   .convert("RGB"), dtype=np.uint8)
        for b in images
    ])
    labels = np.asarray(labels, dtype=np.int64)
    return arr, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cifar10.npz"))
    args = parser.parse_args()

    train_images, train_labels = load_split(args.train)
    test_images, test_labels = load_split(args.test)
    print("train:", train_images.shape, "test:", test_images.shape,
          "标签范围:", train_labels.min(), train_labels.max())

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, train_images=train_images, train_labels=train_labels,
             test_images=test_images, test_labels=test_labels)
    print("已保存:", args.out)


if __name__ == "__main__":
    main()
