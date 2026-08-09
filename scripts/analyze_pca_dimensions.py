#!/usr/bin/env python3
"""
PCA 降维维度选择分析。

在真实 ShareGPT4V / Food101 特征上拟合完整 PCA（n_components=None，保留所有主成分），
输出累积解释方差曲线，并：
  1) 按阈值（默认 90/95/99%）给出最小满足维度的主成分数；
  2) 用 kneedle 思路找"拐点"维度；
  3) 可选保存累积方差曲线图（需 matplotlib）。

不依赖 SecretFlow，可在本地直接运行。

用法:
    # ShareGPT4V Hadamard 特征（默认）
    python scripts/analyze_pca_dimensions.py --max-samples 1000 --device cpu

    # Food101 拼接特征
    python scripts/analyze_pca_dimensions.py --dataset food101 --fusion concat

    # 保存曲线图
    python scripts/analyze_pca_dimensions.py --save-plot .cache/pca_cumvar.png
"""

import os
import sys
import argparse
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import load_food101_sample, load_sharegpt4v_sample
from src.data.preprocessing import FeaturePreprocessor
from sklearn.decomposition import PCA


def parse_args():
    p = argparse.ArgumentParser(description="PCA 维度选择分析")
    p.add_argument("--dataset", default="sharegpt4v", choices=["sharegpt4v", "food101"])
    p.add_argument("--data-root", default=None, help="数据集根目录")
    p.add_argument(
        "--fusion",
        default=None,
        choices=["concat", "hadamard"],
        help="融合方式（默认：sharegpt4v→hadamard，food101→concat）",
    )
    p.add_argument("--max-samples", type=int, default=1000, help="最大样本数")
    p.add_argument("--device", default="cpu", help="CLIP 设备")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument(
        "--thresholds",
        default="0.90,0.95,0.99",
        help="目标累积方差阈值，逗号分隔",
    )
    p.add_argument("--save-plot", default=None, help="保存曲线图路径（需 matplotlib）")
    p.add_argument("--no-plot", action="store_true", help="不尝试绘图")
    return p.parse_args()


def encode_dataset(dataset, encoder, batch_size, fusion):
    """CLIP 编码 → 原始特征矩阵（concat→1024，hadamard→512）。"""
    feats = []
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i : i + batch_size]
        img_paths = (
            batch["image_path"]
            if isinstance(batch["image_path"], list)
            else [batch["image_path"]]
        )
        texts = batch["text"] if isinstance(batch["text"], list) else [batch["text"]]
        if fusion == "hadamard":
            feats.append(encoder.encode_hadamard(img_paths, texts))
        else:
            feats.append(encoder.encode_multimodal(img_paths, texts))
    return np.vstack(feats)


def find_knee(cumvar: np.ndarray) -> int:
    """kneedle 拐点：累积曲线（凹）到对角线最大垂直距离处。"""
    n = len(cumvar)
    if n < 3:
        return n - 1
    x = np.arange(n) / (n - 1)
    y = (cumvar - cumvar[0]) / (cumvar[-1] - cumvar[0] + 1e-12)
    dist = y - x
    return int(np.argmax(dist))


def main():
    args = parse_args()
    if args.fusion is None:
        args.fusion = "hadamard" if args.dataset == "sharegpt4v" else "concat"
    if args.data_root is None:
        args.data_root = (
            "./data/sharegpt4v" if args.dataset == "sharegpt4v" else "./data/food-101"
        )
    thresholds = [float(t) for t in args.thresholds.split(",")]

    print("=" * 60)
    print(f"PCA 维度分析 — {args.dataset} / fusion={args.fusion}")
    print("=" * 60)

    # 1. 加载 + 编码
    if args.dataset == "sharegpt4v":
        dataset = load_sharegpt4v_sample(root=args.data_root, max_images=args.max_samples)
    else:
        dataset = load_food101_sample(root=args.data_root, max_samples=args.max_samples)
    print(f"[Data] 样本数: {len(dataset)}")

    pre = FeaturePreprocessor(target_dim=200)
    pre.init_encoder(device=args.device)
    raw = encode_dataset(dataset, pre.encoder, args.batch_size, args.fusion)
    print(f"[Encode] 原始特征: {raw.shape}  (fusion={args.fusion})")

    # 2. 完整 PCA
    n_comp = min(raw.shape)
    pca = PCA(n_components=n_comp)
    pca.fit(raw)
    evr = pca.explained_variance_ratio_
    cumvar = np.cumsum(evr)
    print(f"[PCA] 可用主成分数: {n_comp}")
    print(f"[PCA] 前 1 个: {evr[0]:.4f}  前 5 累积: {cumvar[4]:.4f}  "
          f"前 10 累积: {cumvar[9]:.4f}  前 50 累积: {cumvar[min(49,n_comp-1)]:.4f}")

    # 3. 阈值维度
    print("\n---------- 阈值建议 ----------")
    for t in thresholds:
        idx = int(np.searchsorted(cumvar, t))
        idx = min(idx, n_comp - 1)
        print(f"  累积方差 ≥ {t*100:.0f}%  →  最小维度 = {idx+1}  (实际 {cumvar[idx]*100:.2f}%)")

    # 4. 拐点
    knee = find_knee(cumvar)
    print(f"\n---------- 拐点（kneedle）----------")
    print(f"  拐点维度 ≈ {knee+1}  (累积方差 {cumvar[knee]*100:.2f}%)")

    # 5. 采样曲线
    print("\n---------- 累积方差曲线（采样）----------")
    step = max(1, n_comp // 20)
    print(f"  {'dim':>5} {'cumvar':>8}")
    for k in range(0, n_comp, step):
        print(f"  {k+1:>5} {cumvar[k]*100:>7.2f}%")
    print(f"  {n_comp:>5} {cumvar[-1]*100:>7.2f}%")

    # 6. 绘图
    if not args.no_plot and args.save_plot:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(np.arange(1, n_comp + 1), cumvar, lw=2)
        for t in thresholds:
            idx = int(np.searchsorted(cumvar, t))
            idx = min(idx, n_comp - 1)
            ax.axhline(t, ls="--", lw=0.8, color="gray")
            ax.axvline(idx + 1, ls="--", lw=0.8, color="gray")
            ax.scatter([idx + 1], [cumvar[idx]], s=30)
            ax.annotate(f"{t*100:.0f}%@{idx+1}", (idx + 1, cumvar[idx]),
                        textcoords="offset points", xytext=(5, -10), fontsize=8)
        ax.axvline(knee + 1, ls=":", color="red", label=f"knee≈{knee+1}")
        ax.axvline(200, ls="-.", color="green", label="current=200")
        ax.set_xlabel("主成分数")
        ax.set_ylabel("累积解释方差")
        ax.set_title(f"PCA 累积方差 ({args.dataset}, fusion={args.fusion})")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        os.makedirs(os.path.dirname(args.save_plot) or ".", exist_ok=True)
        fig.savefig(args.save_plot, dpi=120)
        print(f"\n[Plot] 曲线已保存: {args.save_plot}")



if __name__ == "__main__":
    main()
