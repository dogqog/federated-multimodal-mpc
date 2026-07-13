#!/usr/bin/env python3
"""
小批量真实数据端到端测试。

验证第 2-3 周目标：
- Food101 文本 + 图像多模态数据
- CLIP 编码 → PCA 降维 → 200 维特征
- 三方数据划分
- SPU 安全线性回归 vs 明文 sklearn 对比

使用方式:
    python scripts/run_small_batch_test.py [--max-samples 1000]
"""

import os
import sys
import time
import argparse
import numpy as np
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.sf_config import init_secretflow, get_spu_device
from src.data.dataset import load_food101_sample
from src.data.preprocessing import FeaturePreprocessor
from src.fl.regression import SPURegressionTrainer
from src.utils.metrics import mean_squared_error, r2_score


def main():
    parser = argparse.ArgumentParser(description="Food101 小批量端到端测试")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=1000,
        help="最大样本数（默认 1000）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="CLIP 运行设备（cpu 或 cuda）",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Food101 小批量端到端测试")
    print("=" * 60)
    print(f"样本数: {args.max_samples}")
    print(f"设备: {args.device}")

    # 1. 加载 Food101 数据
    print("\n[1/6] 加载 Food101 数据...")
    t0 = time.time()
    dataset = load_food101_sample(root="./data/food-101", max_samples=args.max_samples)
    print(f"      加载完成: {len(dataset)} 样本, 耗时 {time.time() - t0:.2f}s")

    # 2. CLIP 编码
    print("\n[2/6] CLIP 编码（图像+文本 → 1024 维）...")
    t0 = time.time()
    preprocessor = FeaturePreprocessor(target_dim=200)
    preprocessor.init_encoder(device=args.device)

    raw_features = []
    batch_size = 64
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i : i + batch_size]
        img_paths = (
            batch["image_path"]
            if isinstance(batch["image_path"], list)
            else [batch["image_path"]]
        )
        texts = (
            batch["text"] if isinstance(batch["text"], list) else [batch["text"]]
        )
        combined = preprocessor.encoder.encode_multimodal(img_paths, texts)
        raw_features.append(combined)
    raw_features = np.vstack(raw_features)
    print(f"      原始特征形状: {raw_features.shape}")
    print(f"      耗时: {time.time() - t0:.2f}s")

    # 3. PCA 降维 + 标准化
    print("\n[3/6] PCA 降维 + 标准化（1024 → 200）...")
    preprocessor.fit_pca(raw_features)
    preprocessor.fit_scaler(preprocessor.pca.transform(raw_features))
    X_full = preprocessor.transform(raw_features)
    y_full = dataset.labels
    print(f"      处理后特征形状: {X_full.shape}")

    # 4. 划分为 3 方
    print("\n[4/6] 模拟横向联邦：划分为 3 方...")
    party_datasets = dataset.split_by_party(n_parties=3)
    print(f"      各方样本数: {[len(d) for d in party_datasets]}")

    # 5. SPU 安全回归训练
    print("\n[5/6] SPU 安全线性回归训练...")
    init_secretflow()
    spu = get_spu_device()

    # 各方使用自己的 raw features 本地 transform（模拟真实联邦场景）
    party_data = []
    for party_ds in party_datasets:
        party_raw = []
        for i in range(0, len(party_ds), batch_size):
            batch = party_ds[i : i + batch_size]
            img_paths = (
                batch["image_path"]
                if isinstance(batch["image_path"], list)
                else [batch["image_path"]]
            )
            texts = (
                batch["text"] if isinstance(batch["text"], list) else [batch["text"]]
            )
            party_raw.append(
                preprocessor.encoder.encode_multimodal(img_paths, texts)
            )
        party_raw = np.vstack(party_raw)
        X_party = preprocessor.transform(party_raw)
        y_party = party_ds.labels
        party_data.append((X_party, y_party))

    X_combined = np.vstack([X for X, _ in party_data])
    y_combined = np.hstack([y for _, y in party_data])

    # 标签归一化到 [-1, 1]，更适合线性回归
    y_mean = y_combined.mean()
    y_std = y_combined.std()
    y_normalized = (y_combined - y_mean) / (y_std + 1e-10)

    trainer = SPURegressionTrainer(spu)

    t0 = time.time()
    weights_spu = trainer.train(
        X_combined,
        y_normalized,
        learning_rate=0.05,
        num_iterations=500,
        batch_size=256,
    )
    elapsed_spu = time.time() - t0
    print(f"      SPU 训练完成, 耗时: {elapsed_spu:.2f}s")

    # 6. 明文 sklearn 对比
    print("\n[6/6] 明文 sklearn 对比...")
    model_plain = LinearRegression()
    model_plain.fit(X_combined, y_normalized)
    weights_plain = model_plain.coef_

    # 计算权重差异
    weight_diff = np.linalg.norm(weights_spu - weights_plain)
    weight_rel_diff = weight_diff / (np.linalg.norm(weights_plain) + 1e-10)

    # 预测对比（在归一化空间）
    y_pred_spu = X_combined @ weights_spu
    y_pred_plain = X_combined @ weights_plain

    mse_spu = mean_squared_error(y_normalized, y_pred_spu)
    mse_plain = mean_squared_error(y_normalized, y_pred_plain)
    r2_spu = r2_score(y_normalized, y_pred_spu)
    r2_plain = r2_score(y_normalized, y_pred_plain)

    print("\n" + "=" * 60)
    print("结果对比")
    print("=" * 60)
    print(f"权重 L2 误差:      {weight_diff:.6f}")
    print(f"权重相对误差:      {weight_rel_diff:.6f}")
    print(f"SPU  MSE:          {mse_spu:.6f}")
    print(f"明文 MSE:          {mse_plain:.6f}")
    print(f"SPU  R²:           {r2_spu:.6f}")
    print(f"明文 R²:           {r2_plain:.6f}")
    print(f"SPU 训练耗时:      {elapsed_spu:.2f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
