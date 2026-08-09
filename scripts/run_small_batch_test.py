#!/usr/bin/env python3
"""
小批量真实数据端到端测试。

验证多模态数据 → CLIP 编码 → PCA 降维 → 三方划分 → SPU 安全回归 全流程，
并与明文 sklearn 结果对比。

支持两种数据集（通过 --dataset 切换）：
- sharegpt4v（默认）: 图文匹配二分类（logistic 回归）
    每张图片生成 1 正 + 1 负样本对，正样本=图片+自身 GPT-4V 描述，
    负样本=图片+随机另一张图片的描述。
- food101: 食物类别索引线性回归（linear 回归）

注意：本脚本在训练集上评估（与原版一致，用于 SPU vs 明文一致性校验，
非泛化评估）。如需训练/测试集分离评估，请使用 run_full_pipeline.py。

使用方式:
    # ShareGPT4V 图文匹配（默认）
    python scripts/run_small_batch_test.py [--max-samples 1000] [--device cpu]

    # Food101 线性回归
    python scripts/run_small_batch_test.py --dataset food101 [--max-samples 1000]
"""

import os
import sys
import time
import argparse
import hashlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.sf_config import init_secretflow, get_spu_device
from src.data.dataset import load_food101_sample, load_sharegpt4v_sample
from src.data.preprocessing import FeaturePreprocessor
from src.fl.regression import SPURegressionTrainer
from src.utils.metrics import mean_squared_error, r2_score, accuracy_score, f1_score


def parse_args():
    parser = argparse.ArgumentParser(description="多模态小批量端到端测试")
    parser.add_argument(
        "--dataset",
        type=str,
        default="sharegpt4v",
        choices=["sharegpt4v", "food101"],
        help="数据集：sharegpt4v（图文匹配二分类，默认）或 food101（类别线性回归）",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="数据集根目录（默认：sharegpt4v→./data/sharegpt4v，food101→./data/food-101）",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=1000,
        help="最大样本数（sharegpt4v 为图片数，每张生成 2 个样本对；food101 为图片数）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="CLIP 运行设备（cpu 或 cuda）",
    )
    parser.add_argument(
        "--reg-type",
        type=str,
        default=None,
        choices=["linear", "logistic", "softmax"],
        help="回归类型（默认：sharegpt4v→logistic，food101→linear）",
    )
    parser.add_argument(
        "--fusion",
        type=str,
        default=None,
        choices=["concat", "hadamard"],
        help="多模态特征融合方式（默认：sharegpt4v→hadamard，food101→concat）。"
        "拼接 concat 仅刻画各模态加性边际，无法表达图文交互；"
        "Hadamard 逐元素乘可让线性模型捕捉图文对齐信号，适用于图文匹配。",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="CLIP 编码 batch 大小",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=".cache/features",
        help="特征缓存目录（默认 .cache/features）",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="禁用特征缓存，强制重新 CLIP 编码",
    )
    return parser.parse_args()


def get_cache_key(dataset, max_samples, fusion):
    """生成小批量测试的缓存 key（编码+PCA 后的三方特征）。"""
    key_str = f"smallbatch_{dataset}_samples={max_samples}_fusion={fusion}"
    return hashlib.md5(key_str.encode()).hexdigest()[:12]


def encode_dataset(dataset, encoder, batch_size=64, fusion="concat"):
    """用 CLIP 编码数据集，返回原始特征矩阵（concat→1024 维，hadamard→512 维）。"""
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


def main():
    args = parse_args()

    # 根据数据集设置默认 reg_type 与 data_root
    if args.reg_type is None:
        args.reg_type = "logistic" if args.dataset == "sharegpt4v" else "linear"
    if args.fusion is None:
        args.fusion = "hadamard" if args.dataset == "sharegpt4v" else "concat"
    if args.data_root is None:
        args.data_root = (
            "./data/sharegpt4v" if args.dataset == "sharegpt4v" else "./data/food-101"
        )

    print("=" * 60)
    print(f"小批量端到端测试 — {args.dataset}（{args.reg_type}, fusion={args.fusion}）")
    print("=" * 60)
    print(f"最大样本数: {args.max_samples}")
    print(f"设备: {args.device}")

    # 特征缓存：命中则跳过 CLIP 编码 + PCA（最耗时的两步）
    cache_key = get_cache_key(args.dataset, args.max_samples, args.fusion)
    cache_file = os.path.join(args.cache_dir, f"{cache_key}.npz")

    party_data = None
    if not args.no_cache and os.path.exists(cache_file):
        print(f"\n[1/5] 从缓存加载特征（跳过 CLIP 编码 + PCA）: {cache_file}")
        t0 = time.time()
        data = np.load(cache_file)
        party_data = [(data[f"X{i}"], data[f"y{i}"]) for i in range(3)]
        print(f"      加载完成: 各方样本 {[len(X) for X, _ in party_data]}, "
              f"特征维度 {party_data[0][0].shape[1]}, 耗时 {time.time() - t0:.2f}s")
    else:
        # 1. 加载数据
        print(f"\n[1/5] 加载 {args.dataset} 数据...")
        t0 = time.time()
        if args.dataset == "sharegpt4v":
            dataset = load_sharegpt4v_sample(
                root=args.data_root, max_images=args.max_samples
            )
        else:
            dataset = load_food101_sample(
                root=args.data_root, max_samples=args.max_samples
            )
        print(f"      加载完成: {len(dataset)} 样本, 耗时 {time.time() - t0:.2f}s")

        # 2. 三方划分 + CLIP 编码
        print("\n[2/5] 模拟横向联邦：划分为 3 方并 CLIP 编码（图像+文本 → 1024 维）...")
        t0 = time.time()
        preprocessor = FeaturePreprocessor(target_dim=200)
        preprocessor.init_encoder(device=args.device)

        party_datasets = dataset.split_by_party(n_parties=3)
        print(f"      各方样本数: {[len(d) for d in party_datasets]}")

        # 各方本地编码（模拟真实联邦：特征提取不出本方节点）
        party_raw = [
            encode_dataset(pds, preprocessor.encoder, batch_size=args.batch_size, fusion=args.fusion)
            for pds in party_datasets
        ]
        all_raw = np.vstack(party_raw)

        # PCA + 标准化（在全体特征上拟合，各方共用同一变换）
        preprocessor.fit_pca(all_raw)
        preprocessor.fit_scaler(preprocessor.pca.transform(all_raw))

        party_data = [
            (preprocessor.transform(raw), pds.labels)
            for raw, pds in zip(party_raw, party_datasets)
        ]
        print(f"      原始特征形状: {all_raw.shape} → 降维后: {party_data[0][0].shape}")
        print(f"      耗时: {time.time() - t0:.2f}s")

        # 保存缓存
        if not args.no_cache:
            os.makedirs(args.cache_dir, exist_ok=True)
            save_dict = {f"X{i}": party_data[i][0] for i in range(3)}
            save_dict.update({f"y{i}": party_data[i][1] for i in range(3)})
            np.savez_compressed(cache_file, **save_dict)
            print(f"      [Cache] 特征已缓存到: {cache_file}")

    # 合并三方数据
    X_combined = np.vstack([X for X, _ in party_data])
    y_combined = np.hstack([y for _, y in party_data])

    # 3. 标签预处理
    print(f"\n[3/5] 标签预处理（reg_type={args.reg_type}）...")
    if args.reg_type in ("logistic", "softmax"):
        y_train = y_combined.astype(np.int32)
        print(f"      标签分布: {dict(zip(*np.unique(y_train, return_counts=True)))}")
    else:
        # 线性回归：归一化到 [-1, 1] 更易收敛
        y_mean, y_std = y_combined.mean(), y_combined.std()
        y_train = (y_combined - y_mean) / (y_std + 1e-10)
        print(f"      标签范围: [{y_train.min():.3f}, {y_train.max():.3f}]")

    # 4. SPU 安全回归训练
    print(f"\n[4/5] SPU 安全 {args.reg_type} 回归训练...")
    init_secretflow()
    spu = get_spu_device()

    # batch_size 不能超过样本数
    spu_batch = min(512, X_combined.shape[0])
    trainer = SPURegressionTrainer(spu, reg_type=args.reg_type)

    t0 = time.time()
    if args.reg_type == "linear":
        weights_spu = trainer.train(
            X_combined,
            y_train,
            learning_rate=0.05,
            num_epochs=50,
            batch_size=min(256, X_combined.shape[0]),
        )
    elif args.reg_type == "logistic":
        weights_spu = trainer.train(
            X_combined,
            y_train,
            learning_rate=0.05,
            num_epochs=30,
            batch_size=spu_batch,
        )
    else:  # softmax
        weights_spu = trainer.train(
            X_combined,
            y_train,
            learning_rate=0.01,
            num_epochs=10,
            batch_size=spu_batch,
            num_classes=int(y_train.max()) + 1,
        )
    elapsed_spu = time.time() - t0
    print(f"      SPU 训练完成, 耗时: {elapsed_spu:.2f}s")

    # 5. 明文 sklearn 对比
    print(f"\n[5/5] 明文 sklearn 对比...")
    if args.reg_type in ("logistic", "softmax"):
        from sklearn.linear_model import LogisticRegression

        model_plain = LogisticRegression(
            multi_class="multinomial" if args.reg_type == "softmax" else "auto",
            solver="lbfgs" if args.reg_type == "softmax" else "liblinear",
            max_iter=500,
        )
        model_plain.fit(X_combined, y_train)

        if args.reg_type == "softmax":
            y_pred_spu = np.argmax(X_combined @ weights_spu, axis=1)
        else:
            y_pred_spu = (
                1.0 / (1.0 + np.exp(-np.clip(X_combined @ weights_spu, -100, 100))) > 0.5
            ).astype(np.int32)
        y_pred_plain = model_plain.predict(X_combined)

        spu_acc = accuracy_score(y_train, y_pred_spu)
        plain_acc = accuracy_score(y_train, y_pred_plain)
        spu_f1 = f1_score(y_train, y_pred_spu, average="macro")
        plain_f1 = f1_score(y_train, y_pred_plain, average="macro")

        print("\n" + "=" * 60)
        print("结果对比（在训练集上）")
        print("=" * 60)
        print(f"SPU Accuracy:  {spu_acc:.4f}")
        print(f"明文 Accuracy: {plain_acc:.4f}")
        print(f"SPU F1:        {spu_f1:.4f}")
        print(f"明文 F1:       {plain_f1:.4f}")
        print(f"SPU 训练耗时:  {elapsed_spu:.2f}s")
        print("=" * 60)
    else:
        from sklearn.linear_model import LinearRegression

        model_plain = LinearRegression()
        model_plain.fit(X_combined, y_train)
        weights_plain = model_plain.coef_

        weight_diff = np.linalg.norm(weights_spu - weights_plain)
        weight_rel_diff = weight_diff / (np.linalg.norm(weights_plain) + 1e-10)

        y_pred_spu = X_combined @ weights_spu
        y_pred_plain = X_combined @ weights_plain

        mse_spu = mean_squared_error(y_train, y_pred_spu)
        mse_plain = mean_squared_error(y_train, y_pred_plain)
        r2_spu = r2_score(y_train, y_pred_spu)
        r2_plain = r2_score(y_train, y_pred_plain)

        print("\n" + "=" * 60)
        print("结果对比（在训练集上）")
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
