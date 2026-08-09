#!/usr/bin/env python3
"""
端到端联邦多模态 MPC 完整流程演示。

覆盖：数据加载 → CLIP 编码 → PCA → 超参优化 → SPU 安全训练 → SPU 安全推理 → 评估

支持两种数据集（通过 --dataset 切换）：
- sharegpt4v（默认）: 图文匹配二分类（logistic 回归）
    每张图片生成 1 正 + 1 负样本对。按图片索引做训练/测试划分（image_aware_split），
    避免同一图片的正负对跨划分造成数据泄漏。
- food101: 食物类别索引线性回归（linear 回归）

使用方式:
    # ShareGPT4V 图文匹配（默认）
    python scripts/run_full_pipeline.py [--max-samples 1000] [--device cuda]

    # Food101 线性回归
    python scripts/run_full_pipeline.py --dataset food101 [--max-samples 1000]

    # 合成数据（跳过 CLIP 编码，快速验证 MPC 流程）
    python scripts/run_full_pipeline.py --synthetic --max-samples 10000
"""

import os
import sys
import argparse
import time
import hashlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from config.sf_config import init_secretflow, get_spu_device
from config.model_config import federated_config
from src.data.dataset import load_food101_sample, load_sharegpt4v_sample
from src.data.preprocessing import FeaturePreprocessor
from src.fl.regression import SPURegressionTrainer
from src.fl.optimize import (
    grid_search,
    default_param_grid,
    sklearn_linear_regression,
    sklearn_logistic_regression,
    sklearn_softmax_regression,
)
from src.inference.predict import SPUInferenceEngine
from src.utils.metrics import (
    mean_squared_error,
    r2_score,
    regression_report,
    accuracy_score,
    f1_score,
    classification_report,
)


def parse_args():
    parser = argparse.ArgumentParser(description="联邦多模态 MPC 端到端演示")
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
        default="cuda",
        help="CLIP 运行设备（cpu 或 cuda，默认 cuda）",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="使用合成数据跳过 CLIP 编码（更快）",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="测试集比例",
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
        help="禁用特征缓存，强制重新编码",
    )
    parser.add_argument(
        "--reg-type",
        type=str,
        default=None,
        choices=["linear", "logistic", "softmax"],
        help="回归类型（默认：sharegpt4v→logistic，food101/synthetic→linear）",
    )
    parser.add_argument(
        "--fusion",
        type=str,
        default=None,
        choices=["concat", "hadamard"],
        help="多模态特征融合方式（默认：sharegpt4v→hadamard，food101→concat）。"
        "图文匹配任务必须用 hadamard：拼接只刻画各模态加性边际，线性模型无法表达图文交互。",
    )
    return parser.parse_args()


def resolve_reg_type(args):
    if args.reg_type is None:
        if args.synthetic:
            args.reg_type = "linear"
        elif args.dataset == "sharegpt4v":
            args.reg_type = "logistic"
        else:
            args.reg_type = "linear"
    if args.fusion is None:
        args.fusion = "hadamard" if args.dataset == "sharegpt4v" else "concat"
    if args.data_root is None:
        args.data_root = (
            "./data/sharegpt4v" if args.dataset == "sharegpt4v" else "./data/food-101"
        )


def get_cache_key(dataset, max_samples, use_synthetic, test_ratio, fusion):
    """生成缓存 key，基于参数组合。"""
    key_str = f"{dataset}_samples={max_samples}_synthetic={use_synthetic}_test={test_ratio}_fusion={fusion}"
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


def load_data(args):
    """加载并划分数据，返回 (X_train, y_train, X_test, y_test)，支持特征缓存。"""
    print("\n" + "=" * 60)
    print("Step 1: 数据加载")
    print("=" * 60)

    if args.synthetic:
        print("[Data] 使用合成数据（跳过 CLIP 编码）")
        from src.data.preprocessing import generate_synthetic_data

        party_data = generate_synthetic_data(n_samples=args.max_samples, n_features=200)
        X = np.vstack([Xi for Xi, _ in party_data])
        y = np.concatenate([yi for _, yi in party_data])
        return _split_train_test(X, y, args.test_ratio)

    # 检查缓存
    cache_key = get_cache_key(args.dataset, args.max_samples, args.synthetic, args.test_ratio, args.fusion)
    cache_file = os.path.join(args.cache_dir, f"{cache_key}.npz")

    if not args.no_cache and os.path.exists(cache_file):
        print(f"[Cache] 从缓存加载特征: {cache_file}")
        t0 = time.time()
        data = np.load(cache_file)
        X_train, y_train = data["X_train"], data["y_train"]
        X_test, y_test = data["X_test"], data["y_test"]
        print(f"[Cache] 加载完成: train={X_train.shape}, test={X_test.shape}, "
              f"耗时 {time.time() - t0:.2f}s")
        return X_train, y_train, X_test, y_test

    # 加载数据集并按图片/样本划分训练/测试集
    print(f"[Data] 从 {args.data_root} 加载最多 {args.max_samples} 条 {args.dataset} 样本")
    t0 = time.time()
    if args.dataset == "sharegpt4v":
        dataset = load_sharegpt4v_sample(
            root=args.data_root, max_images=args.max_samples
        )
        train_ds, test_ds = dataset.image_aware_split(
            test_size=args.test_ratio, random_state=42
        )
        print(f"[Data] 按图片划分（防泄漏）: 训练 {len(train_ds)} / 测试 {len(test_ds)} 样本对")
    else:
        dataset = load_food101_sample(root=args.data_root, max_samples=args.max_samples)
        train_ds, test_ds = dataset.train_test_split(test_size=args.test_ratio, random_state=42)
    print(f"[Data] 加载完成, 耗时 {time.time() - t0:.2f}s")

    print("\n" + "=" * 60)
    print("Step 2: CLIP 多模态编码 + PCA 降维")
    print("=" * 60)
    preprocessor = FeaturePreprocessor(target_dim=200)
    preprocessor.init_encoder(device=args.device)
    t0 = time.time()

    # 编码训练集与测试集
    raw_train = encode_dataset(train_ds, preprocessor.encoder, fusion=args.fusion)
    raw_test = encode_dataset(test_ds, preprocessor.encoder, fusion=args.fusion)

    # PCA + 标准化只在训练集上拟合（避免测试集信息泄漏）
    preprocessor.fit_pca(raw_train)
    preprocessor.fit_scaler(preprocessor.pca.transform(raw_train))
    X_train = preprocessor.transform(raw_train)
    X_test = preprocessor.transform(raw_test)
    y_train = train_ds.labels
    y_test = test_ds.labels

    print(f"[Data] 特征提取完成: train={X_train.shape}, test={X_test.shape}, "
          f"耗时 {time.time() - t0:.2f}s")
    print(f"[Data] 标签范围: [{y_train.min():.3f}, {y_train.max():.3f}]")

    # 保存缓存
    os.makedirs(args.cache_dir, exist_ok=True)
    np.savez_compressed(cache_file, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
    print(f"[Cache] 特征已缓存到: {cache_file}")

    return X_train, y_train, X_test, y_test


def _split_train_test(X, y, test_ratio):
    """合成数据用的简单随机划分。"""
    n = X.shape[0]
    indices = np.random.RandomState(42).permutation(n)
    split = int(n * (1 - test_ratio))
    train_idx, test_idx = indices[:split], indices[split:]
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


def split_by_parties(X, y, n_parties=3):
    """模拟横向联邦：将训练集均分为 n_parties 份。"""
    n = X.shape[0]
    size = n // n_parties
    parties_X, parties_y = [], []
    for i in range(n_parties):
        start = i * size
        end = start + size if i < n_parties - 1 else n
        parties_X.append(X[start:end])
        parties_y.append(y[start:end])
    return parties_X, parties_y


def main():
    args = parse_args()
    resolve_reg_type(args)

    # 初始化 SecretFlow
    init_secretflow()
    spu = get_spu_device()

    # ========== Step 1-2: 数据加载与特征提取 ==========
    X_train, y_train, X_test, y_test = load_data(args)

    # 分类任务：标签转 int
    if args.reg_type in ("logistic", "softmax"):
        y_train = y_train.astype(np.int32)
        y_test = y_test.astype(np.int32)

    # ========== Step 3: 划分数据集 ==========
    print("\n" + "=" * 60)
    print("Step 3: 三方横向联邦划分")
    print("=" * 60)
    print(f"[Data] 训练集: {X_train.shape}, 测试集: {X_test.shape}")
    parties_X, parties_y = split_by_parties(X_train, y_train, n_parties=3)
    for i, Xi in enumerate(parties_X, 1):
        print(f"  Party {i}: {Xi.shape[0]} 样本")

    # ========== Step 4: 超参数优化（明文参考） ==========
    print("\n" + "=" * 60)
    print("Step 4: 超参数网格搜索（明文参考，不涉及隐私数据）")
    print("=" * 60)
    param_grid = default_param_grid()

    if args.reg_type == "softmax":
        train_fn = sklearn_softmax_regression
        hpo_metric = "accuracy"
        n_classes = int(max(y_train.max(), y_test.max())) + 1
    elif args.reg_type == "logistic":
        train_fn = sklearn_logistic_regression
        hpo_metric = "accuracy"
        n_classes = 2
    else:
        train_fn = sklearn_linear_regression
        hpo_metric = "mse"
        n_classes = 101

    # 大样本时在子集上做 HPO（明文参考，仅用于选超参），避免全量 12 组搜索过慢
    hpo_max = 20000
    if X_train.shape[0] > hpo_max:
        idx = np.random.RandomState(42).choice(X_train.shape[0], hpo_max, replace=False)
        X_hpo, y_hpo = X_train[idx], y_train[idx]
        print(f"[HPO] 训练集 {X_train.shape[0]} 较大，在 {hpo_max} 子集上搜索超参")
    else:
        X_hpo, y_hpo = X_train, y_train

    best_params, _ = grid_search(
        param_grid=param_grid,
        train_fn=train_fn,
        X_train=X_hpo,
        y_train=y_hpo,
        X_val=X_test,
        y_val=y_test,
        metric=hpo_metric,
        reg_type=args.reg_type,
        num_classes=n_classes,
    )

    # ========== Step 5: SPU 安全训练 ==========
    print("\n" + "=" * 60)
    print("Step 5: SPU 安全训练")
    print("=" * 60)
    trainer = SPURegressionTrainer(spu=spu, reg_type=args.reg_type)
    # 规模自适应：大样本时增大 batch、限制 epoch，避免 SPU 内存溢出/超时导致 actor 被杀。
    # （MPC 总乘法量 = 2 × n_train × n_features × epochs，与 batch 无关；
    #  batch 影响通信轮数，epoch 与 n_train 同时影响内存峰值与耗时）
    n_train = X_train.shape[0]
    if n_train >= 100_000:
        spu_batch, spu_epochs = 1024, min(best_params["num_epochs"], 2)
        print(f"本次按 batch={spu_batch}, epochs={spu_epochs} 训练。")
    elif n_train >= 20_000:
        spu_batch, spu_epochs = 512, min(best_params["num_epochs"], 3)
        print(f"[SPU] 规模自适应: n_train={n_train} → batch={spu_batch}, epochs={spu_epochs}")
    else:
        spu_batch, spu_epochs = federated_config.batch_size, best_params["num_epochs"]
        print(f"[SPU] 规模自适应: n_train={n_train} → batch={spu_batch}, epochs={spu_epochs}")
    t0 = time.time()
    # 安全拼接：各方数据通过 PYU→SPU 秘密共享后，在 SPU 内拼接（聚合器看不到明文）
    weights = trainer.train_from_parties(
        parties_X,
        parties_y,
        learning_rate=best_params["learning_rate"],
        num_epochs=spu_epochs,
        batch_size=spu_batch,
        num_classes=n_classes,
    )
    train_time = time.time() - t0
    print(f"[SPU] 安全训练完成，耗时 {train_time:.3f}s")
    print(f"[SPU] 权重 shape: {weights.shape}")

    # ========== Step 6: SPU 安全推理 ==========
    print("\n" + "=" * 60)
    print("Step 6: SPU 安全推理")
    print("=" * 60)
    engine = SPUInferenceEngine(spu=spu, reg_type=args.reg_type)
    engine.load_weights_secure(weights)
    t0 = time.time()
    if args.reg_type in ("logistic", "softmax"):
        y_pred_spu = engine.predict_class_secure(X_test)
    else:
        y_pred_spu = engine.predict_secure(X_test)
    infer_time = time.time() - t0
    print(f"[Inference] 安全推理完成，耗时 {infer_time:.3f}s")

    # 明文推理对比
    if args.reg_type in ("logistic", "softmax"):
        y_pred_local = engine.predict_class_local(X_test, weights)
    else:
        y_pred_local = engine.predict_local(X_test, weights)

    # ========== Step 7: 评估 ==========
    print("\n" + "=" * 60)
    print("Step 7: 评估")
    print("=" * 60)
    if args.reg_type in ("logistic", "softmax"):
        print(f"Accuracy (SPU):  {accuracy_score(y_test, y_pred_spu):.4f}")
        print(f"F1 (SPU):        {f1_score(y_test, y_pred_spu, average='macro'):.4f}")
        print(f"Accuracy (明文): {accuracy_score(y_test, y_pred_local):.4f}")
        print(f"SPU vs 明文一致率: {np.mean(y_pred_spu == y_pred_local):.4f}")
        print("\n分类报告:")
        for k, v in classification_report(y_test, y_pred_spu).items():
            print(f"  {k}: {v}")
    else:
        print(f"MSE (SPU):  {mean_squared_error(y_test, y_pred_spu):.6f}")
        print(f"R²  (SPU):  {r2_score(y_test, y_pred_spu):.6f}")
        print(f"MSE (明文): {mean_squared_error(y_test, y_pred_local):.6f}")
        print(f"R²  (明文): {r2_score(y_test, y_pred_local):.6f}")
        print(f"SPU vs 明文最大误差: {np.max(np.abs(y_pred_spu - y_pred_local)):.10f}")
        print("\n完整报告:")
        for k, v in regression_report(y_test, y_pred_spu).items():
            print(f"  {k}: {v}")

    # ========== 总结 ==========
    print("\n" + "=" * 60)
    print("完整流程结束")
    print("=" * 60)
    print(f"数据集:        {args.dataset}")
    print(f"样本数:        训练 {X_train.shape[0]} / 测试 {X_test.shape[0]}")
    print(f"特征维度:      {X_train.shape[1]}")
    print(f"回归类型:      {args.reg_type}")
    print(f"最优超参数:    {best_params}")
    print(f"SPU 训练耗时:  {train_time:.3f}s")
    print(f"SPU 推理耗时:  {infer_time:.3f}s")
    if args.reg_type in ("logistic", "softmax"):
        print(f"测试集 Accuracy: {accuracy_score(y_test, y_pred_spu):.4f}")
    else:
        print(f"测试集 R²:     {r2_score(y_test, y_pred_spu):.6f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
