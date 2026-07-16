#!/usr/bin/env python3
"""
端到端联邦多模态 MPC 完整流程演示。

覆盖：数据加载 → CLIP 编码 → PCA → 超参优化 → SPU 安全训练 → SPU 安全推理 → 评估

使用方式:
    python scripts/run_full_pipeline.py [--max-samples 1000] [--reg-type linear]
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
from src.data.dataset import load_food101_sample
from src.data.preprocessing import FeaturePreprocessor
from src.fl.regression import SPURegressionTrainer
from src.fl.optimize import grid_search, default_param_grid, sklearn_linear_regression
from src.inference.predict import SPUInferenceEngine
from src.utils.metrics import mean_squared_error, r2_score, regression_report


def parse_args():
    parser = argparse.ArgumentParser(description="联邦多模态 MPC 端到端演示")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=1000,
        help="使用 Food101 的最大样本数（默认 1000，便于快速演示）",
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
        default="linear",
        choices=["linear", "logistic", "softmax"],
        help="回归类型: linear（默认）, logistic（二分类）, softmax（多分类）",
    )
    return parser.parse_args()


def get_cache_key(max_samples: int, use_synthetic: bool) -> str:
    """生成缓存 key，基于参数组合。"""
    key_str = f"food101_samples={max_samples}_synthetic={use_synthetic}"
    return hashlib.md5(key_str.encode()).hexdigest()[:12]


def load_data(max_samples: int, use_synthetic: bool, cache_dir: str, no_cache: bool):
    """加载并划分数据，支持特征缓存。"""
    print("\n" + "=" * 60)
    print("Step 1: 数据加载")
    print("=" * 60)

    if use_synthetic:
        print("[Data] 使用合成数据（跳过 CLIP 编码）")
        from src.data.preprocessing import generate_synthetic_data

        party_data = generate_synthetic_data(n_samples=max_samples, n_features=200)
        X = np.vstack([Xi for Xi, _ in party_data])
        y = np.concatenate([yi for _, yi in party_data])
        return X, y

    # 检查缓存
    cache_key = get_cache_key(max_samples, use_synthetic)
    cache_file = os.path.join(cache_dir, f"{cache_key}.npz")

    if not no_cache and os.path.exists(cache_file):
        print(f"[Cache] 从缓存加载特征: {cache_file}")
        t0 = time.time()
        data = np.load(cache_file)
        X, y = data["X"], data["y"]
        print(f"[Cache] 加载完成: {X.shape}, 耗时 {time.time() - t0:.2f}s")
        return X, y

    # 缓存不存在或禁用缓存，执行完整编码流程
    print(f"[Data] 从 data/food-101 加载最多 {max_samples} 条 Food101 样本")
    t0 = time.time()
    dataset = load_food101_sample(root="data/food-101", max_samples=max_samples)
    print(f"[Data] 加载完成: {len(dataset)} 条样本, 耗时 {time.time() - t0:.2f}s")

    print("\n" + "=" * 60)
    print("Step 2: CLIP 多模态编码 + PCA 降维")
    print("=" * 60)
    preprocessor = FeaturePreprocessor(target_dim=200)
    preprocessor.init_encoder(device="cuda")
    t0 = time.time()

    # 端到端编码
    raw_features = []
    batch_size = 64
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i : i + batch_size]
        img_paths = batch["image_path"] if isinstance(batch["image_path"], list) else [batch["image_path"]]
        texts = batch["text"] if isinstance(batch["text"], list) else [batch["text"]]
        raw_features.append(preprocessor.encoder.encode_multimodal(img_paths, texts))
    raw_features = np.vstack(raw_features)

    # PCA + 标准化
    preprocessor.fit_pca(raw_features)
    preprocessor.fit_scaler(preprocessor.pca.transform(raw_features))
    X = preprocessor.transform(raw_features)
    y = dataset.labels

    print(f"[Data] 特征提取完成: {X.shape}, 耗时 {time.time() - t0:.2f}s")
    print(f"[Data] 标签范围: [{y.min():.3f}, {y.max():.3f}]")

    # 保存缓存
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(cache_file, X=X, y=y)
    print(f"[Cache] 特征已缓存到: {cache_file}")

    return X, y


def split_train_test(X, y, test_ratio):
    """划分训练集和测试集。"""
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

    # 初始化 SecretFlow
    init_secretflow()
    spu = get_spu_device()

    # ========== Step 1-2: 数据加载与特征提取 ==========
    X, y = load_data(args.max_samples, args.synthetic, args.cache_dir, args.no_cache)

    # ========== Step 3: 划分数据集 ==========
    print("\n" + "=" * 60)
    print("Step 3: 训练/测试集划分")
    print("=" * 60)
    X_train, y_train, X_test, y_test = split_train_test(X, y, args.test_ratio)
    print(f"[Data] 训练集: {X_train.shape}, 测试集: {X_test.shape}")

    # 模拟三方横向联邦
    parties_X, parties_y = split_by_parties(X_train, y_train, n_parties=3)
    for i, (Xi, yi) in enumerate(zip(parties_X, parties_y), 1):
        print(f"  Party {i}: {Xi.shape[0]} 样本")

    # ========== Step 4: 超参数优化（明文参考） ==========
    print("\n" + "=" * 60)
    print("Step 4: 超参数网格搜索（明文参考，不涉及隐私数据）")
    print("=" * 60)
    param_grid = default_param_grid()

    if args.reg_type == "softmax":
        from src.fl.optimize import sklearn_softmax_regression
        train_fn = sklearn_softmax_regression
        hpo_metric = "accuracy"
    elif args.reg_type == "logistic":
        from src.fl.optimize import sklearn_logistic_regression
        train_fn = sklearn_logistic_regression
        hpo_metric = "accuracy"
    else:
        train_fn = sklearn_linear_regression
        hpo_metric = "mse"

    best_params, best_score = grid_search(
        param_grid=param_grid,
        train_fn=train_fn,
        X_train=X_train,
        y_train=y_train,
        X_val=X_test,
        y_val=y_test,
        metric=hpo_metric,
        reg_type=args.reg_type,
    )

    # ========== Step 5: SPU 安全训练 ==========
    print("\n" + "=" * 60)
    print("Step 5: SPU 安全训练")
    print("=" * 60)
    trainer = SPURegressionTrainer(spu=spu, reg_type=args.reg_type)
    t0 = time.time()
    # 明文侧拼接三方数据（实际部署中各方数据通过 PYU 进入 SPU）
    X_train_combined = np.vstack(parties_X)
    y_train_combined = np.concatenate(parties_y)
    weights = trainer.train(
        X_train_combined,
        y_train_combined,
        learning_rate=best_params["learning_rate"],
        num_iterations=best_params["num_iterations"],
        batch_size=federated_config.batch_size,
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
        y_test_int = y_test.astype(np.int32)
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
        from src.utils.metrics import accuracy_score, f1_score, classification_report
        print(f"Accuracy (SPU):  {accuracy_score(y_test_int, y_pred_spu):.4f}")
        print(f"F1 (SPU):        {f1_score(y_test_int, y_pred_spu):.4f}")
        print(f"Accuracy (明文): {accuracy_score(y_test_int, y_pred_local):.4f}")
        print(f"SPU vs 明文一致率: {np.mean(y_pred_spu == y_pred_local):.4f}")
        print("\n分类报告:")
        for k, v in classification_report(y_test_int, y_pred_spu).items():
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
    print(f"样本数:        {X.shape[0]}")
    print(f"特征维度:      {X.shape[1]}")
    print(f"回归类型:      {args.reg_type}")
    print(f"最优超参数:    {best_params}")
    print(f"SPU 训练耗时:  {train_time:.3f}s")
    print(f"SPU 推理耗时:  {infer_time:.3f}s")
    if args.reg_type in ("logistic", "softmax"):
        from src.utils.metrics import accuracy_score
        print(f"测试集 Accuracy: {accuracy_score(y_test_int, y_pred_spu):.4f}")
    else:
        print(f"测试集 R²:     {r2_score(y_test, y_pred_spu):.6f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
