#!/usr/bin/env python3
"""
Alice 参与方入口脚本。

在三方联邦训练的本地模拟中，此脚本代表 Alice 参与方。
应当与 bob/carol 的脚本在不同终端中同时启动。

使用方式（在 WSL2/Linux 中）:
    # 终端 1
    python scripts/run_party_a.py

    # 终端 2
    python scripts/run_party_b.py

    # 终端 3
    python scripts/run_party_c.py

或者单机本地模拟（推荐开发用）:
    python scripts/run_benchmark.py
"""

import os
import sys

# 将项目根目录加入 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from config.sf_config import init_secretflow, get_spu_device
from config.model_config import spu_regression_config
from src.data.preprocessing import generate_synthetic_data
from src.fl.train import run_federated_training


def main():
    party = "alice"

    print("=" * 60)
    print(f"多方安全联邦计算环境 — {party}")
    print("=" * 60)

    # 1. 初始化 SecretFlow（需要初始化全部三方）
    init_secretflow()
    print(f"[{party}] SecretFlow initialized.")

    # 2. 获取 SPU 设备
    spu = get_spu_device()

    # 3. 生成合成数据并拆分为三方（模拟横向联邦场景）
    print(f"[{party}] Generating and splitting data...")
    party_data = generate_synthetic_data(
        n_samples=spu_regression_config.num_samples,
        n_features=spu_regression_config.num_features,
        n_parties=3,
    )

    # 4. 执行联邦训练（传入三方数据）
    weights, training_time = run_federated_training(
        party_data=party_data,
        spu=spu,
        reg_type="linear",
    )

    # 5. 输出结果
    party_index = {"alice": 0, "bob": 1, "carol": 2}[party]
    X_party, y_party = party_data[party_index]

    print(f"\n[{party}] 训练完成!")
    print(f"[{party}] 训练时间: {training_time:.3f}s")
    print(f"[{party}] 模型权重形状: {weights.shape}")
    print(f"[{party}] 权重前5个值: {weights[:5]}")

    # 6. 简单评估
    y_pred = X_party @ weights
    mse = np.mean((y_pred - y_party) ** 2)
    print(f"[{party}] 本地测试 MSE: {mse:.6f}")


if __name__ == "__main__":
    main()
