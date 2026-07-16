#!/usr/bin/env python3
"""
Carol 参与方入口脚本。
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from config.sf_config import init_secretflow, get_spu_device
from config.model_config import spu_regression_config
from src.data.preprocessing import generate_synthetic_data
from src.fl.train import run_federated_training


def main():
    party = "carol"

    print("=" * 60)
    print(f"多方安全联邦计算环境 — {party}")
    print("=" * 60)

    init_secretflow()
    spu = get_spu_device()

    party_data = generate_synthetic_data(
        n_samples=spu_regression_config.num_samples,
        n_features=spu_regression_config.num_features,
        n_parties=3,
    )

    weights, training_time = run_federated_training(
        party_data=party_data,
        spu=spu,
        reg_type="linear",
    )

    party_index = {"alice": 0, "bob": 1, "carol": 2}[party]
    X_party, y_party = party_data[party_index]

    print(f"\n[{party}] 训练完成! 耗时: {training_time:.3f}s")

    y_pred = X_party @ weights
    mse = np.mean((y_pred - y_party) ** 2)
    print(f"[{party}] 本地测试 MSE: {mse:.6f}")


if __name__ == "__main__":
    main()
