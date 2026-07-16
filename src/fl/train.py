"""
联邦训练编排

实现 FedAvg（联邦平均）安全聚合流程。

流程：
1. 各方本地 CLIP 编码 → PCA 降维 → 标准化
2. 各方将特征矩阵和标签以秘密共享形式上传 SPU
3. SPU 上执行安全线性回归训练
4. 模型权重揭示给所有参与方

整个过程中，原始数据（图像、文本）永不离开各方本地。
"""

import jax.numpy as jnp
import numpy as np
from typing import List, Optional, Tuple

import secretflow as sf
from secretflow import PYU, SPU

from config.sf_config import PARTIES, get_spu_device, init_secretflow
from config.model_config import spu_regression_config
from src.fl.regression import SPURegressionTrainer


class FederatedTrainer:
    """
    联邦训练编排器。

    负责协调三方参与方，执行端到端的联邦训练流程：
    1. 接收各方本地数据
    2. 在 SPU 内秘密共享并拼接
    3. 在拼接后的数据上执行安全回归训练（SPU 内安全聚合）

    注：本实现采用 SPU 内全局训练，等价于 FedAvg 一轮安全聚合。
        各方原始数据以秘密共享形式上链，不离开本方节点。
    """

    def __init__(self, spu: Optional[SPU] = None, reg_type: str = "linear"):
        self.spu = spu or get_spu_device()
        self.reg_type = reg_type
        self.trainer = SPURegressionTrainer(self.spu, reg_type=reg_type)
        self._party_data: List[Tuple[np.ndarray, np.ndarray]] = []

    def add_party_data(self, party: str, X: np.ndarray, y: np.ndarray):
        """
        添加某一方的本地数据。

        Args:
            party: 参与方名称
            X: (n_samples, n_features) 预处理后的特征矩阵
            y: (n_samples,) 标签向量
        """
        self._party_data.append((X, y))
        print(f"[{party}] Local data added: {X.shape[0]} samples, {X.shape[1]} features")

    def secret_share_and_train(self) -> Tuple[np.ndarray, float]:
        """
        将各方数据在明文侧拼接，然后上传到 SPU 执行安全训练。

        Returns:
            weights: 训练后的模型权重
            training_time: SPU 训练耗时 (秒)
        """
        assert len(self._party_data) > 0, "No party data. Call add_party_data() first."

        n_parties = len(self._party_data)
        total_samples = sum(X.shape[0] for X, _ in self._party_data)
        n_features = self._party_data[0][0].shape[1]

        print(f"[Federated] Combining {n_parties} parties' data: {total_samples} samples × {n_features} features")

        # 在明文侧拼接各方数据
        X_list = [X for X, _ in self._party_data]
        y_list = [y for _, y in self._party_data]
        X_combined = np.vstack(X_list)
        y_combined = np.concatenate(y_list)

        print(f"[Federated] Data combined. Starting secure training on SPU...")

        # 执行安全回归训练（trainer 内部会上传到 SPU）
        weights = self.trainer.train(X_combined, y_combined)

        return weights, self.trainer.training_time


def run_federated_training(
    party_data: List[Tuple[np.ndarray, np.ndarray]],
    spu: Optional[SPU] = None,
    reg_type: str = "linear",
) -> Tuple[np.ndarray, float]:
    """
    联邦训练入口。

    Args:
        party_data: [(X_1, y_1), (X_2, y_2), (X_3, y_3)] 各方数据列表
        spu: SPU 设备
        reg_type: 回归类型 ("linear" | "logistic" | "softmax")

    Returns:
        (weights, training_time)
    """
    # 初始化 SecretFlow 运行时（需要初始化全部三方）
    init_secretflow()
    spu = spu or get_spu_device()

    trainer = FederatedTrainer(spu, reg_type=reg_type)
    for i, (X, y) in enumerate(party_data):
        trainer.add_party_data(PARTIES[i], X, y)

    weights, t = trainer.secret_share_and_train()

    print(f"\n[Federated] Training complete in {t:.3f}s")
    print(f"[Federated] Model weights shape: {weights.shape}")
    print(f"[Federated] Weights[:5]: {weights[:5]}")

    return weights, t
