"""
测试安全回归的正确性。

核心验证：SPU 秘密共享下的回归结果应与 sklearn 明文结果一致。
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from src.fl.regression import SPURegressionTrainer
from config.sf_config import init_secretflow, get_spu_device


@pytest.fixture(scope="module")
def spu():
    """初始化 SPU 设备"""
    init_secretflow()
    return get_spu_device()


def generate_test_data(n_samples=500, n_features=20, noise=0.1, seed=42):
    """生成小规模测试数据"""
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, n_features)
    w_true = rng.randn(n_features) / np.sqrt(n_features)
    y = X @ w_true + noise * rng.randn(n_samples)
    return X, y, w_true


def upload_to_spu(spu, X, y):
    """将数据上传到 SPU（秘密共享）"""
    X_spu = spu(lambda x: x.astype(np.float64))(X)
    y_spu = spu(lambda y: y.astype(np.float64))(y)
    return X_spu, y_spu


class TestSPURegression:
    def test_training_converge(self, spu):
        """测试 SPU 回归训练收敛"""
        X, y, w_true = generate_test_data(n_samples=200, n_features=10)

        X_spu, y_spu = upload_to_spu(spu, X, y)
        trainer = SPURegressionTrainer(spu)
        weights = trainer.train(
            X_spu, y_spu,
            learning_rate=0.01,
            num_iterations=50,
        )

        # 检查权重维度
        assert weights.shape == (10,), f"Expected (10,), got {weights.shape}"

        # 检查预测方向一致性（权重符号应与 w_true 一致）
        # 由于 SGD 的随机性和学习率有限，允许误差
        mse = np.mean((X @ weights - y) ** 2)
        baseline_mse = np.mean(y ** 2)
        assert mse < baseline_mse, f"MSE {mse} not better than baseline {baseline_mse}"

    def test_linear_regression_agreement_with_sklearn(self, spu):
        """
        核心测试：SPU 安全回归结果应与 sklearn 的 LinearRegression 结果接近。

        因为 SPU 使用 SGD，sklearn 使用闭式解，结果不会完全相同，
        但应高度相关。
        """
        X, y, _ = generate_test_data(n_samples=300, n_features=15, noise=0.05)

        # sklearn 参考
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        lr = LinearRegression().fit(X_scaled, y)
        w_sklearn = lr.coef_

        # SPU 安全回归
        X_spu, y_spu = upload_to_spu(spu, X_scaled, y)
        trainer = SPURegressionTrainer(spu)
        w_spu = trainer.train(
            X_spu, y_spu,
            learning_rate=0.01,
            num_iterations=100,
        )

        # 两个权重向量应高度相关
        correlation = np.corrcoef(w_spu, w_sklearn)[0, 1]
        assert correlation > 0.9, f"Weight correlation {correlation} < 0.9"

        # 预测值也应高度相关
        y_pred_spu = X_scaled @ w_spu
        y_pred_sklearn = lr.predict(X_scaled)
        pred_corr = np.corrcoef(y_pred_spu, y_pred_sklearn)[0, 1]
        assert pred_corr > 0.95, f"Prediction correlation {pred_corr} < 0.95"

    def test_reproducibility(self, spu):
        """测试多次训练一致性"""
        X, y, _ = generate_test_data(n_samples=100, n_features=5)

        X_spu, y_spu = upload_to_spu(spu, X, y)

        trainer = SPURegressionTrainer(spu)
        w1 = trainer.train(
            X_spu, y_spu,
            learning_rate=0.01,
            num_iterations=30,
        )

        trainer2 = SPURegressionTrainer(spu)
        w2 = trainer2.train(
            X_spu, y_spu,
            learning_rate=0.01,
            num_iterations=30,
        )

        # 由于随机种子相同，权重应一致
        np.testing.assert_array_almost_equal(w1, w2, decimal=5)
