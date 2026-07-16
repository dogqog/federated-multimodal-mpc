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


def generate_binary_classification_data(n_samples=500, n_features=20, noise=0.1, seed=42):
    """生成二分类测试数据（返回明文 numpy 数组）"""
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, n_features)
    w_true = rng.randn(n_features) / np.sqrt(n_features)
    logits = X @ w_true
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (probs > 0.5 + noise * (rng.rand(n_samples) - 0.5)).astype(np.int32)
    return X, y, w_true


def generate_multiclass_data(n_samples=500, n_features=20, n_classes=10, seed=42):
    """生成多分类测试数据（返回明文 numpy 数组）"""
    rng = np.random.RandomState(seed)
    W = rng.randn(n_features, n_classes) / np.sqrt(n_features)
    X = rng.randn(n_samples, n_features)
    logits = X @ W
    y = np.argmax(logits, axis=1).astype(np.int32)
    return X, y, W


class TestBackwardCompatibility:
    """向后兼容性测试：确保 reg_type 参数不破坏现有行为"""

    def test_linear_regression_default(self, spu):
        """默认 reg_type='linear' 行为与之前一致"""
        X, y, _ = generate_test_data(n_samples=200, n_features=10)

        X_spu, y_spu = upload_to_spu(spu, X, y)

        # 旧风格：无 reg_type 参数
        trainer_old = SPURegressionTrainer(spu)
        w_old = trainer_old.train(
            X_spu, y_spu, learning_rate=0.01, num_iterations=50,
        )

        # 新风格：显式 reg_type="linear"
        trainer_new = SPURegressionTrainer(spu, reg_type="linear")
        w_new = trainer_new.train(
            X_spu, y_spu, learning_rate=0.01, num_iterations=50,
        )

        np.testing.assert_array_almost_equal(w_old, w_new, decimal=10)


class TestBinaryLogisticRegression:
    """二分类逻辑回归测试"""

    def test_logistic_converge(self, spu):
        """测试逻辑回归收敛"""
        X, y, _ = generate_binary_classification_data(n_samples=200, n_features=10)

        # 直接传入明文数据，train() 内部会上传到 SPU
        trainer = SPURegressionTrainer(spu, reg_type="logistic")
        weights = trainer.train(
            X, y, learning_rate=0.01, num_iterations=100,
        )

        assert weights.shape == (10,), f"Expected (10,), got {weights.shape}"

        # 检查准确率 > 0.8
        y_pred = (X @ weights > 0).astype(np.int32)
        acc = np.mean(y_pred == y)
        assert acc > 0.8, f"Logistic accuracy {acc} < 0.8"

    def test_logistic_reproducibility(self, spu):
        """测试逻辑回归可复现性"""
        X, y, _ = generate_binary_classification_data(n_samples=100, n_features=5)

        trainer1 = SPURegressionTrainer(spu, reg_type="logistic")
        w1 = trainer1.train(
            X, y, learning_rate=0.01, num_iterations=50,
        )

        trainer2 = SPURegressionTrainer(spu, reg_type="logistic")
        w2 = trainer2.train(
            X, y, learning_rate=0.01, num_iterations=50,
        )

        # 零初始化，权重应完全一致
        np.testing.assert_array_almost_equal(w1, w2, decimal=10)


class TestSoftmaxRegression:
    """Softmax 多分类回归测试"""

    def test_softmax_converge(self, spu):
        """测试 softmax 回归收敛"""
        X, y, _ = generate_multiclass_data(n_samples=300, n_features=15, n_classes=5)

        trainer = SPURegressionTrainer(spu, reg_type="softmax")
        weights = trainer.train(
            X, y, learning_rate=0.01, num_iterations=100, num_classes=5,
        )

        assert weights.shape == (15, 5), f"Expected (15, 5), got {weights.shape}"

        # 检查准确率 > 0.8
        y_pred = np.argmax(X @ weights, axis=1)
        acc = np.mean(y_pred == y)
        assert acc > 0.8, f"Softmax accuracy {acc} < 0.8"

    def test_softmax_reproducibility(self, spu):
        """测试 softmax 回归可复现性"""
        X, y, _ = generate_multiclass_data(n_samples=100, n_features=5, n_classes=4)

        trainer1 = SPURegressionTrainer(spu, reg_type="softmax")
        w1 = trainer1.train(
            X, y, learning_rate=0.01, num_iterations=50, num_classes=4,
        )

        trainer2 = SPURegressionTrainer(spu, reg_type="softmax")
        w2 = trainer2.train(
            X, y, learning_rate=0.01, num_iterations=50, num_classes=4,
        )

        np.testing.assert_array_almost_equal(w1, w2, decimal=10)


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
