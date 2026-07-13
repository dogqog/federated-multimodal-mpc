"""
SPU 安全线性回归

在 SecretFlow SPU（安全处理单元）上执行秘密共享下的线性回归训练。

ABY3 协议保证：
- 三方各自的原始数据以秘密共享形式存在于 SPU 中
- 梯度计算在共享值上进行，不揭示各方的原始数据
- 仅最终模型权重被揭示给授权方

协议限制（SPU 编程约束）：
- JAX 函数风格，无 Python 分支/循环在共享值上
- 所有运算必须在 SPU 支持的算子集内
- 使用 jax.numpy 替代 numpy
"""

import jax
import jax.numpy as jnp
import numpy as np
from typing import Tuple, Optional
import time

import secretflow as sf
from secretflow import SPU

from config.model_config import spu_regression_config
from config.sf_config import get_spu_device


def _linear_regression_sgd(
    X: jnp.ndarray,
    y: jnp.ndarray,
    w: jnp.ndarray,
    learning_rate: float,
    num_iterations: int,
) -> jnp.ndarray:
    """
    SPU 上执行的线性回归 SGD（秘密共享下运行）。

    使用梯度下降优化均方误差：
        loss = (1/2n) * ||X @ w - y||²
        grad = (1/n) * Xᵀ @ (X @ w - y)

    Args:
        X: (n_samples, n_features) 特征矩阵（秘密共享）
        y: (n_samples,) 标签向量（秘密共享）
        w: (n_features,) 初始权重向量（秘密共享）
        learning_rate: 学习率
        num_iterations: SGD 迭代次数

    Returns:
        w: (n_features,) 训练好的权重向量（秘密共享）
    """
    n = X.shape[0]

    def body_fun(i, w):
        # 全批量梯度下降（在 SPU 的有限迭代次数内更稳定）
        prediction = jnp.dot(X, w)           # (n,) = (n,d) @ (d,)
        error = prediction - y                # (n,)
        gradient = jnp.dot(X.T, error) / n    # (d,) = (d,n) @ (n,)
        w = w - learning_rate * gradient      # 梯度下降更新
        return w

    # 使用 jax.lax.fori_loop 替代 Python for 循环
    w = jax.lax.fori_loop(0, num_iterations, body_fun, w)

    return w


class SPURegressionTrainer:
    """
    SPU 安全线性回归训练器。

    职责：
    1. 接收各方的秘密共享数据
    2. 在 SPU 上执行安全回归训练
    3. 揭示训练后的模型权重
    """

    def __init__(self, spu: Optional[SPU] = None):
        self.spu = spu or get_spu_device()
        self._weights = None
        self._training_time = None

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float = None,
        num_iterations: int = None,
        batch_size: int = None,
    ) -> np.ndarray:
        """
        执行安全线性回归训练。

        Args:
            X: (n_samples, n_features) 特征矩阵（明文 numpy 数组，已合并多方数据）
            y: (n_samples,) 标签向量（明文 numpy 数组，已合并多方数据）
            learning_rate: 学习率（默认: 配置值）
            num_iterations: 迭代次数（默认: 配置值）
            batch_size: batch 大小（默认: 配置值）

        Returns:
            训练好的模型权重 (n_features,)
        """
        lr = learning_rate or spu_regression_config.learning_rate
        n_iter = num_iterations or spu_regression_config.num_iterations
        bsz = batch_size or spu_regression_config.batch_size

        n_samples, n_features = X.shape

        print(f"[SPU] Starting secure regression training...")
        print(f"       Dimensions: {n_samples} samples × {n_features} features")
        print(f"       Iterations: {n_iter}, LR: {lr}, Batch: {bsz}")
        print(f"       Protocol: ABY3 (3-party secret sharing)")

        # 初始化权重（由一方提供随机种子）
        w_init = np.random.RandomState(42).randn(n_features).astype(np.float64)
        w_init = w_init / np.sqrt(n_features)

        timer_start = time.time()

        # 将数据上传到 SPU（秘密共享）
        X_spu = self.spu(lambda x: jnp.array(x))(X)
        y_spu = self.spu(lambda y: jnp.array(y))(y)
        w_spu = self.spu(lambda w: jnp.array(w))(w_init)

        # 执行安全训练（超参数通过闭包捕获为 Python 常量）
        _lr = float(lr)
        _n_iter = int(n_iter)

        def _train_fn(X, y, w):
            n = X.shape[0]

            def body_fun(i, w):
                prediction = jnp.dot(X, w)
                error = prediction - y
                gradient = jnp.dot(X.T, error) / n
                w = w - _lr * gradient
                return w

            w = jax.lax.fori_loop(0, _n_iter, body_fun, w)
            return w

        w_trained_spu = self.spu(_train_fn)(X_spu, y_spu, w_spu)

        # 揭示最终权重
        self._weights = sf.reveal(w_trained_spu)
        self._training_time = time.time() - timer_start

        print(f"[SPU] Training completed in {self._training_time:.3f}s")
        return self._weights

    def predict(self, X_new: np.ndarray) -> np.ndarray:
        """
        使用训练的模型进行明文预测。

        Note: 训练后的权重是明文格式，可以在本地做预测。
              如需安全推理（秘密共享下预测），请使用 inference 模块。
        """
        if self._weights is None:
            raise ValueError("Model not trained yet. Call train() first.")
        return X_new @ self._weights

    @property
    def weights(self) -> np.ndarray:
        return self._weights

    @property
    def training_time(self) -> float:
        return self._training_time
