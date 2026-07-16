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
        prediction = jnp.dot(X, w)           # (n,) = (n,d) @ (d,)
        error = prediction - y                # (n,)
        gradient = jnp.dot(X.T, error) / n    # (d,) = (d,n) @ (n,)
        w = w - learning_rate * gradient      # 梯度下降更新
        return w

    w = jax.lax.fori_loop(0, num_iterations, body_fun, w)
    return w


def _logistic_regression_sgd(
    X: jnp.ndarray,
    y: jnp.ndarray,
    w: jnp.ndarray,
    learning_rate: float,
    num_iterations: int,
) -> jnp.ndarray:
    """
    SPU 上执行的二分类逻辑回归 SGD（秘密共享下运行）。

    使用梯度下降优化二分类交叉熵：
        loss = -mean(y * log(sigmoid(Xw)) + (1-y) * log(1 - sigmoid(Xw)))
        grad = (1/n) * Xᵀ @ (sigmoid(Xw) - y)

    Args:
        X: (n_samples, n_features) 特征矩阵（秘密共享）
        y: (n_samples,) 标签向量（秘密共享，值域 {0, 1}）
        w: (n_features,) 初始权重向量（秘密共享）
        learning_rate: 学习率
        num_iterations: SGD 迭代次数

    Returns:
        w: (n_features,) 训练好的权重向量（秘密共享）
    """
    n = X.shape[0]

    def body_fun(i, w):
        logits = jnp.dot(X, w)                     # (n,)
        prediction = jax.nn.sigmoid(logits)         # (n,)
        error = prediction - y                      # (n,)
        gradient = jnp.dot(X.T, error) / n          # (d,)
        w = w - learning_rate * gradient
        return w

    w = jax.lax.fori_loop(0, num_iterations, body_fun, w)
    return w


def _softmax_regression_sgd(
    X: jnp.ndarray,
    y: jnp.ndarray,
    w: jnp.ndarray,
    learning_rate: float,
    num_iterations: int,
    num_classes: int,
) -> jnp.ndarray:
    """
    SPU 上执行的 Softmax 多分类回归 SGD（秘密共享下运行）。

    使用梯度下降优化多分类交叉熵：
        loss = -mean(sum(y_onehot * log(softmax(XW))))
        grad = (1/n) * Xᵀ @ (softmax(XW) - y_onehot)

    Args:
        X: (n_samples, n_features) 特征矩阵（秘密共享）
        y: (n_samples,) 标签向量（秘密共享，整数类别索引 [0, num_classes)）
        w: (n_features, n_classes) 初始权重矩阵（秘密共享）
        learning_rate: 学习率
        num_iterations: SGD 迭代次数
        num_classes: 类别总数

    Returns:
        w: (n_features, n_classes) 训练好的权重矩阵（秘密共享）
    """
    n = X.shape[0]
    y_onehot = jax.nn.one_hot(y, num_classes)  # (n, c)

    def body_fun(i, w):
        logits = jnp.dot(X, w)                     # (n, d) @ (d, c) -> (n, c)
        prediction = jax.nn.softmax(logits, axis=1)  # (n, c)
        error = prediction - y_onehot               # (n, c)
        gradient = jnp.dot(X.T, error) / n          # (d, n) @ (n, c) -> (d, c)
        w = w - learning_rate * gradient
        return w

    w = jax.lax.fori_loop(0, num_iterations, body_fun, w)
    return w


class SPURegressionTrainer:
    """
    SPU 安全回归训练器。

    支持三种回归类型：
    - "linear":   线性回归（MSE 损失），权重形状 (d,)
    - "logistic": 二分类逻辑回归（sigmoid + BCE），权重形状 (d,)
    - "softmax":  多分类 Softmax 回归（softmax + CCE），权重形状 (d, c)

    职责：
    1. 接收各方的秘密共享数据
    2. 在 SPU 上执行安全回归训练
    3. 揭示训练后的模型权重
    """

    def __init__(self, spu: Optional[SPU] = None, reg_type: str = "linear"):
        self.spu = spu or get_spu_device()
        self.reg_type = reg_type
        self._weights = None
        self._training_time = None

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float = None,
        num_iterations: int = None,
        batch_size: int = None,
        reg_type: str = None,
        num_classes: int = None,
    ) -> np.ndarray:
        """
        执行安全回归训练。

        Args:
            X: (n_samples, n_features) 特征矩阵（明文 numpy 数组，已合并多方数据）
            y: (n_samples,) 标签向量（明文 numpy 数组，已合并多方数据）
            learning_rate: 学习率（默认: 配置值）
            num_iterations: 迭代次数（默认: 配置值）
            batch_size: batch 大小（默认: 配置值）
            reg_type: 回归类型（默认: 构造时传入的值或配置值）
            num_classes: 分类数（仅 reg_type="softmax" 时需要）

        Returns:
            训练好的模型权重
            "linear"/"logistic": (n_features,)
            "softmax":  (n_features, n_classes)
        """
        lr = learning_rate or spu_regression_config.learning_rate
        n_iter = num_iterations or spu_regression_config.num_iterations
        bsz = batch_size or spu_regression_config.batch_size
        reg = reg_type or self.reg_type or spu_regression_config.reg_type
        n_classes = num_classes or spu_regression_config.num_classes

        n_samples, n_features = X.shape

        print(f"[SPU] Starting secure {reg} regression training...")
        print(f"       Dimensions: {n_samples} samples × {n_features} features")
        print(f"       Iterations: {n_iter}, LR: {lr}, Batch: {bsz}")
        print(f"       Protocol: ABY3 (3-party secret sharing)")

        # 权重初始化
        if reg == "softmax":
            w_init = np.zeros((n_features, n_classes), dtype=np.float64)
        elif reg == "logistic":
            w_init = np.zeros(n_features, dtype=np.float64)
        else:
            w_init = np.random.RandomState(42).randn(n_features).astype(np.float64)
            w_init = w_init / np.sqrt(n_features)

        # 分类标签预处理：确保整数类型
        if reg in ("logistic", "softmax"):
            y = y.astype(np.int32)

        timer_start = time.time()

        # 将数据上传到 SPU（秘密共享）
        X_spu = self.spu(lambda x: jnp.array(x))(X)
        y_spu = self.spu(lambda y: jnp.array(y))(y)
        w_spu = self.spu(lambda w: jnp.array(w))(w_init)

        # 执行安全训练（超参数通过闭包捕获为 Python 常量）
        _lr = float(lr)
        _n_iter = int(n_iter)

        if reg == "logistic":
            def _train_fn(X, y, w):
                return _logistic_regression_sgd(X, y, w, _lr, _n_iter)
        elif reg == "softmax":
            def _train_fn(X, y, w):
                return _softmax_regression_sgd(X, y, w, _lr, _n_iter, n_classes)
        else:
            def _train_fn(X, y, w):
                return _linear_regression_sgd(X, y, w, _lr, _n_iter)

        w_trained_spu = self.spu(_train_fn)(X_spu, y_spu, w_spu)

        # 揭示最终权重
        self._weights = sf.reveal(w_trained_spu)
        self._training_time = time.time() - timer_start

        print(f"[SPU] Training completed in {self._training_time:.3f}s")
        return self._weights

    def predict(self, X_new: np.ndarray) -> np.ndarray:
        """
        使用训练的模型进行明文预测。

        返回原始 logits（不经过 sigmoid/softmax），
        以便调用方自行决定如何处理。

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
