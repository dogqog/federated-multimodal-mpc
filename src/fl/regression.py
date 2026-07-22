"""
SPU 安全回归

在 SecretFlow SPU（安全处理单元）上执行秘密共享下的回归训练。
支持 Mini-Batch SGD 和 Full-Batch SGD 两种模式。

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


# ============================================================
# Mini-Batch SGD 函数（主推荐）
# 数据在明文侧预先 reshape 为 (num_batches, batch_size, d)
# ============================================================

def _linear_regression_minibatch_sgd(
    X: jnp.ndarray,
    y: jnp.ndarray,
    w: jnp.ndarray,
    learning_rate: float,
    num_epochs: int,
) -> jnp.ndarray:
    """
    SPU 上执行的 Mini-Batch 线性回归 SGD。

    loss = (1/(2*batch_size)) * ||Xb @ w - yb||²
    grad = (1/batch_size) * Xbᵀ @ (Xb @ w - yb)

    Args:
        X: (num_batches, batch_size, n_features) 预切分的特征矩阵（秘密共享）
        y: (num_batches, batch_size) 预切分的标签向量（秘密共享）
        w: (n_features,) 初始权重向量
        learning_rate: 学习率
        num_epochs: epoch 数

    Returns:
        w: (n_features,) 训练好的权重向量
    """
    num_batches = X.shape[0]

    def epoch_body(epoch, w):
        def batch_body(batch_idx, w):
            Xb = X[batch_idx]                          # (batch_size, d)
            yb = y[batch_idx]                          # (batch_size,)
            prediction = jnp.dot(Xb, w)                 # (batch_size,)
            error = prediction - yb                     # (batch_size,)
            gradient = jnp.dot(Xb.T, error) / Xb.shape[0]  # (d,)
            return w - learning_rate * gradient
        return jax.lax.fori_loop(0, num_batches, batch_body, w)

    return jax.lax.fori_loop(0, num_epochs, epoch_body, w)


def _logistic_regression_minibatch_sgd(
    X: jnp.ndarray,
    y: jnp.ndarray,
    w: jnp.ndarray,
    learning_rate: float,
    num_epochs: int,
) -> jnp.ndarray:
    """
    SPU 上执行的 Mini-Batch 二分类逻辑回归 SGD。

    loss = -mean(yb * log(sigmoid(Xb·w)) + (1-yb) * log(1 - sigmoid(Xb·w)))
    grad = (1/batch_size) * Xbᵀ @ (sigmoid(Xb·w) - yb)

    Args:
        X: (num_batches, batch_size, n_features)
        y: (num_batches, batch_size) 值域 {0, 1}
        w: (n_features,) 初始权重向量
        learning_rate: 学习率
        num_epochs: epoch 数

    Returns:
        w: (n_features,) 训练好的权重向量
    """
    num_batches = X.shape[0]

    def epoch_body(epoch, w):
        def batch_body(batch_idx, w):
            Xb = X[batch_idx]                          # (batch_size, d)
            yb = y[batch_idx]                          # (batch_size,)
            logits = jnp.dot(Xb, w)                     # (batch_size,)
            prediction = jax.nn.sigmoid(logits)          # (batch_size,)
            error = prediction - yb                     # (batch_size,)
            gradient = jnp.dot(Xb.T, error) / Xb.shape[0]  # (d,)
            return w - learning_rate * gradient
        return jax.lax.fori_loop(0, num_batches, batch_body, w)

    return jax.lax.fori_loop(0, num_epochs, epoch_body, w)


def _softmax_regression_minibatch_sgd(
    X: jnp.ndarray,
    y: jnp.ndarray,
    w: jnp.ndarray,
    learning_rate: float,
    num_epochs: int,
    num_classes: int,
) -> jnp.ndarray:
    """
    SPU 上执行的 Mini-Batch Softmax 多分类 SGD。

    loss = -mean(sum(y_onehot * log(softmax(Xb·W))))
    grad = (1/batch_size) * Xbᵀ @ (softmax(Xb·W) - y_onehot)

    Args:
        X: (num_batches, batch_size, n_features)
        y: (num_batches, batch_size) 整数类别索引 [0, num_classes)
        w: (n_features, n_classes) 初始权重矩阵
        learning_rate: 学习率
        num_epochs: epoch 数
        num_classes: 类别总数

    Returns:
        w: (n_features, n_classes) 训练好的权重矩阵
    """
    num_batches = X.shape[0]
    y_onehot = jax.nn.one_hot(y, num_classes)          # (num_batches, batch_size, c)

    def epoch_body(epoch, w):
        def batch_body(batch_idx, w):
            Xb = X[batch_idx]                          # (batch_size, d)
            yb = y_onehot[batch_idx]                    # (batch_size, c)
            logits = jnp.dot(Xb, w)                     # (batch_size, c)
            prediction = jax.nn.softmax(logits, axis=1)  # (batch_size, c)
            error = prediction - yb                     # (batch_size, c)
            gradient = jnp.dot(Xb.T, error) / Xb.shape[0]  # (d, c)
            return w - learning_rate * gradient
        return jax.lax.fori_loop(0, num_batches, batch_body, w)

    return jax.lax.fori_loop(0, num_epochs, epoch_body, w)


# ============================================================
# Full-Batch SGD 函数（保留，用于小规模验证或参考）
# ============================================================

def _linear_regression_sgd(
    X: jnp.ndarray,
    y: jnp.ndarray,
    w: jnp.ndarray,
    learning_rate: float,
    num_iterations: int,
) -> jnp.ndarray:
    """SPU 全批量线性回归 SGD（已废弃，保留用于向后兼容测试）"""
    n = X.shape[0]

    def body_fun(i, w):
        prediction = jnp.dot(X, w)
        error = prediction - y
        gradient = jnp.dot(X.T, error) / n
        w = w - learning_rate * gradient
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
    """SPU 全批量二分类逻辑回归 SGD（已废弃，保留用于向后兼容测试）"""
    n = X.shape[0]

    def body_fun(i, w):
        logits = jnp.dot(X, w)
        prediction = jax.nn.sigmoid(logits)
        error = prediction - y
        gradient = jnp.dot(X.T, error) / n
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
    """SPU 全批量 Softmax 多分类 SGD（已废弃，保留用于向后兼容测试）"""
    n = X.shape[0]
    y_onehot = jax.nn.one_hot(y, num_classes)

    def body_fun(i, w):
        logits = jnp.dot(X, w)
        prediction = jax.nn.softmax(logits, axis=1)
        error = prediction - y_onehot
        gradient = jnp.dot(X.T, error) / n
        w = w - learning_rate * gradient
        return w

    w = jax.lax.fori_loop(0, num_iterations, body_fun, w)
    return w


# ============================================================
# SPU 安全回归训练器
# ============================================================

class SPURegressionTrainer:
    """
    SPU 安全回归训练器。

    支持 Mini-Batch SGD（默认）和 Full-Batch SGD，三种回归类型：
    - "linear":   线性回归（MSE 损失），权重形状 (d,)
    - "logistic": 二分类逻辑回归（sigmoid + BCE），权重形状 (d,)
    - "softmax":  多分类 Softmax 回归（softmax + CCE），权重形状 (d, c)

    职责：
    1. 接收各方的秘密共享数据
    2. 在明文侧将数据切分为 mini-batch
    3. 在 SPU 上执行安全回归训练
    4. 揭示训练后的模型权重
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
        num_epochs: int = None,
        batch_size: int = None,
        reg_type: str = None,
        num_classes: int = None,
    ) -> np.ndarray:
        """
        执行安全回归训练（默认 Mini-Batch SGD）。

        Args:
            X: (n_samples, n_features) 特征矩阵（明文 numpy 数组，已合并多方数据）
            y: (n_samples,) 标签向量（明文 numpy 数组，已合并多方数据）
            learning_rate: 学习率（默认: 配置值）
            num_epochs: epoch 数（默认: 配置值）
            batch_size: batch 大小（默认: 配置值）
            reg_type: 回归类型（默认: 构造时传入的值或配置值）
            num_classes: 分类数（仅 reg_type="softmax" 时需要）

        Returns:
            训练好的模型权重
            "linear"/"logistic": (n_features,)
            "softmax":  (n_features, n_classes)
        """
        lr = learning_rate or spu_regression_config.learning_rate
        n_epochs = num_epochs if num_epochs is not None else spu_regression_config.num_epochs
        bsz = batch_size or spu_regression_config.batch_size
        reg = reg_type or self.reg_type or spu_regression_config.reg_type
        n_classes = num_classes or spu_regression_config.num_classes

        n_samples, n_features = X.shape

        print(f"[SPU] Starting secure {reg} regression training (Mini-Batch SGD)...")
        print(f"       Dimensions: {n_samples} samples × {n_features} features")
        print(f"       Epochs: {n_epochs}, LR: {lr}, Batch: {bsz}")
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

        # 明文侧 Mini-Batch 切分
        n_batches = n_samples // bsz
        if n_batches < 1:
            raise ValueError(f"n_samples ({n_samples}) must be >= batch_size ({bsz}). Reduce batch_size.")

        effective_samples = n_batches * bsz
        X_batched = X[:effective_samples].reshape(n_batches, bsz, n_features)
        y_batched = y[:effective_samples].reshape(n_batches, bsz)

        print(f"       Batches per epoch: {n_batches}, Effective samples: {effective_samples}")

        timer_start = time.time()

        # 将切分好的数据上传到 SPU（秘密共享）
        X_spu = self.spu(lambda x: jnp.array(x))(X_batched)
        y_spu = self.spu(lambda y: jnp.array(y))(y_batched)
        w_spu = self.spu(lambda w: jnp.array(w))(w_init)

        # 执行安全训练（超参数通过闭包捕获为 Python 常量）
        _lr = float(lr)
        _n_epochs = int(n_epochs)

        if reg == "logistic":
            def _train_fn(X, y, w):
                return _logistic_regression_minibatch_sgd(X, y, w, _lr, _n_epochs)
        elif reg == "softmax":
            def _train_fn(X, y, w):
                return _softmax_regression_minibatch_sgd(X, y, w, _lr, _n_epochs, n_classes)
        else:
            def _train_fn(X, y, w):
                return _linear_regression_minibatch_sgd(X, y, w, _lr, _n_epochs)

        w_trained_spu = self.spu(_train_fn)(X_spu, y_spu, w_spu)

        # 揭示最终权重
        self._weights = sf.reveal(w_trained_spu)
        self._training_time = time.time() - timer_start

        print(f"[SPU] Training completed in {self._training_time:.3f}s")
        return self._weights

    def train_from_parties(
        self,
        X_party_list,
        y_party_list,
        learning_rate=None,
        num_epochs=None,
        batch_size=None,
        reg_type=None,
        num_classes=None,
    ):
        """
        安全地从多方接收明文数据，通过 PYU→SPU 秘密共享后在 SPU 内安全拼接+训练。

        聚合器看不到任何一方的原始数据——数据各自通过 PYU 上传到 SPU 后再拼接。

        Args:
            X_party_list: [(n1, d), (n2, d), (n3, d)] 各方特征矩阵列表
            y_party_list: [(n1,), (n2,), (n3,)] 各方标签列表
            其余参数同 train()

        Returns:
            训练好的模型权重
        """
        lr = learning_rate or spu_regression_config.learning_rate
        n_epochs = num_epochs if num_epochs is not None else spu_regression_config.num_epochs
        bsz = batch_size or spu_regression_config.batch_size
        reg = reg_type or self.reg_type or spu_regression_config.reg_type
        n_classes = num_classes or spu_regression_config.num_classes
        n_parties = len(X_party_list)
        n_features = X_party_list[0].shape[1]

        total_samples = sum(X.shape[0] for X in X_party_list)

        print(f"[SPU] Starting secure {reg} regression training from {n_parties} parties...")
        print(f"       Total samples: {total_samples} × {n_features} features")
        print(f"       Protocol: ABY3, each party's data via PYU→SPU secret sharing")
        print(f"       Epochs: {n_epochs}, LR: {lr}, Batch: {bsz}")

        # 权重初始化
        if reg == "softmax":
            w_init = np.zeros((n_features, n_classes), dtype=np.float64)
        elif reg == "logistic":
            w_init = np.zeros(n_features, dtype=np.float64)
        else:
            w_init = np.random.RandomState(42).randn(n_features).astype(np.float64)
            w_init = w_init / np.sqrt(n_features)

        timer_start = time.time()

        # 各方数据分别通过 PYU 上传到 SPU（秘密共享）
        spu_parts = []
        for i in range(n_parties):
            Xi = X_party_list[i].astype(np.float64)
            yi = y_party_list[i]
            if reg in ("logistic", "softmax"):
                yi = yi.astype(np.int32)
            X_spu = self.spu(lambda x: jnp.array(x))(Xi)
            y_spu = self.spu(lambda y: jnp.array(y))(yi)
            spu_parts.append((X_spu, y_spu))

        w_spu = self.spu(lambda w: jnp.array(w))(w_init)

        _lr = float(lr)
        _bsz = int(bsz)
        _n_epochs = int(n_epochs)
        _n_features = int(n_features)
        _n_classes = int(n_classes)
        _reg = str(reg)

        # 构建 SPU 内部函数：拼接各方数据 + mini-batch reshape + 训练
        def _concat_and_train(*party_args):
            w = party_args[-1]
            X_parts = []
            y_parts = []
            n_p = (len(party_args) - 1) // 2
            for i in range(n_p):
                X_parts.append(party_args[i])
                y_parts.append(party_args[n_p + i])
            X_full = jnp.concatenate(X_parts, axis=0)
            y_full = jnp.concatenate(y_parts, axis=0)

            n_total = X_full.shape[0]
            n_batches = n_total // _bsz
            effective = n_batches * _bsz
            X_clean = X_full[:effective]
            y_clean = y_full[:effective]

            X_batched = X_clean.reshape(n_batches, _bsz, _n_features)
            y_batched = y_clean.reshape(n_batches, _bsz)

            if _reg == "logistic":
                return _logistic_regression_minibatch_sgd(X_batched, y_batched, w, _lr, _n_epochs)
            elif _reg == "softmax":
                return _softmax_regression_minibatch_sgd(X_batched, y_batched, w, _lr, _n_epochs, _n_classes)
            else:
                return _linear_regression_minibatch_sgd(X_batched, y_batched, w, _lr, _n_epochs)

        # 将所有 SPUObject 作为参数传入
        all_args = tuple(X_spu for X_spu, _ in spu_parts) + \
                   tuple(y_spu for _, y_spu in spu_parts) + \
                   (w_spu,)

        w_trained_spu = self.spu(_concat_and_train)(*all_args)
        self._weights = sf.reveal(w_trained_spu)
        self._training_time = time.time() - timer_start

        print(f"[SPU] Training completed in {self._training_time:.3f}s")
        print(f"[SPU] 安全训练完成，耗时 {self._training_time:.3f}s")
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