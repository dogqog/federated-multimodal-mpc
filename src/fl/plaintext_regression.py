"""
明文联邦回归（无秘密共享）

与 src/fl/regression.py 的 SPU 安全回归算法**完全一致**，唯一区别是不经过秘密共享：
- 同样将三方数据拼接后在全集上做 Mini-Batch SGD
- 同样的权重初始化、同样的梯度公式、同样的顺序切批（不打乱）
- 用 float64 numpy 直接计算，无定点量化、无通信轮次

用途：作为 SPU 安全训练的"无加密"基线，隔离出秘密共享带来的
时间开销（通信轮次）与精度影响（定点量化）。
"""

import time
import numpy as np
from typing import Optional


class PlaintextRegressionTrainer:
    """
    明文回归训练器（无秘密共享）。

    接口与 SPURegressionTrainer.train_from_parties 对齐，便于直接替换对比。
    算法（拼接 + 顺序切批 + SGD + 权重初始化）与 SPU 版本逐行对应。
    """

    def __init__(self, reg_type: str = "linear"):
        self.reg_type = reg_type
        self._weights = None
        self._training_time = None

    def train_from_parties(
        self,
        X_party_list,
        y_party_list,
        learning_rate: float,
        num_epochs: int,
        batch_size: int,
        num_classes: Optional[int] = None,
    ) -> np.ndarray:
        """
        明文地从多方接收数据，拼接后在全集上做 Mini-Batch SGD。

        与 SPURegressionTrainer.train_from_parties 的 _concat_and_train 完全对应：
        concat → 顺序 reshape → fori_loop 等价的 Python 双层循环。

        Returns:
            训练好的权重（linear/logistic: (d,); softmax: (d, c)）
        """
        reg = self.reg_type
        n_parties = len(X_party_list)
        n_features = X_party_list[0].shape[1]
        n_classes = num_classes
        total_samples = sum(X.shape[0] for X in X_party_list)

        print(f"[Plain] Starting plaintext {reg} regression training from {n_parties} parties...")
        print(f"        Total samples: {total_samples} × {n_features} features")
        print(f"        No secret sharing (direct float64 numpy computation)")
        print(f"        Epochs: {num_epochs}, LR: {learning_rate}, Batch: {batch_size}")

        # 权重初始化（与 SPU 版本一致）
        if reg == "softmax":
            w = np.zeros((n_features, n_classes), dtype=np.float64)
        elif reg == "logistic":
            w = np.zeros(n_features, dtype=np.float64)
        else:
            w = np.random.RandomState(42).randn(n_features).astype(np.float64)
            w = w / np.sqrt(n_features)

        # 拼接三方数据（与 SPU _concat_and_train 中的 jnp.concatenate 一致）
        X_full = np.concatenate([np.asarray(X, dtype=np.float64) for X in X_party_list], axis=0)
        y_full = np.concatenate([np.asarray(y) for y in y_party_list], axis=0)
        if reg in ("logistic", "softmax"):
            y_full = y_full.astype(np.int32)

        # 顺序切批（不打乱，与 SPU reshape 一致）
        n_total = X_full.shape[0]
        n_batches = n_total // batch_size
        if n_batches < 1:
            raise ValueError(
                f"n_samples ({n_total}) must be >= batch_size ({batch_size})."
            )
        effective = n_batches * batch_size
        X_batched = X_full[:effective].reshape(n_batches, batch_size, n_features)
        y_batched = y_full[:effective].reshape(n_batches, batch_size)
        print(f"        Batches per epoch: {n_batches}, Effective samples: {effective}")

        t0 = time.time()
        for _ in range(num_epochs):
            for b in range(n_batches):
                Xb = X_batched[b]            # (batch_size, d)
                yb = y_batched[b]            # (batch_size,)
                if reg == "logistic":
                    logits = Xb @ w
                    pred = 1.0 / (1.0 + np.exp(-np.clip(logits, -100, 100)))
                    grad = Xb.T @ (pred - yb) / Xb.shape[0]
                    w = w - learning_rate * grad
                elif reg == "softmax":
                    logits = Xb @ w                          # (batch_size, c)
                    logits = logits - logits.max(axis=1, keepdims=True)
                    exp = np.exp(logits)
                    probs = exp / exp.sum(axis=1, keepdims=True)
                    y_onehot = np.eye(n_classes)[yb]         # (batch_size, c)
                    grad = Xb.T @ (probs - y_onehot) / Xb.shape[0]  # (d, c)
                    w = w - learning_rate * grad
                else:  # linear
                    pred = Xb @ w
                    grad = Xb.T @ (pred - yb) / Xb.shape[0]
                    w = w - learning_rate * grad

        self._weights = w
        self._training_time = time.time() - t0
        print(f"[Plain] Training completed in {self._training_time:.3f}s")
        return self._weights

    def predict(self, X_new: np.ndarray) -> np.ndarray:
        """回归/原始 logits。"""
        if self._weights is None:
            raise ValueError("Model not trained yet. Call train_from_parties() first.")
        return X_new @ self._weights

    def predict_class(self, X_new: np.ndarray) -> np.ndarray:
        """分类预测（logistic→0/1，softmax→argmax）。"""
        if self._weights is None:
            raise ValueError("Model not trained yet. Call train_from_parties() first.")
        if self.reg_type == "logistic":
            probs = 1.0 / (1.0 + np.exp(-np.clip(X_new @ self._weights, -100, 100)))
            return (probs > 0.5).astype(np.int32)
        elif self.reg_type == "softmax":
            return np.argmax(X_new @ self._weights, axis=1).astype(np.int32)
        return X_new @ self._weights

    @property
    def weights(self) -> np.ndarray:
        return self._weights

    @property
    def training_time(self) -> float:
        return self._training_time
