"""
SPU 安全推理

在秘密共享下对新样本执行安全前向推理。
新样本特征以秘密共享形式输入 SPU，模型权重在 SPU 内计算预测结果。

支持：
- 线性回归：返回原始预测值
- 二分类逻辑回归：返回 sigmoid 概率
- Softmax 多分类：返回 softmax 概率
"""

import jax
import jax.numpy as jnp
import numpy as np
from typing import Optional

import secretflow as sf
from secretflow import SPU

from config.sf_config import get_spu_device


class SPUInferenceEngine:
    """
    安全推理引擎。

    支持三种模式：
    1. 纯安全推理：特征和权重均在 SPU 上，结果秘密共享
    2. 混合推理：明文权重 + 秘密共享特征（更高效）
    3. 本地推理：完全明文推理

    根据 reg_type 自动选择预测方式：
    - "linear":   返回原始预测值
    - "logistic": 返回 sigmoid 概率或二分类标签
    - "softmax":  返回 softmax 概率或 argmax 类别
    """

    def __init__(self, spu: Optional[SPU] = None, reg_type: str = "linear"):
        self.spu = spu or get_spu_device()
        self.reg_type = reg_type
        self._weights_spu = None

    def load_weights_secure(self, weights: np.ndarray):
        """
        将模型权重秘密共享到 SPU 上。

        Args:
            weights: (n_features,) 或 (n_features, n_classes) 明文模型权重
        """
        self._weights_spu = self.spu(lambda w: jnp.array(w.astype(np.float64)))(weights)
        print(f"[Inference] Weights loaded to SPU: {weights.shape}")

    def predict_secure(
        self, X_new: np.ndarray, reveal_to: str = "alice", batch_size: int = 8192
    ) -> np.ndarray:
        """
        对新样本执行安全推理（返回连续值）。

        "linear":   X_new @ weights 的原始值
        "logistic": sigmoid(X_new @ weights) 概率
        "softmax":  softmax(X_new @ weights) 概率

        Args:
            X_new: (n_samples, n_features) 新样本特征（明文）
            reveal_to: 结果揭示给哪一方

        Returns:
            "linear"/"logistic": (n_samples,)
            "softmax":  (n_samples, n_classes)
        """
        if self._weights_spu is None:
            raise ValueError("Weights not loaded. Call load_weights_secure() first.")

        print(f"[Inference] Secure prediction on {X_new.shape[0]} samples (chunk={batch_size})...")

        # reg_type 通过闭包捕获（Python 字符串常量，不进入 SPU 参数）
        _reg_type = self.reg_type

        def _predict_fn(X, w):
            logits = jnp.dot(X, w)
            if _reg_type == "logistic":
                return jax.nn.sigmoid(logits)
            elif _reg_type == "softmax":
                return jax.nn.softmax(logits, axis=1)
            return logits

        # 分批推理：避免一次性把全部样本塞进 SPU 做超大 matmul 导致内存峰值过高 / actor OOM
        preds = []
        for i in range(0, X_new.shape[0], batch_size):
            chunk = X_new[i : i + batch_size]
            X_spu = self.spu(lambda x: jnp.array(x.astype(np.float64)))(chunk)
            y_chunk = self.spu(_predict_fn)(X_spu, self._weights_spu)
            preds.append(sf.reveal(y_chunk))
        return np.concatenate(preds, axis=0)

    def predict_class_secure(
        self, X_new: np.ndarray, reveal_to: str = "alice", batch_size: int = 8192
    ) -> np.ndarray:
        """
        对新样本执行安全推理（返回离散类别）。

        "linear":   返回原始预测值（无类别概念）
        "logistic": 返回 {0, 1} 二分类标签
        "softmax":  返回 argmax 类别索引

        Args:
            X_new: (n_samples, n_features)
            reveal_to: 结果揭示给哪一方

        Returns:
            (n_samples,) 离散预测结果
        """
        if self._weights_spu is None:
            raise ValueError("Weights not loaded. Call load_weights_secure() first.")

        print(f"[Inference] Secure class prediction on {X_new.shape[0]} samples (chunk={batch_size})...")

        _reg_type = self.reg_type

        def _predict_class_fn(X, w):
            logits = jnp.dot(X, w)
            if _reg_type == "logistic":
                return jnp.array(jax.nn.sigmoid(logits) > 0.5, dtype=jnp.int32)
            elif _reg_type == "softmax":
                return jnp.argmax(jax.nn.softmax(logits, axis=1), axis=1)
            return logits

        # 分批推理：避免一次性把全部样本塞进 SPU 做超大 matmul 导致内存峰值过高 / actor OOM
        preds = []
        for i in range(0, X_new.shape[0], batch_size):
            chunk = X_new[i : i + batch_size]
            X_spu = self.spu(lambda x: jnp.array(x.astype(np.float64)))(chunk)
            y_chunk = self.spu(_predict_class_fn)(X_spu, self._weights_spu)
            preds.append(sf.reveal(y_chunk))
        return np.concatenate(preds, axis=0)

    def predict_local(self, X_new: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """
        本地明文推理（不需要安全保护时的快速推理）。

        Args:
            X_new: (n_samples, n_features)
            weights: (n_features,) 或 (n_features, n_classes)

        Returns:
            "linear":   (n_samples,) 原始值
            "logistic": (n_samples,) sigmoid 概率
            "softmax":  (n_samples, n_classes) softmax 概率
        """
        logits = X_new @ weights
        if self.reg_type == "logistic":
            return 1.0 / (1.0 + np.exp(-np.clip(logits, -100, 100)))
        elif self.reg_type == "softmax":
            exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
            return exp_logits / exp_logits.sum(axis=1, keepdims=True)
        return logits

    def predict_class_local(self, X_new: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """
        本地明文类别推理。

        Args:
            X_new: (n_samples, n_features)
            weights: (n_features,) 或 (n_features, n_classes)

        Returns:
            "linear":   (n_samples,) 原始值
            "logistic": (n_samples,) {0, 1} 标签
            "softmax":  (n_samples,) argmax 类别索引
        """
        probs = self.predict_local(X_new, weights)
        if self.reg_type == "logistic":
            return (probs > 0.5).astype(np.int32)
        elif self.reg_type == "softmax":
            return np.argmax(probs, axis=1)
        return probs