"""
SPU 安全推理

在秘密共享下对新样本执行安全前向推理。
新样本特征以秘密共享形式输入 SPU，模型权重在 SPU 内计算预测结果。
"""

import jax.numpy as jnp
import numpy as np
from typing import Optional

import secretflow as sf
from secretflow import SPU

from config.sf_config import get_spu_device


def _secure_predict(
    X: jnp.ndarray,
    w: jnp.ndarray,
) -> jnp.ndarray:
    """
    SPU 上执行的安全前向推理。

    Args:
        X: (n_samples, n_features) 秘密共享特征矩阵
        w: (n_features,) 秘密共享模型权重

    Returns:
        (n_samples,) 秘密共享预测结果
    """
    return jnp.dot(X, w)


class SPUInferenceEngine:
    """
    安全推理引擎。

    支持两种模式：
    1. 纯安全推理：特征和权重均在 SPU 上，结果秘密共享
    2. 混合推理：明文权重 + 秘密共享特征（更高效）
    """

    def __init__(self, spu: Optional[SPU] = None):
        self.spu = spu or get_spu_device()
        self._weights_spu = None

    def load_weights_secure(self, weights: np.ndarray):
        """
        将模型权重秘密共享到 SPU 上。

        Args:
            weights: (n_features,) 明文模型权重
        """
        self._weights_spu = self.spu(lambda w: jnp.array(w.astype(np.float64)))(weights)
        print(f"[Inference] Weights loaded to SPU: {weights.shape}")

    def predict_secure(
        self, X_new: np.ndarray, reveal_to: str = "alice"
    ) -> np.ndarray:
        """
        对新样本执行安全推理。

        Args:
            X_new: (n_samples, n_features) 新样本特征（明文）
            reveal_to: 结果揭示给哪一方

        Returns:
            (n_samples,) 预测结果
        """
        if self._weights_spu is None:
            raise ValueError("Weights not loaded. Call load_weights_secure() first.")

        print(f"[Inference] Secure prediction on {X_new.shape[0]} samples...")

        # 将新样本上传到 SPU（秘密共享）
        X_spu = self.spu(lambda x: jnp.array(x.astype(np.float64)))(X_new)

        # 执行安全推理
        y_pred_spu = self.spu(_secure_predict)(X_spu, self._weights_spu)

        # 揭示结果
        y_pred = sf.reveal(y_pred_spu)
        return y_pred

    def predict_local(self, X_new: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """
        本地明文推理（不需要安全保护时的快速推理）。

        Args:
            X_new: (n_samples, n_features)
            weights: (n_features,)

        Returns:
            (n_samples,)
        """
        return X_new @ weights
