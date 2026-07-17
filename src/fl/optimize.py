"""
超参数优化

在联邦环境下进行简单的网格搜索，寻找最优超参数组合。
搜索在本地进行（不涉及 MPC），找到最优参数后再执行完整的安全训练。

支持回归和分类任务的超参数搜索。
"""

import itertools
import numpy as np
from typing import Dict, List, Tuple, Callable, Optional

from config.model_config import federated_config


def grid_search(
    param_grid: Dict[str, List],
    train_fn: Callable,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    metric: str = "mse",
    reg_type: str = "linear",
    num_classes: int = 101,
) -> Tuple[Dict, float]:
    """
    简单网格搜索（在明文参考数据上运行，用于确定最佳超参数）。

    注意：超参数搜索本身不涉及隐私数据。
    确定最佳参数后，再用 MPC 执行安全训练。

    Args:
        param_grid: 参数字典 {param_name: [values]}
        train_fn: 训练函数 f(X, y, **params) -> weights
        X_train, y_train: 训练数据
        X_val, y_val: 验证数据
        metric: 评估指标
            "mse" | "mae" | "r2"（回归）
            "accuracy" | "f1"（分类）
        reg_type: 回归类型
        num_classes: 分类数（仅 reg_type="softmax" 时使用）

    Returns:
        (best_params, best_score)
    """
    keys = list(param_grid.keys())
    combinations = list(itertools.product(*param_grid.values()))

    best_params = None
    # 根据指标确定初始最优值方向
    higher_is_better = metric in ("r2", "accuracy", "f1")
    best_score = float("-inf") if higher_is_better else float("inf")

    print(f"[HPO] Grid search over {len(combinations)} combinations...")
    print(f"[HPO] Metric: {metric}, reg_type: {reg_type}")

    for combo in combinations:
        params = dict(zip(keys, combo))
        print(f"  Trying: {params}")

        # 在明文上训练参考模型
        weights = train_fn(X_train, y_train, **params, num_classes=num_classes) if reg_type == "softmax" else train_fn(X_train, y_train, **params)

        # 计算预测值
        if reg_type == "softmax":
            y_pred = X_val @ weights
            y_pred_class = np.argmax(y_pred, axis=1)
        elif reg_type == "logistic":
            y_pred = X_val @ weights
            y_pred_class = (1.0 / (1.0 + np.exp(-np.clip(y_pred, -100, 100))) > 0.5).astype(np.int32)
        else:
            y_pred = X_val @ weights

        # 计算指标
        if metric == "mse":
            score = np.mean((y_pred - y_val) ** 2)
            better = score < best_score
        elif metric == "mae":
            score = np.mean(np.abs(y_pred - y_val))
            better = score < best_score
        elif metric == "r2":
            ss_res = np.sum((y_val - y_pred) ** 2)
            ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
            score = 1 - ss_res / (ss_tot + 1e-10)
            better = score > best_score
        elif metric == "accuracy":
            if reg_type in ("logistic", "softmax"):
                score = np.mean(y_pred_class == y_val)
            else:
                score = np.mean((y_pred > 0.5).astype(np.int32) == y_val)
            better = score > best_score
        elif metric == "f1":
            from src.utils.metrics import f1_score as calc_f1
            if reg_type in ("logistic", "softmax"):
                score = calc_f1(y_val, y_pred_class, average="macro")
            else:
                score = calc_f1(y_val, (y_pred > 0.5).astype(np.int32), average="macro")
            better = score > best_score
        else:
            raise ValueError(f"Unknown metric: {metric}")

        if better:
            best_score = score
            best_params = params
            print(f"    → New best! {metric}={score:.6f}")

    print(f"[HPO] Best params: {best_params}, {metric}={best_score:.6f}")
    return best_params, best_score


def default_param_grid() -> Dict[str, List]:
    """默认超参数搜索空间"""
    return {
        "learning_rate": [1e-3, 5e-3, 1e-2, 5e-2],
        "num_epochs": [3, 5, 10],
    }


def sklearn_linear_regression(
    X: np.ndarray, y: np.ndarray, **kwargs
) -> np.ndarray:
    """
    明文线性回归（Mini-Batch SGD，用于超参数搜索中的参考评估）。

    与 MPC 版本计算相同的损失函数：
        loss = (1/(2*batch_size)) * ||Xb @ w - yb||²
    """
    lr = kwargs.get("learning_rate", 0.01)
    n_epochs = kwargs.get("num_epochs", 5)
    batch_size = kwargs.get("batch_size", 512)

    n_features = X.shape[1]
    n_samples = X.shape[0]
    w = np.random.RandomState(42).randn(n_features) / np.sqrt(n_features)
    n_batches = n_samples // batch_size

    for _ in range(n_epochs):
        indices = np.random.RandomState(42).permutation(n_samples)
        for i in range(n_batches):
            batch_idx = indices[i * batch_size : (i + 1) * batch_size]
            Xb = X[batch_idx]
            yb = y[batch_idx]
            grad = Xb.T @ (Xb @ w - yb) / Xb.shape[0]
            w = w - lr * grad

    return w


def sklearn_logistic_regression(
    X: np.ndarray, y: np.ndarray, **kwargs
) -> np.ndarray:
    """
    明文二分类逻辑回归（Mini-Batch SGD，用于超参数搜索中的参考评估）。

    使用 sigmoid + 二分类交叉熵。
    """
    lr = kwargs.get("learning_rate", 0.01)
    n_epochs = kwargs.get("num_epochs", 5)
    batch_size = kwargs.get("batch_size", 512)

    n_features = X.shape[1]
    n_samples = X.shape[0]
    w = np.zeros(n_features, dtype=np.float64)
    n_batches = n_samples // batch_size

    for _ in range(n_epochs):
        indices = np.random.RandomState(42).permutation(n_samples)
        for i in range(n_batches):
            batch_idx = indices[i * batch_size : (i + 1) * batch_size]
            Xb = X[batch_idx]
            yb = y[batch_idx]
            logits = Xb @ w
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -100, 100)))
            grad = Xb.T @ (probs - yb) / Xb.shape[0]
            w = w - lr * grad

    return w


def sklearn_softmax_regression(
    X: np.ndarray, y: np.ndarray, **kwargs
) -> np.ndarray:
    """
    明文 Softmax 多分类回归（Mini-Batch SGD，用于超参数搜索中的参考评估）。

    使用 softmax + 多分类交叉熵。
    """
    lr = kwargs.get("learning_rate", 0.01)
    n_epochs = kwargs.get("num_epochs", 5)
    batch_size = kwargs.get("batch_size", 512)
    n_classes = kwargs.get("num_classes", 101)

    n_features = X.shape[1]
    n_samples = X.shape[0]
    W = np.zeros((n_features, n_classes), dtype=np.float64)
    n_batches = n_samples // batch_size

    for _ in range(n_epochs):
        indices = np.random.RandomState(42).permutation(n_samples)
        for i in range(n_batches):
            batch_idx = indices[i * batch_size : (i + 1) * batch_size]
            Xb = X[batch_idx]
            yb = y[batch_idx]
            yb_onehot = np.eye(n_classes)[yb.astype(np.int32)]
            logits = Xb @ W
            logits_shifted = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits_shifted)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad = Xb.T @ (probs - yb_onehot) / Xb.shape[0]
            W = W - lr * grad

    return W
