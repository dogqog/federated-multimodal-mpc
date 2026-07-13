"""
超参数优化

在联邦环境下进行简单的网格搜索，寻找最优超参数组合。
搜索在本地进行（不涉及 MPC），找到最优参数后再执行完整的安全训练。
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
        metric: 评估指标 ("mse" | "mae" | "r2")

    Returns:
        (best_params, best_score)
    """
    keys = list(param_grid.keys())
    combinations = list(itertools.product(*param_grid.values()))

    best_params = None
    best_score = float("inf") if metric in ("mse", "mae") else float("-inf")

    print(f"[HPO] Grid search over {len(combinations)} combinations...")

    for combo in combinations:
        params = dict(zip(keys, combo))
        print(f"  Trying: {params}")

        # 在明文上训练参考模型
        weights = train_fn(X_train, y_train, **params)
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
        "num_iterations": [10, 20, 30, 50],
    }


def sklearn_linear_regression(
    X: np.ndarray, y: np.ndarray, **kwargs
) -> np.ndarray:
    """
    明文线性回归（numpy 实现，用于超参数搜索中的参考评估）。

    与 MPC 版本计算相同的损失函数：
        loss = (1/2n) * ||X @ w - y||²
    """
    lr = kwargs.get("learning_rate", 0.01)
    n_iter = kwargs.get("num_iterations", 30)

    n_features = X.shape[1]
    w = np.random.RandomState(42).randn(n_features) / np.sqrt(n_features)

    for _ in range(n_iter):
        pred = X @ w
        error = pred - y
        grad = X.T @ error / X.shape[0]
        w = w - lr * grad

    return w
