"""
评估指标工具函数

回归指标：MSE, MAE, R²
分类指标：Accuracy, Precision, Recall, F1
"""

import numpy as np


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """均方误差"""
    return float(np.mean((y_true - y_pred) ** 2))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """平均绝对误差"""
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² 决定系数"""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-10))


def regression_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """回归评估完整报告"""
    return {
        "mse": mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "n_samples": len(y_true),
    }


# ============================================================
# 分类指标（明文计算，在 sf.reveal() 之后调用）
# ============================================================

def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """准确率"""
    return float(np.mean(y_true == y_pred))


def precision_score(y_true: np.ndarray, y_pred: np.ndarray, average: str = "macro") -> float:
    """
    精确率。

    Args:
        average: "binary"（二分类）, "macro"（宏平均）, "weighted"（加权平均）, "micro"（微平均）
    """
    classes = np.unique(y_true)
    if len(classes) == 2 and average == "binary":
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        return float(tp / (tp + fp + 1e-10))

    precisions = []
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        precisions.append(tp / (tp + fp + 1e-10))

    if average == "macro":
        return float(np.mean(precisions))
    elif average == "weighted":
        weights = np.array([np.sum(y_true == c) for c in classes])
        return float(np.average(precisions, weights=weights))
    else:  # micro
        return float(np.sum(y_pred == y_true) / len(y_true))


def recall_score(y_true: np.ndarray, y_pred: np.ndarray, average: str = "macro") -> float:
    """
    召回率。

    Args:
        average: "binary", "macro", "weighted", "micro"
    """
    classes = np.unique(y_true)
    if len(classes) == 2 and average == "binary":
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        return float(tp / (tp + fn + 1e-10))

    recalls = []
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fn = np.sum((y_pred != c) & (y_true == c))
        recalls.append(tp / (tp + fn + 1e-10))

    if average == "macro":
        return float(np.mean(recalls))
    elif average == "weighted":
        weights = np.array([np.sum(y_true == c) for c in classes])
        return float(np.average(recalls, weights=weights))
    else:  # micro
        return float(np.sum(y_pred == y_true) / len(y_true))


def f1_score(y_true: np.ndarray, y_pred: np.ndarray, average: str = "macro") -> float:
    """F1 分数 = 精确率和召回率的调和平均"""
    p = precision_score(y_true, y_pred, average=average)
    r = recall_score(y_true, y_pred, average=average)
    return float(2 * p * r / (p + r + 1e-10))


def classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """分类评估完整报告"""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "n_samples": len(y_true),
    }
