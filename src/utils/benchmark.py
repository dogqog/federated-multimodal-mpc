"""
性能基准测试工具

测量在不同规模下 SPU 安全回归的训练时间。
目标：验证 10万样本×200特征×3方回归 < 100s。
"""

import time
import jax.numpy as jnp
import numpy as np
from typing import List, Tuple
import matplotlib.pyplot as plt

from config.model_config import benchmark_config, spu_regression_config
from src.data.preprocessing import generate_synthetic_data
from src.fl.regression import SPURegressionTrainer


def run_scalability_benchmark(
    spu,
    sample_sizes: List[int] = None,
    feature_dims: List[int] = None,
    num_runs: int = None,
) -> dict:
    """
    运行维度可扩展性基准测试。

    对不同规模的 (n_samples, n_features) 组合测量训练时间。

    Returns:
        results: {
            (n_samples, n_features): {
                "mean_time": float,
                "std_time": float,
                "times": List[float],
            }
        }
    """
    sample_sizes = sample_sizes or benchmark_config.sample_sizes
    feature_dims = feature_dims or benchmark_config.feature_dims
    n_runs = num_runs or benchmark_config.num_runs

    results = {}

    print("=" * 60)
    print("SPU 安全回归性能基准测试")
    print("=" * 60)
    print(f"Protocol: ABY3, 3-party, semi-honest")
    print()

    for n_features in feature_dims:
        for n_samples in sample_sizes:
            times = []

            for run in range(n_runs):
                # 生成三方合成数据
                party_data = generate_synthetic_data(
                    n_samples=n_samples,
                    n_features=n_features,
                    n_parties=3,
                )

                trainer = SPURegressionTrainer(spu)

                # 在明文侧拼接三方数据
                t_start = time.time()
                X_combined = np.vstack([X for X, _ in party_data])
                y_combined = np.concatenate([y for _, y in party_data])

                weights = trainer.train(X_combined, y_combined)
                elapsed = time.time() - t_start
                times.append(elapsed)

                print(f"  [{run+1}/{n_runs}] {n_samples}×{n_features}: {elapsed:.3f}s")

            mean_t = np.mean(times)
            std_t = np.std(times)
            results[(n_samples, n_features)] = {
                "mean_time": mean_t,
                "std_time": std_t,
                "times": times,
            }

            status = "✅" if mean_t < benchmark_config.target_time_s else "❌"
            print(f"  → {status} Avg: {mean_t:.3f}s ± {std_t:.3f}s (target < {benchmark_config.target_time_s}s)")
            print()

    return results


def check_target_performance(
    spu,
    n_samples: int = 100_000,
    n_features: int = 200,
    num_runs: int = 3,
) -> dict:
    """
    验证技术指标：10万样本×200特征×3方回归 < 100s。

    Returns:
        {
            "passed": bool,
            "mean_time": float,
            "std_time": float,
            "target": 100.0,
        }
    """
    print("=" * 60)
    print(f"技术指标验证: {n_samples}样本×{n_features}特征×3方回归")
    print(f"目标: < {benchmark_config.target_time_s}s")
    print("=" * 60)

    # 生成三方数据
    party_data = generate_synthetic_data(
        n_samples=n_samples,
        n_features=n_features,
        n_parties=3,
    )

    times = []
    for run in range(num_runs):
        trainer = SPURegressionTrainer(spu)

        t_start = time.time()

        # 在明文侧拼接三方数据
        X_combined = np.vstack([X for X, _ in party_data])
        y_combined = np.concatenate([y for _, y in party_data])

        weights = trainer.train(X_combined, y_combined)
        elapsed = time.time() - t_start
        times.append(elapsed)

        print(f"  Run {run+1}: {elapsed:.3f}s")

    mean_t = np.mean(times)
    std_t = np.std(times)
    passed = mean_t < benchmark_config.target_time_s

    print(f"\n  结果: 均值 {mean_t:.3f}s ± {std_t:.3f}s")
    print(f"  判定: {'✅ 通过' if passed else '❌ 未达标'}")
    print(f"  目标: < {benchmark_config.target_time_s}s")

    return {
        "passed": passed,
        "mean_time": mean_t,
        "std_time": std_t,
        "target": benchmark_config.target_time_s,
        "n_samples": n_samples,
        "n_features": n_features,
    }


def plot_benchmark_results(results: dict, save_path: str = None):
    """
    绘制基准测试结果图。

    横轴: 样本数
    纵轴: 训练时间
    不同颜色: 不同特征维度
    """
    plt.figure(figsize=(10, 6))

    # 按特征维度分组
    feature_groups = {}
    for (n_samples, n_features), data in results.items():
        feature_groups.setdefault(n_features, []).append((n_samples, data["mean_time"]))

    for n_features, group in feature_groups.items():
        group.sort(key=lambda x: x[0])
        sizes = [g[0] for g in group]
        times = [g[1] for g in group]
        plt.plot(sizes, times, marker="o", label=f"features={n_features}")

    plt.axhline(y=benchmark_config.target_time_s, color="r", linestyle="--", label=f"target={benchmark_config.target_time_s}s")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Number of samples")
    plt.ylabel("Training time (s)")
    plt.title("SPU Secure Regression Scalability Benchmark")
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Benchmark] Plot saved to {save_path}")
    plt.show()
