#!/usr/bin/env python3
"""
性能基准测试入口脚本。

包含：
1. 不同规模下的可扩展性基准测试
2. 技术指标验证（10万×200×三方 < 100s）
3. 结果可视化

使用方式:
    python scripts/run_benchmark.py [--full] [--plot]

    --full: 运行完整的维度扫描（默认仅验证主要指标）
    --plot: 绘制并保存结果图
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from config.sf_config import init_secretflow, get_spu_device
from src.utils.benchmark import (
    run_scalability_benchmark,
    check_target_performance,
    plot_benchmark_results,
)
from config.model_config import benchmark_config


def main():
    parser = argparse.ArgumentParser(description="SPU 安全回归性能基准测试")
    parser.add_argument("--full", action="store_true", help="运行完整维度扫描")
    parser.add_argument("--plot", action="store_true", help="绘制并保存结果图")
    args = parser.parse_args()

    # 初始化 SecretFlow（本地模拟模式，初始化全部三方）
    init_secretflow()
    spu = get_spu_device()

    print("=" * 60)
    print("联邦多模态 MPC — 性能基准测试")
    print("=" * 60)

    if args.full:
        # 完整维度扫描
        print("\n运行维度可扩展性基准测试...")
        results = run_scalability_benchmark(spu)

        if args.plot:
            plot_benchmark_results(results, save_path="docs/benchmark_scalability.png")
    else:
        # 仅验证主要指标
        print("\n验证技术指标...")
        result = check_target_performance(
            spu,
            n_samples=benchmark_config.sample_sizes[-1],  # 最大样本数
            n_features=benchmark_config.feature_dims[-1], # 最大特征数
        )
        print(f"\n结果: {'✅ 通过' if result['passed'] else '❌ 未达标'}")
        print(f"  样本数: {result['n_samples']}")
        print(f"  特征数: {result['n_features']}")
        print(f"  平均时间: {result['mean_time']:.3f}s")
        print(f"  标准差: {result['std_time']:.3f}s")
        print(f"  目标: < {result['target']}s")


if __name__ == "__main__":
    main()
