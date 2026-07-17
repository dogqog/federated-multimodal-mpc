"""
模型与训练超参数配置

所有可调参数集中在此，便于统一修改和网格搜索。
"""

from dataclasses import dataclass, field
from typing import List

# ============================================================
# CLIP 多模态特征提取配置
# ============================================================
@dataclass
class CLIPConfig:
    """CLIP 编码器配置"""
    model_name: str = "openai/clip-vit-base-patch32"  # CLIP ViT-B/32
    text_embed_dim: int = 512    # 文本编码输出维度
    image_embed_dim: int = 512   # 图像编码输出维度
    combined_dim: int = 1024     # 拼接后维度
    device: str = "cuda"          # "cpu" 或 "cuda"


# ============================================================
# 降维配置
# ============================================================
@dataclass
class DimReductionConfig:
    """PCA 降维配置：1024 → 200"""
    target_dim: int = 200         # 目标特征维度 (与 README 技术指标一致)
    whiten: bool = False          # 是否白化


# ============================================================
# 联邦学习配置
# ============================================================
@dataclass
class FederatedConfig:
    """联邦学习参数"""
    num_parties: int = 3          # 参与方数
    num_epochs: int = 10          # 联邦训练轮数
    local_epochs: int = 1         # 每轮本地训练 epoch 数
    batch_size: int = 256         # 本地 batch 大小
    learning_rate: float = 0.01   # 学习率
    # 聚合策略
    aggregation: str = "fed_avg"  # "fed_avg" | "secure_aggregation"


# ============================================================
# SPU 安全回归配置
# ============================================================
@dataclass
class SPURegressionConfig:
    """SPU 秘密共享回归训练参数"""
    num_samples: int = 100_000     # 总样本数 (10万)
    num_features: int = 200        # 特征维度 (与技术指标一致)
    num_epochs: int = 5            # Mini-Batch SGD epoch 数
    learning_rate: float = 0.01    # SPU 内学习率
    batch_size: int = 512          # Mini-Batch 大小
    test_size: float = 0.2         # 测试集比例
    reg_type: str = "linear"       # 回归类型: "linear" | "logistic" | "softmax"
    num_classes: int = 101         # 分类数（仅 reg_type="softmax" 时使用）


# ============================================================
# 性能基准测试配置
# ============================================================
@dataclass
class BenchmarkConfig:
    """性能基准测试参数"""
    # 规模扫描
    sample_sizes: List[int] = field(
        default_factory=lambda: [1000, 5000, 10000, 50000, 100000]
    )
    feature_dims: List[int] = field(
        default_factory=lambda: [50, 100, 200]
    )
    # 目标指标
    target_time_s: float = 100.0  # 目标运行时间 (秒)
    # 重复次数
    num_runs: int = 3             # 每次测试重复次数取均值


# ============================================================
# 实例化默认配置
# ============================================================
clip_config = CLIPConfig()
dim_reduction_config = DimReductionConfig()
federated_config = FederatedConfig()
spu_regression_config = SPURegressionConfig()
benchmark_config = BenchmarkConfig()
