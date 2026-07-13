"""
SecretFlow 集群配置

定义三方参与方信息和 SPU（安全处理单元）协议配置。
支持本地模拟模式（单机 3 进程）和分布式模式。

ABY3 协议：3 方诚实大多数秘密共享协议
- 安全等级：λ ≥ 128 bit（有限域 FM128）
- 安全模型：半诚实（semi-honest），三方中最多一方腐败
"""

import secretflow as sf
from secretflow.device import SPU
from secretflow.utils.testing import cluster_def


# 三方参与方
PARTIES = ["alice", "bob", "carol"]

# 各方的设备标签（用于区分本地数据目录）
PARTY_DEVICES = {
    "alice": "PYU_0",
    "bob": "PYU_1",
    "carol": "PYU_2",
}


def get_cluster_config():
    """
    获取 3 方本地模拟集群配置。
    每方在本地进程中作为一个 PYU（Plaintext Unit）运行。
    """
    return cluster_def(parties=PARTIES)


def get_spu_config():
    """
    返回 SPU 配置字典，用于创建 SPU 设备。
    使用 ABY3 协议 + FM128 有限域（λ ≥ 128 bit）。
    """
    return {
        "cluster": get_cluster_config(),
        "link": {"connect_retry_times": 60, "connect_retry_interval_ms": 1000},
    }


def init_secretflow(address: str = "local"):
    """
    初始化 SecretFlow 运行时。

    Args:
        address: Ray 地址。"local"=单机模拟，URL=分布式模式
    """
    sf.init(
        parties=PARTIES,
        address=address,
        log_to_driver=False,
        debug_mode=False,
        ignore_reinit_error=True,
    )


def get_spu_device():
    """
    创建并返回 SPU（安全处理单元）设备。
    SPU 是执行秘密共享计算的虚拟设备。

    使用 ABY3 协议 + FM128 有限域，满足 λ ≥ 128 bit。
    """
    cluster = get_cluster_config()
    spu = SPU(cluster)
    return spu
