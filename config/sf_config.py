"""
SecretFlow 集群配置

定义三方参与方信息和 SPU（安全处理单元）协议配置。
支持本地模拟模式（单机 3 进程）和分布式模式。

ABY3 协议：3 方诚实大多数秘密共享协议
- 有限域：F2K-128（spu.spu_pb2.FM128 = field 3，128-bit 环 Z/2^128），λ ≥ 128 bit
- 定点编码：fxp_fraction_bits=8（浮点 ×2^8 取整入环，运算后 ÷2^8 还原）
- 安全模型：半诚实（semi-honest），三方中最多一方腐败
"""

import spu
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
    获取 3 方本地模拟集群配置（含 SPU 运行时配置）。

    每方在本地进程中作为一个 PYU（Plaintext Unit）运行。
    协议与域（三方一致约定，显式写死，不依赖 cluster_def 的隐式默认）：

      - protocol = spu.spu_pb2.ABY3       : 3 方诚实大多数复制秘密共享（半诚实模型）
      - field    = spu.spu_pb2.FM128 (=3) : F2K-128，128-bit 环 Z/2^128。
                                            任意值取模 2^128 装入 128 位容器；
                                            攻击者拿到 2 个碎片，恢复第 3 份需穷举 2^128。
      - fxp_fraction_bits = 8             : 定点缩放因子。浮点 x 本地编码为
                                            round(x · 2^8) mod 2^128，环上运算后
                                            除以 2^8 还原（"乘缩放因子、算完除回"）。
    """
    runtime_config = {
        "protocol": spu.spu_pb2.ABY3,
        "field": spu.spu_pb2.FM128,
        "fxp_fraction_bits": 8,
    }
    return cluster_def(parties=PARTIES, runtime_config=runtime_config)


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

    使用 ABY3 协议 + F2K-128（FM128，128-bit 环）+ 定点缩放，
    配置来自 get_cluster_config()，满足 λ ≥ 128 bit。
    """
    cluster = get_cluster_config()
    spu = SPU(cluster)
    # 打印实际生效的运行时配置，便于核对 F2K-128 与定点缩放已启用
    rc = cluster.get("runtime_config", {})
    print(
        f"[SPU] runtime_config: protocol={rc.get('protocol')} (ABY3), "
        f"field={rc.get('field')} (FM128=F2K-128), "
        f"fxp_fraction_bits={rc.get('fxp_fraction_bits')}"
    )
    return spu
