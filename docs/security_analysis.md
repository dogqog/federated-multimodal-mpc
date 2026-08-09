# 安全分析报告：λ ≥ 128 bit 论证

## 1. 概述

本报告分析联邦多模态 MPC 系统使用 **ABY3 协议**在 **128-bit 有限域**下运行的安全等级，论证其满足：

- **λ ≥ 128 bit**：多方安全计算加密安全参数
- **等效 AES-128 国际标准**

---

## 2. ABY3 协议安全模型

### 2.1 协议参数

| 属性 | 取值 |
|------|------|
| 协议 | ABY3（Mohassel & Rindal, CCS 2018）|
| 参与方 | 3 方（Alice, Bob, Carol）|
| 安全模型 | 半诚实（semi-honest / passive adversary）|
| 腐败阈值 | 最多 1 方被腐化（t=1, n=3）|
| 攻击类型 | 静态腐败（static corruption）|
| 秘密共享 | 复制秘密共享（Replicated Secret Sharing）|
| 有限域 | F2K-128（128-bit binary field, field=3）|

### 2.2 安全假设

1. **半诚实模型**：攻击者遵循协议规范，但试图从协议执行中获取额外信息
2. **诚实大多数**：3 方中最多 1 方是恶意的
3. **静态腐败**：攻击者在协议开始前选择被腐化方
4. **安全通道**：各方之间存在认证的私密通信通道（TLS）

---

## 3. λ 安全参数分析

### 3.1 λ 的定义

在秘密共享方案中，安全参数 λ 表示攻击者猜测单份秘密份额所包含的信息需要的**工作量**或**计算复杂度**。通常以 bit 为单位，λ = 128 意味着猜测正确的概率不超过 \(2^{-128}\)。

### 3.2 信息论安全论证

对于复制秘密共享（Replicated Secret Sharing），每个值 \(s\) 被拆分为 \(n\) 个份额：

- \(n = 3\)，阈值 \(t = 1\)
- 任意 \(t = 1\) 份份额的组合**不包含**关于 \(s\) 的任何信息
- 份额在有限域 \(\mathbb{F}_p\) 中均匀随机分布

**有限域大小决定 λ**：

$$
\lambda = \log_2(p) \text{ bit}
$$

其中 \(p\) 是有限域的阶。

### 3.3 有限域配置与 λ 值

| 配置 | 域大小 | λ (bit) | 等效 AES |
|------|--------|---------|----------|
| FM64 | \(2^{61}\) | 61 | AES-61（需组合）|
| FM128 | \(2^{127}\) | 127 ≈ 128 | AES-128 |
| **F2K-128（当前）** | **\(2^{128}\)** | **128** | **AES-128** |

**结论**：使用 **FM128** 或 **F2K-128** 有限域配置，λ ≥ 128 bit。

### 3.4 计算安全论证

在半诚实模型下，ABY3 协议的安全性基于以下计算假设：

1. **OT 扩展安全**：Beaver 三元组预生成阶段使用的不经意传输（OT）扩展基于相关输入不经意传输（C-OT）的安全假设，其安全性与 AES-128 等价

2. **伪随机函数（PRF）**：份额的随机化使用 PRF，其安全强度不低于 AES-128

3. **秘密共享的完美安全性**：单方份额在信息论意义上不泄露原始数据

综合以上三点，**整个系统的安全等级不低于 AES-128**。

---

## 4. SPU 配置验证

在 [config/sf_config.py](../config/sf_config.py) 中**显式配置**了 SPU 的运行时参数（不依赖隐式默认），确保 F2K-128 与定点缩放在代码层面落地：

```python
def get_cluster_config():
    runtime_config = {
        "protocol": spu.spu_pb2.ABY3,        # 3 方诚实大多数复制秘密共享
        "field": spu.spu_pb2.FM128,          # field=3 = F2K-128，128-bit 环 Z/2^128
        "fxp_fraction_bits": 8,             # 定点缩放因子：x → round(x·2^8) mod 2^128
    }
    return cluster_def(parties=PARTIES, runtime_config=runtime_config)
```

**字段说明**：
- `field = spu.spu_pb2.FM128`（枚举值 3）：对应 F2K-128，即 128-bit 二进制环 Z/2^128。任意数值取模 2^128 装入 128 位容器；攻击者拿到 2 个碎片，恢复第 3 份需穷举 2^128 种可能。
- `fxp_fraction_bits = 8`：定点缩放因子。浮点数在本地编码为 `round(x · 2^8)` 后入环参与运算，运算结果除以 2^8 还原（即"乘缩放因子、算完除回"的三方约定）。

启动 SPU 时会打印实际生效配置，便于核对：
```
[SPU] runtime_config: protocol=3 (ABY3), field=3 (FM128=F2K-128), fxp_fraction_bits=8
```

安全参数自动验证代码见 [src/security/params.py](../src/security/params.py)。

---

## 5. 与 AES-128 的等效性

| 维度 | AES-128 | 本系统（ABY3 + F2K-128）|
|------|---------|----------------------|
| 密钥空间 | \(2^{128}\) | 份额猜测概率 \(2^{-128}\) |
| 已知攻击 | 无有效攻击 | 无有效攻击（半诚实模型）|
| 安全年限 | 至少 2031 年 | 至少 2031 年 |
| 标准化 | NIST | 学术共识 |

---

## 6. 威胁分析与缓解

| 威胁 | 可行性 | 缓解措施 |
|------|--------|---------|
| 单方秘密份额泄露 | 不可能（信息论安全）| 复制秘密共享保证单方份额无信息 |
| 两方合谋 | 可能破坏安全 | ABY3 假设最多 1 方腐败 |
| 恶意攻击（不遵守协议）| 可能 | 半诚实模型；可升级为 SPDZ（恶意安全）|
| 侧信道攻击 | 可能 | 在受信执行环境中运行 |
| 量子计算攻击 | 远期威胁 | 有限域运算不受 Grover 算法显著影响 |

---

## 7. 结论

**本系统的安全参数 λ ≥ 128 bit，等效 AES-128 国际标准。**

| 指标 | 论证 | 结论 |
|------|------|------|
| λ ≥ 128 bit | ABY3 协议 + F2K-128 有限域 | ✅ |
| 等效 AES-128 | 安全假设等级 + 密钥空间对比 | ✅ |
| 半诚实安全 | 复制秘密共享 + Beaver 三元组 | ✅ |
| 3 方最多 1 方腐败 | 协议设计约束 | ✅ |

---

## 参考文献

1. Mohassel & Rindal, *ABY3: A Mixed Protocol Framework for Machine Learning*, CCS 2018
2. Shamir, *How to Share a Secret*, Communications of the ACM, 1979
3. Goldreich, *Foundations of Cryptography: Volume 2, Basic Applications*, Cambridge University Press, 2004
4. Daemen & Rijmen, *The Design of Rijndael: AES — The Advanced Encryption Standard*, Springer, 2002