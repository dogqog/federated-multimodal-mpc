# 系统架构设计文档

## 1. 概述

本系统是一个基于 **SecretFlow（隐语）** 框架构建的隐私保护联邦计算环境，支持**文本+图像多模态数据**在**三方**之间的**安全联合计算**，覆盖**训练 → 优化 → 推理**全流程。

**数据集定位**：
- **ShareGPT4V（真多模态）**：每张图配 GPT-4V 生成的差异化文本描述，用于图文匹配二分类任务；多模态能力由此数据集承担。
- **Food-101（多分类算法用例）**：图像单模态 + 常量提示词 "A photo of food."，仅用于演示 softmax 多分类能力，非多模态。

**三种回归/分类模型**：
- **线性回归**（Linear Regression）：连续值预测，MSE 损失
- **二分类逻辑回归**（Logistic Regression）：sigmoid + BCE 损失（ShareGPT4V 图文匹配，Hadamard 融合）
- **Softmax 多分类回归**（Softmax Regression）：softmax + CCE 损失（Food-101 多分类用例，concat 融合）

---

## 2. 系统架构概览

```
┌──────────────────────────────────────────────────────────────┐
│                     联邦多模态计算环境                         │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  Party A (Alice)      Party B (Bob)      Party C (Carol)     │
│  ┌────────────────┐   ┌────────────────┐  ┌────────────────┐ │
│  │ 原始数据        │   │ 原始数据        │  │ 原始数据        │ │
│  │ (文本+图像)     │   │ (文本+图像)     │  │ (文本+图像)     │ │
│  │    ↓            │   │    ↓            │  │    ↓            │ │
│  │ CLIP 编码       │   │ CLIP 编码       │  │ CLIP 编码       │ │
│  │  ├ img → 512d   │   │  ├ img → 512d   │  │  ├ img → 512d   │ │
│  │  └ txt → 512d   │   │  └ txt → 512d   │  │  └ txt → 512d   │ │
│  │ 融合（按任务）   │   │ 融合（按任务）   │  │ 融合（按任务）   │ │
│  │  ├ hadamard→512 │   │  ├ hadamard→512 │  │  ├ hadamard→512 │ │
│  │  └ concat  →1024│   │  └ concat  →1024│  │  └ concat  →1024│ │
│  │ PCA 降维 → 200   │   │ PCA 降维 → 200   │  │ PCA 降维 → 200   │ │
│  │ 标准化           │   │ 标准化           │  │ 标准化           │ │
│  │ 原始数据不出本地 │   │ 原始数据不出本地 │  │ 原始数据不出本地 │ │
│  └────────────────┘   └────────────────┘  └────────────────┘ │
│         │                   │                   │             │
│         └───────────────────┼───────────────────┘             │
│                             │                                  │
│         ┌───────────────────▼───────────────────┐             │
│         │      SecretFlow Runtime (Ray)         │             │
│         ├───────────────────────────────────────┤             │
│         │    PYU-A     │    PYU-B    │  PYU-C   │             │
│         │   (明文设备)  │  (明文设备)  │ (明文设备) │             │
│         ├───────────────┴────────────┴──────────┤             │
│         │        SPU (安全处理单元)               │             │
│         │     ABY3 + F2K-128 (FM128)            │             │
│         │     fxp_fraction_bits=8 定点缩放        │             │
│         │  ┌────────────────────────────────┐   │             │
│         │  │  安全回归 (mini-batch SGD):    │   │             │
│         │  │  • linear:    Xw → MSE loss   │   │             │
│         │  │  • logistic:  sigmoid→BCE     │   │             │
│         │  │  • softmax:   softmax→CCE     │   │             │
│         │  │  规模自适应 batch/epoch        │   │             │
│         │  │  安全推理 (分批 forward)       │   │             │
│         │  └────────────────────────────────┘   │             │
│         └───────────────────────────────────────┘             │
└──────────────────────────────────────────────────────────────┘
```

---

## 3. 核心组件

### 3.1 SecretFlow 运行时

| 组件 | 说明 |
|------|------|
| **Ray** | SecretFlow 底层的分布式运行时，管理节点通信和任务调度 |
| **PYU (Plaintext Unit)** | 明文计算设备，用于本地特征提取和预处理 |
| **SPU (Secure Processing Unit)** | 安全计算设备，执行秘密共享下的计算 |

#### PYU — 明文设备

- 各参与方的明文数据仅在本地 PYU 上处理
- 执行 CLIP 编码、PCA 降维、标准化等操作
- 原始数据永不出本地 PYU

#### SPU — 安全设备

- 接收各方的秘密共享数据
- 在密文（秘密共享）状态下执行回归训练
- 支持三种回归类型（通过 `reg_type` 参数切换）
- 训练结束后才揭示结果

### 3.2 CLIP 多模态编码器

- **模型**: `openai/clip-vit-base-patch32`
- **图像编码**: 输出 512 维向量
- **文本编码**: 输出 512 维向量
- **融合方式**（按任务选择）：
  - **Hadamard 积 `hadamard`**（ShareGPT4V 默认）：`img ⊙ txt → 512 维`。线性模型 `w·(img⊙txt) = Σᵢ wᵢ·imgᵢ·txtᵢ` 是双线性形式，可表示图文对齐分数，让线性分类器能捕捉跨模态交互。
  - **拼接 `concat`**（Food-101 用例）：`[img; txt] → 1024 维`。刻画各模态加性边际。
- **冻结权重**: 不参与联邦训练，仅做推理
- **缓存**: 编码结果按 `(dataset, max_samples, fusion)` 缓存到 `.cache/features/`，避免重复编码

> **注**：Food-101 文本端为常量提示词 "A photo of food."（所有样本相同），任一融合方式下文本都不提供判别信息，故 Food-101 实际为图像单模态分类。

### 3.3 PCA 降维模块

- **输入**: 融合后特征（hadamard: 512 维；concat: 1024 维）
- **输出**: 200 维降维特征
- **方法**: sklearn.decomposition.PCA
- **标准化**: sklearn.preprocessing.StandardScaler
- **防泄漏**: PCA 只在训练集上拟合（`run_full_pipeline.py`），避免测试集信息泄漏

### 3.4 SPU 安全回归

三种回归类型的梯度形式高度统一，均为 `(1/n) * X^T @ (prediction - target)`：

| 类型 | prediction | target | 权重形状 | 损失函数 |
|------|-----------|--------|---------|---------|
| 线性回归 | Xw | y | (d,) | MSE |
| 二分类逻辑回归 | sigmoid(Xw) | y (0/1) | (d,) | BCE |
| Softmax 多分类 | softmax(XW) | onehot(y) | (d, c) | CCE |

核心实现：

- **算法**: mini-batch SGD（按 batch 切分训练数据，逐批更新权重）
- **规模自适应**（`run_full_pipeline.py`）：训练样本 ≥10 万时 `batch=1024, epochs≤2`；≥2 万时 `batch=512, epochs≤3`；否则 `batch=256`。防止大规模下 OOM/超时。
- **梯度计算**: 在秘密共享值上安全计算
- **迭代**: `jax.lax.fori_loop` 无分支循环
- **安全拼接**: 三方数据通过 `train_from_parties` 在 SPU 内安全拼接（非明文合并）
- **揭示**: `sf.reveal()` 安全揭示最终权重

### 3.5 超参数优化

- **方法**: 网格搜索（明文参考数据，不涉及隐私数据）
- **搜索空间**: 学习率 [0.001, 0.005, 0.01, 0.05] × 迭代次数 [3, 5, 10] = **12 组合**
- **大样本抽样**: 训练集 >2 万时在 2 万子集上搜索，避免全量 12 组合过慢
- **评估指标**: MSE / R²（回归）/ Accuracy / F1（分类）
- **定位**: 明文侧完成，仅用于选超参

### 3.6 安全推理引擎

- **模式 1**: 纯安全推理（特征+权重均在 SPU）
- **模式 2**: 明文推理（本地快速预测）
- **分批推理**: 测试集按 `chunk=8192` 分批送 SPU，避免大规模单次 matmul OOM
- **前向**: 根据 `reg_type` 返回 logits / sigmoid / softmax / argmax

---

## 4. 数据流详细说明

### Phase 1: 本地特征提取

```
输入: 原始图像 + 文本描述
步骤:
  1. 图像 → CLIP 编码 → 512 维向量
  2. 文本 → CLIP 编码 → 512 维向量
  3. 融合（按任务选择 fusion）:
     - hadamard: img ⊙ txt → 512 维（图文匹配，捕捉跨模态交互）
     - concat:   [img; txt] → 1024 维（模态间信息互补）
  4. PCA 降维 → 200 维向量
  5. 标准化 → 均值为 0，方差为 1
输出: (n_i, 200) 特征矩阵 + (n_i,) 标签向量
安全: 原始数据不离开本地
```

### Phase 2: 秘密共享上传 + SPU 内安全拼接

```
输入: 各方的明文特征矩阵和标签
过程:
  1. 每一方将数据通过 PYU → SPU 通道上传
  2. ABY3 协议将数据拆分为 3 份随机份额，每方持有 2 份
  3. SPU 内通过 train_from_parties 安全拼接三方数据（非明文合并）
     - 聚合器全程只看到秘密共享份额，看不到明文
输出: SPU 内持有的三方合并后秘密共享数据
安全: 单方份额不泄露任何原始信息；聚合器不可见明文
```

### Phase 3: SPU 安全训练

```
输入: SPU 内秘密共享的特征矩阵 X 和标签 y
过程:
  1. 权重初始化（线性：随机；逻辑/Softmax：零）
  2. 分类标签转为 int32 后上传
  3. 规模自适应选择 batch/epoch（大样本 batch=1024, epochs≤2）
  4. mini-batch SGD 迭代（使用 jax.lax.fori_loop）:
     a. 按 batch 切分训练数据
     b. 根据 reg_type 计算预测:
        linear:   pred = X_b @ w
        logistic: pred = sigmoid(X_b @ w)
        softmax:  pred = softmax(X_b @ W)
     c. 计算误差: error = pred - target
     d. 计算梯度: grad = X_b.T @ error / batch_size
     e. 更新权重: w = w - lr * grad
  5. 收敛后输出最终权重（秘密共享形式）
输出: 秘密共享的训练权重
安全: 梯度在共享值上计算，不揭示原始数据
```

### Phase 4: 安全推理

```
输入: 新样本特征 + 训练好的权重
过程:
  1. 新样本特征上传到 SPU（秘密共享）
  2. 权重加载到 SPU（秘密共享）
  3. 分批推理（chunk=8192，避免大规模单次 matmul OOM）:
     for chunk in test_batches:
       SPU 内计算:
         linear:   y_pred = X_chunk @ w
         logistic: y_pred = sigmoid(X_chunk @ w)
         softmax:  y_pred = softmax(X_chunk @ W)
       揭示该批预测结果
  4. 拼接所有批次的预测
输出: 明文预测值（或离散类别）
安全: 新样本原始特征不泄露；只揭示最终预测值
```

---

## 5. 安全架构

### 5.1 ABY3 协议

| 特性 | 配置 |
|------|------|
| 协议类型 | ABY3（Mohassel & Rindal, CCS 2018）|
| 参与方数 | 3 |
| 腐败阈值 | 最多 1 方（t=1, n=3）|
| 安全模型 | 半诚实 (semi-honest) |
| 秘密共享 | 复制秘密共享 (Replicated Secret Sharing) |
| 有限域 | F2K-128（SPU 枚举 `FM128`，field=3，128-bit 环 Z/2^128）|
| 定点缩放 | `fxp_fraction_bits=8`（x → round(x·2^8) mod 2^128，算完 ÷2^8 还原）|
| 安全参数 λ | ≥ 128 bit |

> **注**：SPU 中 `FM128` 枚举值即为 F2K-128（128-bit 二进制环），并非素数域。`protocol=ABY3` + `field=FM128` 通过显式 `runtime_config` 配置（见 [config/sf_config.py](../config/sf_config.py)）。

### 5.2 数据隐私保证

| 阶段 | 数据状态 | 隐私保护 |
|------|---------|---------|
| Phase 1 | 明文 | 数据不出本地 |
| Phase 2 | 秘密共享 | 单方份额无信息 |
| Phase 3 | 秘密共享 | 梯度计算不泄露原始数据 |
| Phase 4 | 秘密共享 | 只揭示最终预测值 |

---

## 6. 技术栈

| 组件 | 技术 | 版本 |
|------|------|------|
| 隐私计算框架 | SecretFlow | ≥ 1.4.0 |
| 安全协议 | ABY3 (SPU) | — |
| 分布式运行时 | Ray | — |
| 多模态编码 | CLIP (transformers) | — |
| 深度学习框架 | PyTorch | ≥ 2.0 |
| 数据处理 | NumPy, scikit-learn | — |
| JIT 编译 | JAX | — |

---

## 7. 配置管理

所有配置集中管理在 `config/` 目录：

| 文件 | 管理内容 |
|------|---------|
| `sf_config.py` | SecretFlow 集群、三方参与方、SPU 协议 |
| `model_config.py` | CLIP 参数、PCA 参数、训练超参数（含 reg_type/num_classes）、基准测试参数 |

---

## 8. 模块依赖关系

```
scripts/ (入口)
  ├── config/ (配置)
  │   ├── sf_config.py       # 被所有脚本依赖
  │   └── model_config.py    # 被所有模块依赖
  ├── src/data/ (数据管道)
  │   ├── clip_encoder.py    # 依赖: config
  │   ├── dataset.py         # 依赖: config
  │   └── preprocessing.py   # 依赖: clip_encoder, dataset
  ├── src/fl/ (联邦学习)
  │   ├── regression.py      # 依赖: config, SPU (核心: 三种回归SGD)
  │   ├── train.py           # 依赖: regression
  │   └── optimize.py        # 依赖: config, metrics
  ├── src/inference/ (推理)
  │   └── predict.py         # 依赖: config, SPU (支持三类回归)
  ├── src/security/ (安全)
  │   └── params.py          # 无外部依赖（纯分析）
  └── src/utils/ (工具)
      ├── metrics.py         # 回归+分类指标
      └── benchmark.py       # 依赖: regression, preprocessing
```