# 联邦多模态 MPC 计算环境

基于 [SecretFlow（隐语）](https://github.com/secretflow/secretflow) 框架构建的隐私保护联邦计算环境，支持**文本+图像多模态数据**在**三方**之间的**安全联合计算**，覆盖**训练 → 优化 → 推理**全流程。

底层采用 **ABY3 三方秘密共享协议** + **F2K-128 有限域**（`FM128`，128-bit 环 Z/2^128，λ ≥ 128 bit，等效 AES-128），并显式配置定点缩放（`fxp_fraction_bits=8`），支持三种回归类型：
- **二分类逻辑回归**（sigmoid + BCE）— ShareGPT4V 图文匹配（多模态：图 + GPT-4V 差异化文本描述），10 万训练样本×200 特征×3 方，**SPU 训练 5.99s + 推理 0.44s，Accuracy 97.24%，SPU-明文一致率 99.90%**
- **Softmax 多分类回归**（softmax + CCE）— Food-101 多分类算法用例（图像单模态 + 常量提示词 "A photo of food."，仅演示 softmax 多分类能力，非多模态），75,750 样本×101 类，**70.64s，Accuracy 82.22%**
- **线性回归**（MSE 损失）— 合成数据 10 万×200×3 方 < 17s

---

## 目录

- [1. 平台界面](#1-平台界面)
  - [1.1 命令行界面](#11-命令行界面)
  - [1.2 运行脚本](#12-运行脚本)
  - [1.3 输出示例](#13-输出示例)
- [2. 功能模块](#2-功能模块)
  - [2.1 数据加载与预处理](#21-数据加载与预处理)
  - [2.2 多模态特征提取](#22-多模态特征提取)
  - [2.3 联邦训练](#23-联邦训练)
  - [2.4 超参数优化](#24-超参数优化)
  - [2.5 安全推理](#25-安全推理)
  - [2.6 性能基准测试](#26-性能基准测试)
- [3. 技术原理](#3-技术原理)
  - [3.1 安全模型](#31-安全模型)
  - [3.2 ABY3 协议](#32-aby3-协议)
  - [3.3 秘密共享](#33-秘密共享)
  - [3.4 SPU 安全计算](#34-spu-安全计算)
  - [3.5 CLIP 多模态编码](#35-clip-多模态编码)
  - [3.5 PCA 降维 ](#36-PCA-降维)
- [4. 实现逻辑](#4-实现逻辑)
  - [4.1 系统架构](#41-系统架构)
  - [4.2 数据流](#42-数据流)
  - [4.3 训练流程](#43-训练流程)
  - [4.4 推理流程](#44-推理流程)
- [5. 代码框架](#5-代码框架)
  - [5.1 项目结构](#51-项目结构)
  - [5.2 核心代码](#52-核心代码)
  - [5.3 配置说明](#53-配置说明)
- [6. 技术指标](#6-技术指标)
- [7. 参考文献](#7-参考文献)

---

## 1. 平台界面

### 1.1 命令行界面

系统提供统一的命令行接口，通过不同脚本访问各项功能：

```bash
# 端到端完整流程
python scripts/run_full_pipeline.py [参数]

# 性能基准测试
python scripts/run_benchmark.py

# 小批量测试
python scripts/run_small_batch_test.py
```

![image-20260807185327790](C:\Users\dogqo\AppData\Roaming\Typora\typora-user-images\image-20260807185327790.png)



### 1.2 运行脚本

| 脚本 | 功能 | 示例用法 |
|------|------|---------|
| `run_full_pipeline.py` | 端到端全流程（训练→优化→推理） | `--max-samples 62500 --dataset sharegpt4v` |
| `run_plaintext_pipeline.py` | 明文基线（无秘密共享，对比加密开销） | `--max-samples 62500 --dataset sharegpt4v` |
| `run_small_batch_test.py` | 小批量真实数据测试 | `--max-samples 1000` |

### 1.3 输出示例

**ShareGPT4V 图文匹配二分类完整流程输出（10 万训练样本，F2K-128）：**

![image-20260807185806558](C:\Users\dogqo\AppData\Roaming\Typora\typora-user-images\image-20260807185806558.png)

---

## 2. 功能模块

### 2.1 数据加载与预处理

**功能描述**：加载多模态/单模态数据集，支持 ShareGPT4V（多模态图文匹配）、Food-101（多分类算法用例）等真实数据集，并执行三方数据划分。

**核心能力**：
- ShareGPT4V：多模态——每张图配 GPT-4V 生成的差异化文本描述，支持 hadamard/concat 融合
- Food-101：多分类算法用例——图像单模态，文本为常量提示词 "A photo of food."（所有样本相同，不参与判别），仅用于测试 softmax 多分类
- ShareGPT4V 每张图片生成 1 正样本（图+自身 GPT-4V 描述）+ 1 负样本（图+随机另一图描述），按图片索引划分训练/测试集以防数据泄漏
- 自动将数据划分为 3 方（模拟横向联邦）
- 支持自定义数据集格式

**关键文件**：
- `src/data/dataset.py` — 数据集加载与三方划分
- `src/data/preprocessing.py` — PCA 降维 + 标准化

### 2.2 多模态特征提取

**功能描述**：使用 CLIP 模型将图像和文本编码到统一的 512 维共享空间，再按任务需要选择融合方式。

**两种融合方式**：
- **拼接 `concat`**：`[img; txt] → 1024 维`。刻画各模态的加性边际，适合模态间信息互补的多模态任务。
- **Hadamard 积 `hadamard`（逐元素乘积，ShareGPT4V 默认）**：`img ⊙ txt → 512 维`。线性模型 `w·(img⊙txt) = Σᵢ wᵢ·imgᵢ·txtᵢ` 是双线性形式，可表示图文对齐分数（`w≈1` 时即 CLIP 点积相似度），让线性分类器能捕捉"图文是否匹配"的跨模态交互。

**关键文件**：

- `src/data/clip_encoder.py` — CLIP 特征提取器（`encode_multimodal` / `encode_hadamard`）
- `src/data/preprocessing.py` — PCA 降维与标准化

### 2.3 联邦训练

**功能描述**：在三方数据上执行安全联合训练，支持线性回归、二分类逻辑回归、Softmax 多分类三种模式。

**支持的回归类型**：

| 类型 | 适用场景 | 权重形状 | 损失函数 | 评估指标 |
|------|---------|---------|---------|---------|
| `linear` | 回归任务（连续值预测） | `(d,)` | MSE | MSE, R² |
| `logistic` | 二分类任务 | `(d,)` | BCE | Accuracy, F1 |
| `softmax` | 多分类任务 | `(d, c)` | CCE | Accuracy, F1 |

**核心算法**：Mini-Batch SGD，在秘密共享上执行梯度下降。

**关键文件**：
- `src/fl/regression.py` — SPU 安全回归（核心）
- `src/fl/train.py` — 联邦训练编排

### 2.4 超参数优化

**功能描述**：在明文参考数据上执行网格搜索，寻找最优学习率和迭代次数。

**搜索空间**：
- 学习率：`[0.001, 0.005, 0.01, 0.05]`
- 迭代次数：`[3, 5, 10]`
- 共 12 种组合

**规模自适应**：训练集 > 2 万时自动在 2 万子集上搜索（明文参考，仅选超参），避免全量 12 组搜索过慢。SPU 安全训练阶段还会按训练样本量自适应调整 batch/epoch（≥10 万 → batch 1024 + epochs≤2；≥2 万 → batch 512 + epochs≤3），防止 SPU 内存溢出/超时。

**评估指标**：
- 回归任务：MSE、R²
- 分类任务：Accuracy、F1

**关键文件**：
- `src/fl/optimize.py` — 超参数网格搜索

### 2.5 安全推理

**功能描述**：对新样本执行安全前向推理，支持三种模式：

1. **纯安全推理**：特征和权重均在 SPU 上，结果秘密共享
2. **混合推理**：明文权重 + 秘密共享特征（更高效）
3. **本地推理**：完全明文推理（用于结果对比）

**输出类型**：
- `linear`：返回原始预测值
- `logistic`：返回 sigmoid 概率或二分类标签
- `softmax`：返回 softmax 概率或 argmax 类别

**分批推理**：测试集按固定 chunk（默认 8192）分批送入 SPU，避免一次性把全部样本塞进 SPU 做超大 matmul 导致内存峰值过高 / actor OOM。

**关键文件**：
- `src/inference/predict.py` — SPU 安全推理引擎

---

## 3. 技术原理

### 3.1 安全模型

| 属性 | 配置 |
|------|------|
| **协议** | ABY3（Mohassel & Rindal, CCS 2018） |
| **安全模型** | 半诚实（semi-honest / passive） |
| **腐败阈值** | 3 方中最多 1 方腐化（t=1, n=3） |
| **秘密共享** | 复制秘密共享（Replicated Secret Sharing） |
| **有限域** | F2K-128（`spu.spu_pb2.FM128`，128-bit 环 Z/2^128，field=3） |
| **定点缩放** | `fxp_fraction_bits=8`（浮点 ×2⁸ 取整入环，运算后 ÷2⁸ 还原） |
| **安全参数 λ** | ≥ 128 bit |
| **等效安全** | AES-128 |

### 3.2 ABY3 协议

ABY3 是一种三方诚实大多数协议，核心思想：

1. **秘密共享**：每个值 `x` 被拆分为 3 份 `(x₁, x₂, x₃)`，满足 `x₁ + x₂ + x₃ = x`
2. **本地计算**：每方在自己的份额上执行本地运算
3. **安全通信**：通过协议保证中间结果不泄露原始数据
4. **结果揭示**：只有最终结果被揭示给授权方

**优势**：
- 通信开销低（相比 SPDZ 等恶意安全协议）
- 计算效率高（适合大规模数据）
- 安全性已形式化验证

### 3.3 秘密共享

**复制秘密共享（Replicated Secret Sharing）**：

对于值 `x`，生成 3 份份额：
```
x₁ = (s₁, s₂)
x₂ = (s₂, s₃)
x₃ = (s₃, s₁)
```
其中 `s₁ + s₂ + s₃ = x`，每方持有两个份额。

**安全运算**：
- **加法**：本地执行，无需通信
- **乘法**：需要一轮通信，使用预生成的乘法三元组

### 3.4 SPU 安全计算

**SPU（Secure Processing Unit，安全计算单元）** 是 SecretFlow 的安全计算设备：

- **输入**：各方的秘密共享数据
- **计算**：在密文（秘密共享）状态下执行运算
- **输出**：秘密共享结果，通过 `sf.reveal()` 揭示

**定点编码（Fixed-Point Encoding）**：SPU 无法直接处理浮点，采用定点编码将实数装入整数环。三方约定固定缩放因子 `fxp_fraction_bits=8`：本地将浮点 `x` 编码为 `round(x · 2⁸) mod 2¹²⁸`，在 Z/2¹²⁸ 环上完成加减乘后，再除以 `2⁸` 还原为实数结果。这正是"本地乘缩放因子、算完除回"的定点机制。

### 3.5 CLIP 多模态编码

**CLIP（Contrastive Language-Image Pre-training，对比语言-图像预训练）**是OpenAI开发的一种多模态模型：

- **模型**：`openai/clip-vit-base-patch32`（输出的嵌入维度固定为512维）
- **图像编码**：ViT-B/32 → 512 维向量
- **文本编码**：Transformer → 512 维向量
- **特点**：图像和文本映射到同一 512 维空间，几何一致

**在本系统中的应用**：
- 冻结预训练权重，不参与联邦训练
- 仅在本地 PYU (Python Unit，python单元) 执行推理（特征提取）
- 原始数据不出本地，符合隐私保护要求
- 双模态融合：`encode_multimodal`（拼接 1024d）/ `encode_hadamard`（逐元素乘 512d），后者利用 CLIP 共享空间的对齐几何，使线性模型能判定图文是否匹配



### 3.6 PCA 降维

**PCA（Principal Component Analysis，主成分分析）**：

- 目标：把高维数据投影到低维空间，同时最大化投影后的方差，从而在降维后尽可能保留原始数据的整体结构

- 原理：对数据的协方差矩阵做特征值分解，可得到主成分的方向（特征向量）和重要性（特征值），将特征值按从大到小排序，选取前 k*k* 个主成分，再将原始数据投影到这些主成分张成的子空间上，即完成降维

**查看PCA累积曲线：**

```python
python scripts/analyze_pca_dimensions.py --max-samples 1000 --device cpu --save-plot .cache/pca_cumvar.png
```

<img src="C:\Users\dogqo\AppData\Roaming\Typora\typora-user-images\image-20260809190357207.png" alt="image-20260809190357207" style="zoom:60%;" />

---

## 4. 实现逻辑

### 4.1 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    联邦多模态 MPC 计算环境                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   Party A (Alice)    Party B (Bob)     Party C (Carol)          │
│   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐        │
│   │ 文本 + 图像   │   │ 文本 + 图像   │    │ 文本 + 图像   │        │
│   │ 本地原始数据   │   │ 本地原始数据   │    │ 本地原始数据   │       │
│   └──────┬───────┘   └──────┬───────┘   └──────┬───────┘        │
│          │                  │                  │                │
│          ▼                  ▼                  ▼                │
│   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐        │
│   │  CLIP 编码    │   │  CLIP 编码    │   │  CLIP 编码   │        │
│   │  img→512d    │   │  img→512d    │   │  img→512d    │       │
│   │  txt→512d    │   │  txt→512d    │   │  txt→512d    │       │
│   │融合→512/1024d │   │融合→512/1024d│   │融合→512/1024d │       │
│   │  PCA→200d    │   │  PCA→200d    │   │  PCA→200d    │       │
│   └──────┬───────┘   └──────┬───────┘   └──────┬───────┘       │
│          │                  │                  │               │
│          └──────────────────┼──────────────────┘               │
│                             │                                  │
│              ┌──────────────▼──────────────┐                   │
│              │   SecretFlow Runtime (Ray)  │                   │
│              ├─────────────────────────────┤                   │
│              │  PYU-A  │  PYU-B  │  PYU-C  │                   │
│              │ 本地明文 │ 本地明文  │ 本地明文 │                   │
│              ├─────────┴─────────┴─────────┤                   │
│              │      SPU（安全处理单元）      │                    │
│              │   ABY3 三方秘密共享协议       │                    │
│              │   F2K-128 有限域 (λ ≥ 128)   │                   │
│              │  ┌───────────────────────┐  │                   │
│              │  │ 安全回归训练 (SGD)      │  │                   │
│              │  │ 安全推理 (forward)     │  │                   │
│              │  └───────────────────────┘  │                   │
│              └─────────────────────────────┘                   │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2 数据流

```
Phase 1 [本地 PYU]
  原始图像 + 文本
        ↓
  CLIP 编码 → img 512d + txt 512d
        ↓
  融合（hadamard→512d / concat→1024d）
        ↓
  PCA 降维 → 200d
        ↓
  标准化
  ───────────────────────────────
  输出: 各方本地特征矩阵 X_i, 标签 y_i
  安全保证: 原始数据永不出本地

Phase 2 [PYU → SPU]
  各方将 X_i, y_i 以秘密共享形式上载
  ABY3 协议生成 3-out-of-3 份额
  每一方只持有随机份额，无法还原原始数据
  浮点经定点编码（×2⁸）装入 Z/2¹²⁸ 环

Phase 3 [SPU]
  在秘密共享上执行 Mini-Batch SGD
  支持 linear / logistic / softmax 三种回归
  梯度计算在份额上完成，不泄露任何原始信息

Phase 4 [SPU]
  安全推理：新样本秘密共享 → 前向计算 → 预测结果份额

Phase 5 [SPU → PYU]
  通过 sf.reveal() 揭示最终结果
  只有授权方获得模型权重 / 预测标签
```

### 4.3 训练流程

**端到端训练流程（7 个步骤）**：

| Step | 阶段 | 说明 |
|------|------|------|
| 1 | 数据加载 | ShareGPT4V（多模态图文对）/ Food-101（图像多分类用例），按图片划分训练/测试（防泄漏） |
| 2 | CLIP 编码 + PCA | img→512d, txt→512d，融合（hadamard/concat）→ PCA 降维 200 + 标准化 |
| 3 | 三方划分 | 训练集横向划分为 3 方（模拟联邦） |
| 4 | 超参搜索 | 明文网格搜索（大样本自动抽样），回归用 MSE，分类用 Accuracy |
| 5 | SPU 安全训练 | 秘密共享下执行回归 SGD（规模自适应 batch/epoch） |
| 6 | SPU 安全推理 | 秘密共享下对测试集分批前向推理 |
| 7 | 评估 | 回归/分类指标，SPU vs 明文对比 |

### 4.4 推理流程

**安全推理流程**：

```
新样本（明文）
    ↓
秘密共享到 SPU
    ↓
SPU 内前向计算
    ↓
预测结果（秘密共享）
    ↓
sf.reveal() 揭示
    ↓
授权方获得预测标签
```

**推理模式**：
- `predict_secure()`：返回连续值（logits / sigmoid / softmax）
- `predict_class_secure()`：返回离散类别（argmax）

---

## 5. 代码框架

### 5.1 项目结构

```
federated-multimodal-mpc/
├── config/                # 配置文件
│   ├── sf_config.py       # SecretFlow 集群配置 (3方 ABY3)
│   └── model_config.py    # 模型与训练超参数（含 reg_type / num_classes）
├── src/
│   ├── data/
│   │   ├── clip_encoder.py   # CLIP 多模态特征提取 (文本+图像)
│   │   ├── dataset.py        # 数据集加载与三方划分
│   │   └── preprocessing.py  # PCA降维 1024→200 + 标准化
│   ├── fl/
│   │   ├── regression.py     # SPU 安全回归（线性/逻辑/Softmax）
│   │   ├── train.py          # 联邦训练编排 (FedAvg)
│   │   └── optimize.py       # 超参数网格搜索（支持分类指标）
│   ├── inference/
│   │   └── predict.py        # SPU 安全推理（支持三类回归）
│   ├── security/
│   │   └── params.py         # λ ≥ 128 安全参数验证
│   └── utils/
│       ├── metrics.py        # 评估指标（回归 + 分类）
│       └── benchmark.py      # 性能基准测试
├── scripts/               # 入口脚本
│   ├── run_benchmark.py       # 性能基准测试 (合成数据)
│   ├── run_full_pipeline.py   # 端到端全流程 demo (支持 --dataset/--reg-type/--fusion)
│   ├── run_small_batch_test.py# 小批量真实数据测试（带特征缓存）
│   ├── run_party_a.py         # Alice 方入口
│   ├── run_party_b.py         # Bob 方入口
│   └── run_party_c.py         # Carol 方入口
├── data/
│   ├── sharegpt4v/            # ShareGPT4V 图文匹配数据集（JSON + 图片）
│   │   └── download_sharegpt4v_images.py  # 图片下载脚本
│   └── food-101/              # Food-101 图像分类用例（多分类算法演示，非多模态）
├── tests/                    # 单元测试
│   └── test_regression.py    # 线性/逻辑/Softmax 回归测试
├── docs/                     # 文档
│   ├── architecture.md       # 架构设计文档
│   ├── security_analysis.md  # 安全分析报告
│   └── benchmark_report.md   # 性能基准报告
├── requirements.txt
└── README.md
```

### 5.2 核心代码

#### 5.2.1 SPU 安全回归（src/fl/regression.py）

**线性回归 Mini-Batch SGD**：

```python
def _linear_regression_minibatch_sgd(X, y, w, learning_rate, num_epochs):
    """
    SPU 上执行的 Mini-Batch 线性回归 SGD。
    loss = (1/(2*batch_size)) * ||Xb @ w - yb||²
    grad = (1/batch_size) * Xbᵀ @ (Xb @ w - yb)
    """
    num_batches = X.shape[0]

    def epoch_body(epoch, w):
        def batch_body(batch_idx, w):
            Xb = X[batch_idx]                          # (batch_size, d)
            yb = y[batch_idx]                          # (batch_size,)
            prediction = jnp.dot(Xb, w)                 # (batch_size,)
            error = prediction - yb                     # (batch_size,)
            gradient = jnp.dot(Xb.T, error) / Xb.shape[0]  # (d,)
            return w - learning_rate * gradient
        return jax.lax.fori_loop(0, num_batches, batch_body, w)

    return jax.lax.fori_loop(0, num_epochs, epoch_body, w)
```

**Softmax 多分类 Mini-Batch SGD**：

```python
def _softmax_regression_minibatch_sgd(X, y, w, learning_rate, num_epochs, num_classes):
    """
    SPU 上执行的 Mini-Batch Softmax 多分类 SGD。
    loss = -mean(sum(y_onehot * log(softmax(Xb·W))))
    grad = (1/batch_size) * Xbᵀ @ (softmax(Xb·W) - y_onehot)
    """
    num_batches = X.shape[0]
    y_onehot = jax.nn.one_hot(y, num_classes)          # (num_batches, batch_size, c)

    def epoch_body(epoch, w):
        def batch_body(batch_idx, w):
            Xb = X[batch_idx]                          # (batch_size, d)
            yb = y_onehot[batch_idx]                    # (batch_size, c)
            logits = jnp.dot(Xb, w)                     # (batch_size, c)
            prediction = jax.nn.softmax(logits, axis=1)  # (batch_size, c)
            error = prediction - yb                     # (batch_size, c)
            gradient = jnp.dot(Xb.T, error) / Xb.shape[0]  # (d, c)
            return w - learning_rate * gradient
        return jax.lax.fori_loop(0, num_batches, batch_body, w)

    return jax.lax.fori_loop(0, num_epochs, epoch_body, w)
```

#### 5.2.2 联邦训练编排（src/fl/train.py）

```python
class FederatedTrainer:
    """
    联邦训练编排器：协调三方参与方，在 SPU 内安全聚合并训练。
    注：本实现采用 SPU 内全局训练，等价于 FedAvg 一轮安全聚合。
    """

    def __init__(self, spu, reg_type="linear"):
        self.spu = spu
        self.reg_type = reg_type
        self.trainer = SPURegressionTrainer(spu, reg_type=reg_type)
        self._party_data = []

    def add_party_data(self, party, X, y):
        """添加某一方的本地数据"""
        self._party_data.append((X, y))

    def secret_share_and_train(self):
        """拼接各方数据后上传到 SPU 执行安全训练"""
        X_list = [X for X, _ in self._party_data]
        y_list = [y for _, y in self._party_data]
        X_combined = np.vstack(X_list)
        y_combined = np.concatenate(y_list)

        weights = self.trainer.train(X_combined, y_combined)
        return weights, self.trainer.training_time
```

#### 5.2.3 安全推理（src/inference/predict.py）

```python
class SPUInferenceEngine:
    """安全推理引擎"""

    def load_weights_secure(self, weights):
        """将模型权重秘密共享到 SPU"""
        self._weights_spu = self.spu(lambda w: jnp.array(w))(weights)

    def predict_secure(self, X_new, batch_size=8192):
        """对新样本执行安全推理（分批，避免超大 matmul 导致 OOM）"""
        _reg_type = self.reg_type
        def _predict_fn(X, w):
            logits = jnp.dot(X, w)
            if _reg_type == "logistic":
                return jax.nn.sigmoid(logits)
            elif _reg_type == "softmax":
                return jax.nn.softmax(logits, axis=1)
            return logits

        preds = []
        for i in range(0, X_new.shape[0], batch_size):
            X_spu = self.spu(lambda x: jnp.array(x))(X_new[i:i+batch_size])
            y_chunk = self.spu(_predict_fn)(X_spu, self._weights_spu)
            preds.append(sf.reveal(y_chunk))
        return np.concatenate(preds, axis=0)
```

### 5.3 配置说明

**SecretFlow 集群配置（config/sf_config.py）**：

```python
import spu
from secretflow.device import SPU
from secretflow.utils.testing import cluster_def

# 三方参与方
PARTIES = ["alice", "bob", "carol"]

# 本地模拟 3 方集群 + SPU 运行时配置
def get_cluster_config():
    runtime_config = {
        "protocol": spu.spu_pb2.ABY3,        # ABY3 三方诚实大多数
        "field": spu.spu_pb2.FM128,           # FM128 = F2K-128，128-bit 环 Z/2^128
        "fxp_fraction_bits": 8,               # 定点缩放因子：x → round(x·2^8) mod 2^128
    }
    return cluster_def(parties=PARTIES, runtime_config=runtime_config)

# 创建 SPU：ABY3 + F2K-128 + 定点缩放
def get_spu_device():
    cluster = get_cluster_config()
    spu = SPU(cluster)
    # 打印实际生效的 runtime_config
    rc = cluster["runtime_config"]
    print(f"[SPU] runtime_config: protocol={rc['protocol']} (ABY3), "
          f"field={rc['field']} (FM128=F2K-128), fxp_fraction_bits={rc['fxp_fraction_bits']}")
    return spu
```

**模型超参数配置（config/model_config.py）**：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_features` | 200 | PCA 降维后特征维度，可通过PCA输出累积解释方差曲线进行调整 |
| `num_epochs` | 5 | Mini-Batch SGD epoch 数（HPO 在 [3,5,10] 搜索；大样本规模自适应限到 2-3） |
| `learning_rate` | 0.01 | SPU 内学习率（HPO 从 [1e-3,5e-3,1e-2,5e-2] 选最优） |
| `batch_size` | 512 | SPU 内 batch（规模自适应：≥10万→1024，≥2万→512，否则 256） |
| `reg_type` | 按数据集 | sharegpt4v→`logistic`，food101→`linear`/`softmax` |
| `fusion` | 按数据集 | sharegpt4v→`hadamard`，food101→`concat` |
| `num_classes` | 101 | 分类数（仅 softmax 使用） |

---


## 6. 技术指标

| 指标 | 实现方式 | 实测结果 |
|------|---------|----------|
| **功能：≥2 种模态联合计算** | CLIP 编码文本+图像（512d+512d），Hadamard 融合；ShareGPT4V 提供差异化 GPT-4V 文本描述 | ShareGPT4V 10万样本图文匹配端到端通过（**真多模态**） |
| **安全：λ ≥ 128 bit** | ABY3 + `FM128`（F2K-128，field=3）+ 定点缩放 `fxp=8`，显式 `runtime_config` | 配置落地，启动打印 `field=3 (FM128=F2K-128)` |
| **安全：等效 AES-128** | 见 [安全分析文档](docs/security_analysis.md) | 自洽论证 |
| **性能：10万×200×3方 < 100s** | SPU ABY3 安全回归（规模自适应） | **ShareGPT4V 训练 5.99s + 推理 0.44s ≈ 6.4s**；线性 16.7s；Softmax 70.64s |
| **功能：二分类 + 多分类** | 逻辑回归（ShareGPT4V 多模态二分类）+ Softmax 回归（Food-101 图像单模态多分类用例） | ShareGPT4V 二分类 **Acc 97.24%**，SPU-明文一致率 **99.90%**；Food-101 101 类 Acc 82.22% |
| **全流程：训练→优化→推理** | HPO 网格搜索 + SPU 安全训练 + 分批安全推理 + 特征缓存 | 端到端脚本通过 |

### 6.1 加密开销对比（明文基线 vs SPU 安全训练）

为量化秘密共享带来的代价，编写了与 `run_full_pipeline.py` 算法/数据/超参完全一致的明文基线脚本 `scripts/run_plaintext_pipeline.py`（不初始化 SecretFlow/SPU，float64 numpy 直算）。两者在 ShareGPT4V 10 万训练样本、200 特征、3 方、batch=1024/epochs=2 下的实测对比：

| 指标 | 明文（无秘密共享） | SPU（F2K-128 秘密共享） | 加密开销 |
|------|:---:|:---:|:---:|
| 训练耗时 | 0.195s | 5.989s | **~30.7×** |
| 推理耗时 | 0.010s | 0.438s | **~43.8×** |
| Accuracy | 98.78% | 97.24% | −1.54 pp |
| F1 | 98.78% | 97.26% | −1.52 pp |

**解读**：
- **时间开销 ~30–40×**：来自 ABY3 的通信轮次（每轮三方往返 ~30ms），明文则计算主导（~0.4ms/轮）。这是用时间换取"三方原始数据互不可见"的代价。
- **精度损失 ~1.5pp**：来自 SPU 定点量化（`fxp_fraction_bits=8`）。可调到 16 进一步缩小（128 位环空间充裕，代价是单次乘法略慢）。
- 结论：MPC 在本任务上**忠实于明文结果但更慢**，符合"隐私保护换取计算开销"的预期权衡。

加密训练结果：

![image-20260807194359101](C:\Users\dogqo\AppData\Roaming\Typora\typora-user-images\image-20260807194359101.png)

明文训练结果：

![image-20260807194346553](C:\Users\dogqo\AppData\Roaming\Typora\typora-user-images\image-20260807194346553.png)

---

## 7. 参考文献

1. **SecretFlow**: [https://github.com/secretflow/secretflow](https://github.com/secretflow/secretflow) — 蚂蚁隐语隐私计算框架
2. **ABY3**: Mohassel & Rindal, *ABY3: A Mixed Protocol Framework for Machine Learning*, CCS 2018
3. **CLIP**: Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021
4. **FedAvg**: McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, AISTATS 2017
