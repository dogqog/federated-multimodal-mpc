# 联邦多模态 MPC 计算环境

基于 [SecretFlow（隐语）](https://github.com/secretflow/secretflow) 框架构建的隐私保护联邦计算环境，支持**文本+图像多模态数据**在**三方**之间的**安全联合计算**，覆盖**训练 → 优化 → 推理**全流程。

底层采用 **ABY3 三方秘密共享协议**，满足 λ ≥ 128 bit 安全要求（等效 AES-128），支持三种回归类型：
- **线性回归**（MSE 损失）— 实测 10万样本×200特征×3方 < 17s
- **二分类逻辑回归**（sigmoid + BCE）
- **Softmax 多分类回归**（softmax + CCE）— 完整 Food-101（75,750 样本×101 类）**70.64s，Accuracy 82.22%**

---

## 目录

- [技术指标](#技术指标)
- [项目结构](#项目结构)
- [系统架构](#系统架构)
- [数据流](#数据流)
- [快速开始](#快速开始)
  - [环境要求](#环境要求)
  - [安装](#安装)
  - [下载数据集](#下载数据集)
  - [运行 Demo](#运行-demo)
  - [性能基准测试](#性能基准测试)
- [使用方法](#使用方法)
  - [回归类型选择](#回归类型选择)
  - [使用 Food101 真实多模态数据（完整流程）](#使用-food101-真实多模态数据完整流程)
  - [三方联邦训练](#三方联邦训练)
  - [端到端完整 Pipeline](#端到端完整-pipeline)
- [技术指标覆盖](#技术指标覆盖)
- [参考文献](#参考文献)

---

## 技术指标

| 指标 | 实现方式 | 实测结果 | 状态 |
|------|---------|----------|------|
| 功能：≥2 种模态联合计算 | CLIP 编码文本+图像（各 512 维 → 拼接 1024 维） | 75,750 样本 Food101 端到端通过 | ✅ |
| 安全：λ ≥ 128 bit | ABY3 协议 F2K-128 有限域（field=3） | 理论论证完成 | ✅ |
| 安全：等效 AES-128 | 见 [安全分析文档](docs/security_analysis.md) | 自洽论证 | ✅ |
| 性能：10万×200×3方 < 100s | SPU ABY3 安全回归 | **线性 16.7s / Softmax 75K~70.64s** | ✅ |
| 功能：支持多分类/二分类 | Softmax 回归 + 逻辑回归 | 101 类多分类 Accuracy 82.22% | ✅ |
| 全流程：训练→优化→推理 | FedAvg + 网格搜索 + SPU 安全推理 | 端到端脚本通过 | ✅ |

---

## 项目结构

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
│   ├── run_full_pipeline.py   # 端到端全流程 demo (支持 --reg-type)
│   ├── run_small_batch_test.py# 小批量真实数据测试
│   ├── run_party_a.py         # Alice 方入口
│   ├── run_party_b.py         # Bob 方入口
│   └── run_party_c.py         # Carol 方入口
├── data/
│   └── food-101/             # Food101 多模态数据集
├── tests/                    # 单元测试
│   └── test_regression.py    # 线性/逻辑/Softmax 回归测试
├── docs/                     # 文档
│   ├── architecture.md       # 架构设计文档
│   ├── security_analysis.md  # 安全分析报告
│   └── benchmark_report.md   # 性能基准报告
├── requirements.txt
└── README.md
```

---

## 系统架构

```
Party A (Alice)     Party B (Bob)     Party C (Carol)
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│ 文本 + 图像      │ │ 文本 + 图像      │ │ 文本 + 图像      │
│ (本地原始数据)   │ │ (本地原始数据)   │ │ (本地原始数据)   │
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘
         │                   │                   │
         ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│ CLIP 编码器      │ │ CLIP 编码器      │ │ CLIP 编码器      │
│ 图像→512维       │ │ 图像→512维       │ │ 图像→512维       │
│ 文本→512维       │ │ 文本→512维       │ │ 文本→512维       │
│ 拼接→1024维      │ │ 拼接→1024维      │ │ 拼接→1024维      │
│ PCA→200维        │ │ PCA→200维        │ │ PCA→200维        │
│ 原始数据不出本地  │ │ 原始数据不出本地  │ │ 原始数据不出本地  │
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘
         │                   │                   │
         └───────────────────┼───────────────────┘
                             │
                             ▼
              ┌─────────────────────────────┐
              │    SecretFlow Runtime       │
              │    PYU-A / PYU-B / PYU-C    │
              │       (本地明文计算)         │
              ├─────────────────────────────┤
              │    SPU (安全处理单元)         │
              │    ABY3秘密共享协议           │
              │    F2K-128 有限域 (λ≥128)   │
              │  ┌───────────────────────┐  │
              │  │ 安全回归 (SGD):        │  │
              │  │ • 线性: Xw (MSE)      │  │
              │  │ • 逻辑: sigmoid(Xw)   │  │
              │  │ • Softmax: softmax(XW)│  │
              │  │ 梯度在秘密共享上计算    │  │
              │  └───────────────────────┘  │
              └─────────────────────────────┘
```

### 安全模型

| 属性 | 配置 |
|------|------|
| 协议 | ABY3（Mohassel & Rindal, CCS 2018）|
| 安全模型 | 半诚实 (semi-honest / passive) |
| 腐败阈值 | 3 方中最多 1 方腐化 (t=1, n=3) |
| 秘密共享 | 复制秘密共享 (Replicated Secret Sharing) |
| 有限域 | F2K-128 (128-bit binary field, field=3) |
| λ | ≥ 128 bit |
| 等效安全 | AES-128 |

---

## 数据流

```
Phase 1 [本地 PYU]   原始数据 → CLIP编码 → PCA降维 → 标准化
                     原始数据永不出本地
                          ↓
Phase 2 [PYU→SPU]   特征矩阵秘密共享 (ABY3: 3-out-of-3 sharing)
                    每一方只上传秘密份额，原始数据不泄露
                          ↓
Phase 3 [SPU]       安全回归训练 (SGD on shares)
                    三种模式可选:
                    • linear:    Xw → MSE loss
                    • logistic:  sigmoid(Xw) → BCE loss
                    • softmax:   softmax(XW) → CCE loss
                    100K×200 < 100s (线性实测 16.7s)
                          ↓
Phase 4 [SPU]       安全推理 (测试样本秘密共享 → 预测)
                    根据 reg_type 返回 logits/sigmoid/softmax
                          ↓
Phase 5 [SPU→PYU]   结果揭示给授权方
                    只有最终预测结果被揭示
```

---

## 快速开始

### 环境要求

- **操作系统**: Linux / macOS / Windows + WSL2
- **Python**: 3.8+ (推荐 3.10)
- **硬件**: x86_64，推荐 GPU (CLIP 编码加速)
- **磁盘**: 至少 10GB（包含数据集）

### 安装

```bash
# 1. 创建虚拟环境
conda create -n sf python=3.10
conda activate sf

# 2. 安装依赖
pip install -r requirements.txt

# 3. （可选）验证安装
python -c "import secretflow; print('SecretFlow:', secretflow.__version__)"
```

如果使用 GPU 加速 CLIP 编码，确保安装 CUDA 版本的 PyTorch：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 下载数据集

#### Food101（推荐）

```bash
python -c "from torchvision.datasets import Food101; Food101(root='./data/food101', split='train', download=True)"
```

手动下载：https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz → 解压到 `data/food-101/`

#### CLIP 模型

首次运行时会自动从 HuggingFace 下载，国内用户可使用镜像：

```bash
HF_ENDPOINT=https://hf-mirror.com python scripts/run_small_batch_test.py
```

模型缓存到 `~/.cache/huggingface/hub/` 后不再需要镜像。

### 运行 Demo

```bash
# 方式 1：小批量真实数据测试（推荐优先运行，验证环境）
python scripts/run_small_batch_test.py --max-samples 1000

# 方式 2：端到端完整流程（训练→优化→推理）
python scripts/run_full_pipeline.py --max-samples 1000

# 方式 3：多分类 Softmax 回归（Food-101 101 类分类）
python scripts/run_full_pipeline.py --max-samples 1000 --reg-type softmax

# 方式 4：性能基准测试（合成数据，验证 10万×200×3方 < 100s）
python scripts/run_benchmark.py
```

所有脚本默认**单机本地模拟**三方，无需启动多个终端。

---

## 使用方法

### 回归类型选择

系统支持三种回归类型，通过 `--reg-type` 参数选择：

| 类型 | 适用场景 | 权重形状 | 损失函数 | 评估指标 |
|------|---------|---------|---------|---------|
| `linear` | 回归任务（连续值预测） | `(d,)` | MSE | MSE, R² |
| `logistic` | 二分类任务 | `(d,)` | BCE | Accuracy, F1 |
| `softmax` | 多分类任务 | `(d, c)` | CCE | Accuracy, F1 |

### 使用 Food101 真实多模态数据（完整流程）

```bash
# 线性回归（默认）
python scripts/run_full_pipeline.py --max-samples 5000

# Softmax 多分类
python scripts/run_full_pipeline.py --max-samples 5000 --reg-type softmax
```

流程：

| Step | 阶段 | 说明 |
|------|------|------|
| 1 | 数据加载 | 从 Food101 读取图像+类别文本 |
| 2 | CLIP 编码 | 图像→512维, 文本→512维, 拼接→1024维 |
| 3 | PCA 降维 | 1024→200 维 + 标准化 |
| 4 | 数据划分 | 训练/测试=80/20, 再分为 3 方 |
| 5 | 超参搜索 | 明文网格搜索（回归用 MSE，分类用 Accuracy）|
| 6 | SPU 安全训练 | 秘密共享下执行回归 SGD |
| 7 | SPU 安全推理 | 秘密共享下对新样本做前向推理 |
| 8 | 评估 | 回归/分类指标，SPU vs 明文对比 |

参数说明：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--max-samples` | 1000 | 使用样本数 |
| `--reg-type` | `linear` | 回归类型（`linear`/`logistic`/`softmax`）|
| `--synthetic` | False | 使用合成数据（跳过 CLIP 编码）|
| `--test-ratio` | 0.2 | 测试集比例 |

### 三方联邦训练

模拟横向联邦场景（三方各持有不同数据子集），任一方均可发起训练：

```bash
python scripts/run_party_a.py
```

参数配置在 [config/model_config.py](config/model_config.py)：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_samples` | 100,000 | 总样本数 |
| `num_features` | 200 | 特征维度 |
| `num_iterations` | 30 | SGD 迭代次数 |
| `learning_rate` | 0.001 | SPU 内学习率 |
| `batch_size` | 1024 | SPU 内 batch 大小 |
| `reg_type` | `"linear"` | 回归类型（`linear`/`logistic`/`softmax`）|
| `num_classes` | 101 | 分类数（仅 softmax 使用）|

### 端到端完整 Pipeline

```bash
# 线性回归（完整 Food-101 数据集）
python scripts/run_full_pipeline.py --max-samples 75750

# Softmax 多分类（完整 Food-101 数据集，101 类）
python scripts/run_full_pipeline.py --max-samples 75750 --reg-type softmax
```

Softmax 多分类输出示例：

```
============================================================
Step 5: SPU 安全训练
============================================================
[SPU] Starting secure softmax regression training (Mini-Batch SGD)...
       Dimensions: 60600 samples × 200 features
       Epochs: 10, LR: 0.05, Batch: 256
       Protocol: ABY3 (3-party secret sharing)
       Batches per epoch: 236, Effective samples: 60416
[SPU] Training completed in 70.622s
[SPU] 安全训练完成，耗时 70.640s
[SPU] 权重 shape: (200, 101)

============================================================
Step 6: SPU 安全推理
============================================================
[Inference] Weights loaded to SPU: (200, 101)
[Inference] Secure class prediction on 15150 samples...
[Inference] 安全推理完成，耗时 1.835s

============================================================
Step 7: 评估
============================================================
Accuracy (SPU):  0.8222
F1 (SPU):        0.8234
Accuracy (明文): 0.8222
SPU vs 明文一致率: 1.0000

分类报告:
  accuracy: 0.8221782178217821
  precision_macro: 0.8234419104883953
  recall_macro: 0.823360909620307
  f1_macro: 0.8234014080122666
  n_samples: 15150

============================================================
完整流程结束
============================================================
样本数:        75750
特征维度:      200
回归类型:      softmax
最优超参数:    {'learning_rate': 0.05, 'num_epochs': 10}
SPU 训练耗时:  70.640s
SPU 推理耗时:  1.835s
测试集 Accuracy: 0.8222
============================================================
```

---

## 技术指标覆盖

| 指标 | 实现方式 | 验证手段 | 状态 |
|------|---------|---------|------|
| ≥2 种模态联合计算 | CLIP 编码文本+图像（Food101 真实数据） | 端到端 pipeline | ✅ |
| λ ≥ 128 bit | ABY3 协议 F2K-128 有限域（field=3） | 理论论证 + 配置验证 | ✅ |
| 等效 AES-128 | 128-bit 秘密共享域 | 安全分析文档 | ✅ |
| 10万×200×3方 < 100s | SPU ABY3 安全回归 | **线性 16.7s / Softmax 75K~70.64s** | ✅ |
| 多分类/二分类支持 | Softmax 回归 + 逻辑回归 | 101 类 Food-101 Accuracy 82.22% | ✅ |
| 训练→优化→推理全流程 | FedAvg + 网格搜索 + SPU 安全推理 | `run_full_pipeline.py` | ✅ |

---

## 参考文献

1. **SecretFlow**: [https://github.com/secretflow/secretflow](https://github.com/secretflow/secretflow) — 蚂蚁隐语隐私计算框架
2. **ABY3**: Mohassel & Rindal, *ABY3: A Mixed Protocol Framework for Machine Learning*, CCS 2018
3. **CLIP**: Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021
4. **FedAvg**: McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, AISTATS 2017
