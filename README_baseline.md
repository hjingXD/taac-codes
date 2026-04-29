# TAAC2026 Baseline 极速理解文档

## 一、竞赛背景

- **2026 腾讯统一推荐挑战赛（TENCENT UNI-REC CHALLENGE）**
- **核心问题**：在一个模型架构中同时处理 **序列特征**（用户行为轨迹）和 **非序列特征**（用户/物品属性），统一建模预测 **pCVR**（post-click conversion rate，点击后转化率）
- **总奖金**：600 万元，学术赛道冠军 30 万美元
- **当前阶段**：Phase 3（2026.4.24 ~ 5.23），第一轮竞赛进行中

## 二、Baseline 代码结构

```
TAAC/
├── train/                          # 训练代码
│   ├── run.sh                      # 训练启动脚本（平台入口）
│   ├── train.py                    # 训练主入口（参数解析 + 主流程）
│   ├── model.py                    # PCVRHyFormer 模型定义（~1700行）
│   ├── dataset.py                  # Parquet 数据加载 + FeatureSchema
│   ├── trainer.py                  # 训练循环（BCE/Focal Loss + AUC 评估）
│   ├── utils.py                    # 工具函数（日志、早停、Focal Loss）
│   └── ns_groups.json              # NS 特征分组配置（可选）
├── eval/                           # 推理代码（上传平台评估用）
│   ├── infer.py                    # 推理脚本（必须包含 main() 函数）
│   ├── dataset.py                  # 与 train/dataset.py 相同
│   └── model.py                    # 与 train/model.py 相同
└── sample_data/                    # 样本数据（1000条）
    ├── demo_1000.parquet           # Parquet 数据文件
    └── README_data.md              # 数据说明文档
```

## 三、数据格式速览

| 类别 | 列数 | 类型 | 说明 |
|---|---|---|---|
| ID & Label | 5 | int64/int32 | `user_id`, `item_id`, `label_type`, `label_time`, `timestamp` |
| User Int Features | 46 | int64 / list<int64> | 用户离散特征（标量或数组） |
| User Dense Features | 10 | list<float> | 用户连续特征（数组） |
| Item Int Features | 14 | int64 / list<int64> | 物品离散特征 |
| Domain Sequence | 45 | list<int64> | 4 个行为域的序列特征 |

- **label**：`label_type == 2` 为正样本（转化），其余为负样本
- **格式**：Parquet，1000 行 x 120 列

## 四、模型架构：PCVRHyFormer

```
输入层
  ├── User Int Features ──→ Embedding Lookup ──┐
  ├── Item Int Features ──→ Embedding Lookup ──┤
  ├── User Dense Features ──→ Linear Project ──┼──→ NS Tokenizer（转为 token）
  ├── Item Dense Features ──→ Linear Project ──┤
  │
  ├── Domain A Sequence ──→ Embedding + Time Bucket ──┐
  ├── Domain B Sequence ──→ Embedding + Time Bucket ──┼──→ Seq Encoder（Transformer）
  ├── Domain C Sequence ──→ Embedding + Time Bucket ──┤     → Query Generator
  └── Domain D Sequence ──→ Embedding + Time Bucket ──┘

                         ↓
               HyFormer Block × N
  （序列 Query 与非序列 NS Token 做交叉注意力 + SwiGLU FFN）
                         ↓
               RankMixer（token 级别特征融合）
                         ↓
               Output Projection + Classifier
                         ↓
               pCVR 概率（0~1）
```

### 核心组件

| 组件 | 作用 |
|---|---|
| **NS Tokenizer** | 把非序列特征（user/item int+dense）编码为固定数量的 token |
| **Seq Encoder** | 对 4 个行为域序列分别做自注意力编码，支持 Transformer / SwiGLU / Longer 三种变体 |
| **HyFormer Block** | 交叉注意力层：序列 Query ←→ 非序列 NS Token，实现统一建模 |
| **RankMixer** | 对混合后的所有 token 做特征交互（可选 full/ffn_only/none） |
| **RoPE** | 可选的旋转位置编码，注入序列时序信息 |

## 五、训练流程速览

```python
# 1. 加载数据（Parquet → IterableDataset → DataLoader）
train_loader, valid_loader, dataset = get_pcvr_data(
    data_dir=..., schema_path=..., batch_size=256
)

# 2. 构建模型
model = PCVRHyFormer(
    user_int_feature_specs=...,    # [(vocab_size, offset, length), ...]
    item_int_feature_specs=...,    # 同上
    user_dense_dim=...,            # dense 特征总维度
    item_dense_dim=...,            # 同上
    seq_vocab_sizes=...,           # 各序列域 vocab
    d_model=64,                    # 隐藏维度
    num_hyformer_blocks=2,         # HyFormer 层数
    num_heads=4,                   # 注意力头数
    ...
)

# 3. 双优化器
sparse_optimizer = Adagrad(Embedding 参数, lr=0.05)
dense_optimizer  = AdamW(其余参数, lr=1e-4)

# 4. 训练循环
for epoch in range(num_epochs):
    for batch in train_loader:
        loss = BCEWithLogitsLoss(model(batch), label)
        loss.backward()
        sparse_optimizer.step()
        dense_optimizer.step()
    # 每轮验证 → 早停 / 保存 ckpt
    auc = roc_auc_score(y_true, y_pred)
```

### 关键超参数（run.sh 默认值）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--ns_tokenizer_type` | `rankmixer` | NS tokenizer 类型：rankmixer / group |
| `--user_ns_tokens` | 5 | user 非序列特征压缩为 5 个 token |
| `--item_ns_tokens` | 2 | item 非序列特征压缩为 2 个 token |
| `--num_queries` | 2 | 每个序列域生成 2 个 query token |
| `--d_model` | 64 | 模型隐藏维度 |
| `--emb_dim` | 64 | Embedding 维度 |
| `--num_hyformer_blocks` | 2 | HyFormer 层数 |
| `--num_heads` | 4 | 注意力头数 |
| `--seq_encoder_type` | `transformer` | 序列编码器类型 |
| `--batch_size` | run.sh 当前为 128 | 批量大小；云平台 19GB 卡上默认 256 可能 OOM |
| `--lr` | 1e-4 | 稠密参数学习率 |
| `--sparse_lr` | 0.05 | 稀疏 Embedding 学习率 |
| `--loss_type` | `bce` | BCE / Focal Loss |
| `--num_epochs` | run.sh 当前为 20 | 最大训练轮数（早停会提前终止） |
| `--patience` | run.sh 当前为 15 | 早停容忍轮数（验证 AUC 不提升） |
| `--reinit_sparse_after_epoch` | run.sh 当前为 0 | 从第 N 轮开始每轮结束后重置符合条件的 Embedding |
| `--reinit_cardinality_threshold` | run.sh 当前为 0 | 仅 vocab_size > 此值的 Embedding 被重置；0 表示全量重置正基数 Embedding |
| `--emb_skip_threshold` | 1000000 | 超过此 vocab_size 的特征不建 Embedding（省显存） |
| `--amp` | run.sh 当前开启 | CUDA 混合精度训练/评估，当前使用 bf16 降显存 |
| `--torch_compile` | 默认关闭 | 可选 `torch.compile(model.forward)` 加速 |

### ⚠️ 跨文件参数一致性（极易踩坑）

模型配置涉及 **三个文件** 联动，任一不一致都会导致 eval 时 **shape mismatch 或 d_model % T != 0 报错**：

```
train/run.sh         ← 训练入口，显式传参覆盖 train.py 默认值
train/train.py       ← argparse 默认值（env 变量 > 显式参数 > 默认值）
eval/infer.py        ← _FALLBACK_MODEL_CFG（当 ckpt 目录缺 train_config.json 时兜底）
```

**当前已同步的活跃配置（三者必须一致）：**

| 参数 | run.sh 显式值 | train.py 默认值 | infer.py fallback |
|---|---|---|---|
| `ns_tokenizer_type` | `rankmixer` | `rankmixer` | `rankmixer` |
| `user_ns_tokens` | `5` | `5` | `5` |
| `item_ns_tokens` | `2` | `2` | `2` |
| `num_queries` | `2` | `2` | `2` |
| `emb_skip_threshold` | `1000000` | `1000000` | `1000000` |
| `d_model` | — | `64` | `64` |
| `num_hyformer_blocks` | — | `2` | `2` |
| `num_heads` | — | `4` | `4` |

**一致性检查公式**（`rank_mixer_mode=full` 时生效）：
```
d_model % T == 0, 其中 T = num_queries * num_sequences + num_ns
num_ns = user_ns_tokens + (1 if user_dense>0 else 0)
       + item_ns_tokens + (1 if item_dense>0 else 0)
```
如果 `user_ns_tokens` 或 `num_queries` 在三个文件中不一致，eval 重建模型时 T 值不同，就会触发 `d_model % T != 0` 错误。

**修改任何训练参数后，必须同步更新 `eval/infer.py` 的 `_FALLBACK_MODEL_CFG`。**

## 六、推理流程（eval/infer.py）

```python
def main():
    # 1. 从环境变量读取路径
    model_dir = os.environ['MODEL_OUTPUT_PATH']   # ckpt 目录
    data_dir  = os.environ['EVAL_DATA_PATH']      # 测试数据
    result_dir = os.environ['EVAL_RESULT_PATH']   # 输出目录

    # 2. 加载模型（从 train_config.json + schema.json 重建）
    model = build_model(dataset, model_cfg)
    load_model_state_strict(model, ckpt_path)

    # 3. 推理
    for batch in test_loader:
        logits = model(batch)
        probs = sigmoid(logits)

    # 4. 输出 predictions.json
    {
        "predictions": {
            "用户ID字符串": 0.85,   # 转化概率
            ...
        }
    }
```

## 七、平台环境变量（训练）

| 环境变量 | 用途 |
|---|---|
| `TRAIN_DATA_PATH` | 训练数据目录（*.parquet + schema.json） |
| `TRAIN_CKPT_PATH` | 模型检查点保存目录 |
| `TRAIN_LOG_PATH` | 日志目录 |
| `TRAIN_TF_EVENTS_PATH` | 已不再作为运行依赖；平台主要查看 `train.log` |

## 八、平台环境变量（评估）

| 环境变量 | 用途 |
|---|---|
| `MODEL_OUTPUT_PATH` | 模型 ckpt 目录 |
| `EVAL_DATA_PATH` | 测试数据目录 |
| `EVAL_RESULT_PATH` | predictions.json 输出目录 |
| `EVAL_INFER_PATH` | 推理脚本目录 |

## 九、本地跑通步骤（缺失 schema.json 情况）

> 当前 demo 数据包缺少 `schema.json`，这是训练和推理的必需文件。

### 方案 A：补齐 schema.json（推荐）

需要从 parquet 列元数据分析生成：
- `user_int`: `[[fid, vocab_size, dim], ...]`
- `item_int`: `[[fid, vocab_size, dim], ...]`
- `user_dense`: `[[fid, dim], ...]`
- `seq`: `{domain: {prefix, ts_fid, features: [[fid, vocab_size], ...]}}`

### 方案 B：修改代码绕过 schema.json

在 `dataset.py` 中直接从 parquet 列名推断 schema（需改 `_load_schema` 和 `get_pcvr_data`）。

### 依赖安装

```bash
pip install torch pandas pyarrow numpy tqdm scikit-learn
```

### 本地训练命令

```bash
cd train
python train.py \
    --data_dir ../sample_data \
    --schema_path ../sample_data/schema.json \
    --ckpt_dir ./ckpt \
    --log_dir ./logs \
    --batch_size 64 \
    --num_epochs 10 \
    --device cpu
```

### 稀疏 Embedding 重置策略（MEDA 机制）

Baseline 采用快手 MEDA 论文的多 epoch 训练思想：

- **Embedding 层**（稀疏参数，Adagrad）：每个 epoch 结束时，高基数特征（vocab > threshold）的 Embedding 被重新随机初始化，防止同一 ID 被死记硬背。低基数特征（如性别、城市）保留 Adagrad 累积历史，正常收敛。
- **MLP/Transformer 层**（稠密参数，AdamW）：持续更新，不受 reset 影响。MLP 学习的是 embedding 间的相对关系，不依赖绝对位置。

> **注意**：`reinit_cardinality_threshold=0` 表示**所有正基数 Embedding**都会在触发轮次后重置。这不是“禁用 reinit”，而是全量 MEDA 消融；它可能增强正则，也可能因低基数稳定特征被重置而伤害收敛。禁用 reinit 应使用 `--reinit_sparse_after_epoch 999 --reinit_cardinality_threshold 999999999` 这类组合。

## 十、快速迭代建议

1. **数据侧**：先生成 schema.json 跑通 baseline，再研究数据分布和特征工程
2. **模型侧**：重点调 `d_model`, `num_hyformer_blocks`, `num_queries`, `seq_max_lens`
3. **训练侧**：BCE vs Focal Loss、学习率、早停 patience
4. **序列侧**：尝试 `seq_encoder_type=longer`（Top-K 压缩）处理超长序列
5. **评估侧**：确保 predictions.json 的键与测试集 user_id 完全一致

---

**文档生成时间**：2026-04-25 | **模型版本**：PCVRHyFormer Baseline

---

## 十一、架构级 Code Review 与技术迁移指南

本节按“推荐系统架构师读源码”的方式梳理当前 baseline，目标不是只知道每个文件做什么，而是理解它为什么这样设计、如何迁移、以及实验时哪些旋钮最容易混淆。

### 11.1 项目整体架构与数据流

**核心价值与定位**

PCVRHyFormer 解决的是典型的推荐转化预估问题：同时利用用户/物品非序列画像特征，以及多个行为域的长序列特征，预测点击后转化概率。它的设计重点不是单纯 MLP 交叉，而是把非序列特征转成 NS tokens，把每个序列域转成 sequence tokens，再用 query token 和 HyFormer block 做跨域交互。

该 baseline 当前最像一个“多行为域序列增强的 Deep CTR/CVR 模型”：

- 长序列建模：`seq_a/seq_b/seq_c/seq_d` 分域建模，支持 Transformer、SwiGLU、LongerEncoder。
- 多源特征融合：user/item int、dense、sequence、time bucket 同时进入模型。
- 高基数 ID 过拟合处理：`emb_skip_threshold` 控制是否建表，`reinit_*` 控制多 epoch 重置策略。
- 平台可复现：checkpoint 旁写出 `schema.json`、`train_config.json`、可选 `ns_groups.json`，eval 优先从 checkpoint sidecar 重建模型。

**高级数据流图**

```mermaid
graph TD
    A[Parquet + schema.json] --> B[PCVRParquetDataset]
    B --> C[DataLoader batch dict]
    C --> D[train.py build_feature_specs]
    D --> E[PCVRHyFormer]
    E --> F1[User/Item int Embedding]
    E --> F2[User/Item dense projection]
    E --> F3[Seq Embedding + Time Bucket]
    F1 --> G[NS Tokenizer]
    F2 --> G
    F3 --> H[Sequence Encoder]
    G --> I[MultiSeqQueryGenerator]
    H --> I
    I --> J[MultiSeqHyFormerBlock stack]
    J --> K[RankMixerBlock]
    K --> L[Output Projection + Classifier]
    L --> M[BCEWithLogits or Focal Loss]
    M --> N[AdamW dense optimizer]
    M --> O[Adagrad sparse optimizer]
    N --> P[Validation AUC/LogLoss + checkpoint]
    O --> P
```

**主入口与训练循环**

- 训练入口：`train/run.sh` 调用 `train/train.py`，平台参数可通过 `"$@"` 追加覆盖。
- 参数解析：`train/train.py::parse_args()`，其中环境变量 `TRAIN_DATA_PATH/TRAIN_CKPT_PATH/TRAIN_LOG_PATH` 会覆盖 CLI 路径参数。
- 数据构建：`train/dataset.py::get_pcvr_data()` 创建 train/valid 两个 `DataLoader`。
- 模型构建：`train/train.py::main()` 组装 `model_args`，实例化 `PCVRHyFormer`。
- 训练循环：`train/trainer.py::PCVRHyFormerRankingTrainer.train()`。
- 单步训练：`trainer._train_step()` 负责 forward、loss、backward、clip grad、dense/sparse optimizer step。
- 验证保存：`trainer.evaluate()` 计算 AUC/LogLoss，`_handle_validation_result()` 只在 new best 时保存 `model.pt` 和 sidecar 文件。

训练 loop 的关键设计是“双优化器”：

```python
sparse_optimizer = torch.optim.Adagrad(embedding_params, lr=sparse_lr)
dense_optimizer = torch.optim.AdamW(non_embedding_params, lr=lr)
```

为什么这样做：CTR/CVR 模型里稀疏 ID embedding 是参数主体，访问稀疏、频次长尾，Adagrad 对高频/低频 ID 的自适应累计更常见；Transformer/MLP 等 dense 参数则更适合 AdamW。

### 11.2 特征工程与 Embedding

**代码位置**

- `train/dataset.py::FeatureSchema`
- `train/dataset.py::PCVRParquetDataset._load_schema`
- `train/dataset.py::PCVRParquetDataset._make_batch`
- `train/train.py::build_feature_specs`
- `train/model.py::GroupNSTokenizer`
- `train/model.py::RankMixerNSTokenizer`
- `train/model.py::PCVRHyFormer._embed_seq_domain`

**Dense / Sparse / Sequence 的处理方式**

- Sparse int：schema 中每个 feature 记录 `(fid, offset, length)`，多值特征会被 padding 到固定长度。模型侧每个 fid 建一个 `nn.Embedding(vocab_size + 1, emb_dim, padding_idx=0)`，再 concat/project。
- Dense：user dense 被拼成一条连续 float 向量，经过 `user_dense_proj` 变成一个 token。当前 item dense 在 dataset 返回中是空张量，模型保留了兼容入口。
- Sequence：每个行为域是 `[B, C, L]`，C 是该域 side-info 特征数，L 是截断后的最大长度。每个序列特征各自 embedding，concat 后经过线性层投到 `d_model`。
- Time bucket：dataset 根据当前样本 `timestamp` 与行为时间戳差值做 bucket，模型侧用 `time_embedding` 加到 sequence token 上。

**特殊工程技巧**

- 预分配 numpy buffer，减少每 batch 的临时数组创建。
- 使用 row group 划分 train/valid，valid 默认取尾部 row groups。
- `clip_vocab=True` 时越界 ID 会被归零，避免 embedding index error。
- `torch.multiprocessing.set_sharing_strategy('file_system')` 避免多 worker 下 `/dev/shm` 不够。
- `emb_skip_threshold` 对超高基数特征不建 embedding，forward 时用零向量占位，省显存。
- `seq_id_threshold` 给序列 ID 特征额外 dropout，低基数 side-info 不额外 dropout。

**迁移建议**

如果接入自己的业务特征，最小改动路径是：

1. 生成兼容 `schema.json`，保持 user_int/item_int/user_dense/seq 的结构。
2. 保证训练和评估的 `train/dataset.py`、`eval/dataset.py` 逻辑一致。
3. 新增 sequence domain 时同步检查 `num_sequences`，因为 `T = num_queries * num_sequences + num_ns` 会影响 RankMixer 的 `d_model % T == 0` 约束。
4. 改 time bucket 边界时必须同步 train/eval 两份 `BUCKET_BOUNDARIES`，并确保 `NUM_TIME_BUCKETS` 与 checkpoint 中的模型结构一致。

### 11.3 核心算法模块：PCVRHyFormer 的 Secret Sauce

**模块定位**

- `MultiSeqQueryGenerator`：`train/model.py`
- `MultiSeqHyFormerBlock`：`train/model.py`
- `RankMixerBlock`：`train/model.py`
- `RankMixerNSTokenizer`：`train/model.py`

**算法思想**

PCVRHyFormer 的核心思路是：不要把所有特征粗暴 flatten 后送进 MLP，而是让非序列画像先形成 NS tokens，序列行为形成 sequence tokens，再为每个序列域生成 query tokens。query tokens 作为“用户当前意图探针”，反复从序列和非序列上下文里吸收信息，最后输出到分类器。

关键 shape：

- NS tokens: `[B, num_ns, D]`
- 每个序列域 tokens: `[B, L, D]`
- Query tokens: 每个域 `[B, num_queries, D]`
- HyFormer 输出拼接: `[B, num_sequences * num_queries * D]`

**为什么用 token 化而不是直接拼接 MLP**

- 直接拼接会把长序列压成一个静态向量，容易损失行为顺序和域间差异。
- token 化后可以用 attention 显式建模“哪个行为域、哪个时间段、哪个非序列画像”对当前预测更重要。
- RankMixer 对 token 维度做交互，比单纯 feature-wise MLP 更贴近“多个意图 token 排名融合”的问题。

**RankMixer 约束**

`rank_mixer_mode=full` 时，`RankMixerBlock` 会沿 token 维做混合，因此要求：

```text
d_model % T == 0
T = num_queries * num_sequences + num_ns
```

当前 RankMixer 配置：

```text
num_sequences = 4
num_queries = 2
user_ns_tokens = 5
item_ns_tokens = 2
user_dense token = 1
item_dense token = 0 或 1（取决于 schema）
当前日志实际 T=16，d_model=64，64 % 16 == 0
```

迁移或调参时，改 `num_queries/user_ns_tokens/item_ns_tokens/d_model` 必须先算这个约束。否则训练端或 eval 重建时会直接失败。

**即插即用迁移方式**

比较适合迁移的独立模块：

- `RankMixerBlock`：输入 `[B, T, D]`，输出 `[B, T, D]`。适合接在任何 token-based 推荐模型后面。
- `MultiSeqQueryGenerator`：需要 NS tokens 和多个 sequence tokens，适合多行为域模型。
- `RankMixerNSTokenizer`：适合大量非序列 sparse 特征，希望压缩成固定 token 数的场景。

迁移到 Wide&Deep / DeepFM 时，最小可行方式是先迁移 `RankMixerNSTokenizer + RankMixerBlock`：

1. 把原 sparse embedding concat 后切成固定数量 token。
2. 用 RankMixer 做 token mixing。
3. flatten 后接原来的 DNN tower。

这样不需要一开始就迁移完整 HyFormer block，风险更低。

**迁移坑**

- token 数变化会影响 `d_model % T`。
- tokenizer 依赖 `feature_specs=(vocab_size, offset, length)`，不能直接吃任意 dict 特征。
- sequence 模块要求 batch 中包含 `_seq_domains`、`{domain}`、`{domain}_len`、可选 `{domain}_time_bucket`。
- eval 端必须同步 `eval/model.py`，否则 checkpoint 结构加载失败。

### 11.4 训练策略与 Loss

**样本构建与采样**

当前 baseline 没有显式负采样器。样本来自 parquet 原始数据：

- `label_type == 2` 映射为正样本。
- 其他 label type 映射为负样本。
- train/valid 按 row group 切分，valid 取尾部比例。

这意味着模型优化目标强依赖平台提供的数据分布。如果业务里曝光未点击、点击未转化、转化后多目标的定义不同，需要优先改 dataset 的 label 构建，而不是先改模型。

**Loss 设计**

- 默认：`BCEWithLogitsLoss`。
- 可选：`sigmoid_focal_loss`，通过 `--loss_type focal --focal_alpha ... --focal_gamma ...` 开启。
- 当前不是多任务模型，`action_num=1` 是单 logit 二分类。

如果业务要同时优化点击、转化、时长，可迁移为多任务：

1. `action_num` 改为多输出，或增加多个 prediction head。
2. dataset 返回多个 label。
3. trainer 中按任务计算 loss 并加权。
4. eval/infer 同步输出目标字段，避免线上线下目标不一致。

**Sparse reinit 语义澄清**

这两个参数经常被误解：

```bash
--reinit_sparse_after_epoch N
--reinit_cardinality_threshold K
```

真实语义是：当 `epoch >= N` 时，每个 epoch 结束后，重置所有 `vocab_size > K` 的 embedding，并重建 Adagrad optimizer。

- `N=0, K=0`：全量重置所有正基数 embedding。它是激进 MEDA 消融，不是稳定续训。
- `N=2, K=100000`：只重置极高基数 embedding。它更像“破坏性正则化”。
- `N=999, K=999999999`：基本禁用 reinit。它允许 embedding 跨 epoch 累积学习，但在本项目已有实验中可能导致更强 one-epoch 过拟合。

因此，`999/999999999` 不应被理解为“解决 one epoch 效应”。它只适合两个场景：

- 跑 `num_epochs=1` 的单轮官方 eval，不需要 reinit。
- 做“禁用 reinit”消融，确认过拟合到底有多严重。

对于长跑，当前更值得验证的是 `N=0,K=0` 或温和正则组合，而不是把禁用 reinit 当主方案。

### 11.5 当前两卡实验建议

已知约束：

- 1 epoch 约 1 小时。
- 晚上提交实验。
- 有两张卡。
- 经验上仅调参可能达到较好分数。
- 验证集与测试集关系不强，valid AUC 更适合诊断训练是否崩，而不是最终排名代理。

推荐分工：

**卡 1：机制验证长跑**

跑当前 `train/run.sh` 的全量 reinit 消融：

```bash
--num_epochs 20
--patience 15
--batch_size 128
--seq_max_lens seq_a:128,seq_b:128,seq_c:256,seq_d:256
--sparse_lr 0.05
--dropout_rate 0.01
--reinit_sparse_after_epoch 0
--reinit_cardinality_threshold 0
--amp
--amp_dtype bfloat16
```

观察重点：

- 平台日志是否打印 `reinit_cardinality_threshold=0`。
- reinit 日志是否为 `vocab>0`，而不是 `vocab>100000`。
- epoch2/3 是否出现良性回升，任意后续 epoch 是否超过 epoch1。
- LogLoss、prob_std、logit_std 是否比禁用 reinit 更稳定。

如果第一步 forward 就 OOM，优先级如下：

1. 确认日志里 `AMP config: enabled=True, dtype=bfloat16`。
2. 将 `batch_size` 从 128 降到 64。
3. 再把 `seq_max_lens` 降到 `seq_a:64,seq_b:64,seq_c:128,seq_d:128`。
4. 最后再考虑降低 `d_model` 或 `num_hyformer_blocks`，因为这会改变模型结构和可比性。

**卡 2：SwiGLU 序列编码器结构消融**

2026-04-29 已将第二张卡用于验证 `seq_encoder_type=swiglu`。该实验保留 full reinit、短序列和 bf16 AMP，只把序列编码器从 Transformer 换成 SwiGLU：

```bash
--num_epochs 20
--patience 10
--batch_size 128
--seq_max_lens seq_a:128,seq_b:128,seq_c:256,seq_d:256
--seq_encoder_type swiglu
--sparse_lr 0.05
--dropout_rate 0.01
--reinit_sparse_after_epoch 0
--reinit_cardinality_threshold 0
--amp
--amp_dtype bfloat16
```

当前已观测到 epoch6 valid AUC 达到 `0.861175`，超过此前 `0.8571` 左右的 one-epoch 最优点；one-epoch 现象在该配置下暂时消失。下一步优先等待该实验的 best checkpoint 官方 eval，而不是再复刻 `reinit_after=2, threshold=100000`。

`--torch_compile` 建议作为后续速度消融再开。原因是 compile 首轮有编译开销，云平台环境未知时可能失败或收益不稳定；`--amp --amp_dtype bfloat16` 更适合作为第一优先级速度开关。

### 11.6 当前实验进展（2026-04-29）

| 实验 | 关键配置 | valid 结果 | 官方 eval | 结论 |
|---|---|---:|---:|---|
| Full reinit Transformer OOM-safe | `transformer`, `batch=128`, `seq=128/128/256/256`, `bf16`, `reinit_after=0`, `threshold=0` | 待补日志 | 0.804 | 较旧 baseline eval 0.797713 有提升，说明 OOM-safe 配置和 full reinit 有正收益 |
| Full reinit SwiGLU OOM-safe | `swiglu`, 其他同上，`patience=10` | 当前 peak `0.861175@epoch6` | 待评估 | 序列 self-attention 不是唯一有效路径；轻量序列编码器可能更稳、更省显存 |

Transformer full reinit 关键 valid 曲线：

```text
epoch1 valid AUC=0.855688, LogLoss=0.228127
epoch2 valid AUC=0.857923, LogLoss=0.230407
epoch3 valid AUC=0.858478, LogLoss=0.226766
epoch4 valid AUC=0.860081, LogLoss=0.227152
epoch5 valid AUC=0.860202, LogLoss=0.224951
epoch7 valid AUC=0.860406, LogLoss=0.225311
official eval AUC=0.804
```

SwiGLU 实验关键日志：

```text
epoch1 valid AUC=0.856409, LogLoss=0.228545
epoch2 valid AUC=0.858486, LogLoss=0.228177
epoch3 valid AUC=0.859721, LogLoss=0.225764
epoch4 valid AUC=0.860341, LogLoss=0.225996
epoch5 valid AUC=0.859695, LogLoss=0.225844
epoch6 valid AUC=0.861175, LogLoss=0.225692
epoch7 valid AUC=0.860802, LogLoss=0.227167
epoch8 valid AUC=0.859335, LogLoss=0.226809
```

解读：

- Transformer full reinit 的 best valid 出现在 epoch7，SwiGLU full reinit 当前 best 出现在 epoch6；当前阶段不应再按“只训 1 epoch”作为默认策略。
- `swiglu + full reinit` 把最佳 valid 从 one-epoch 的 `0.8571` 推到 `0.861175`。
- reinit 日志显示 `Re-initialized 97 high-cardinality Embeddings (vocab>0), kept 1`，说明 full reinit 参数已生效。
- `prob_mean` 在 `0.0836~0.1012` 波动，仍需关注校准；官方 eval 比 valid 更关键。
- 卡二优先等待 early stopping 和官方 eval，不急于再开新的结构实验。

### 11.7 项目亮点、局限与迁移路线图

**亮点**

- token-based 架构清晰，适合融合多行为域序列和非序列画像。
- train/eval 通过 sidecar 文件保持较强可复现性。
- 稀疏/稠密参数分优化器，符合推荐模型工程实践。
- 日志中已有 AUC、LogLoss、prob/logit 分布、grad_norm，可诊断过拟合和校准漂移。
- AMP 和 `torch.compile` 已做成 opt-in，不改变默认行为。

**局限**

- valid split 与官方 test 可能分布不一致，valid AUC 不能单独作为选模依据。
- 当前 label 是单任务二分类，无法直接表达点击、转化、时长等多目标。
- 时间特征只有 time-delta bucket embedding，尚未做更细的 session/recency/cross-domain 时间工程。
- `train/model.py` 与 `eval/model.py` 是复制关系，任何模型改动都必须双端同步。
- 全量 reinit 对低基数稳定特征也会重置，可能过度破坏收敛。

**迁移路线图**

第一步：最小可行验证

- 当前 full reinit 阶段不再默认只训 1 epoch；优先做 6-8 epoch 短训并提交 best checkpoint 官方 eval。
- 优先搜索 `seq_encoder_type/sparse_lr/dropout_rate/seq_max_lens/loss_type`。
- 每次只改一个主要变量，记录官方 eval、epoch1 valid、LogLoss、prob_mean。

第二步：核心模块迁移

- 从 `RankMixerBlock` 或 `RankMixerNSTokenizer` 开始迁移到简单 DNN tower。
- 保留现有 sparse embedding 表和 DNN，只在 embedding concat 后插入 token mixing。
- 对比同等参数量下的官方 eval，确认收益不是来自模型容量增加。

第三步：深度集成

- 再引入 `MultiSeqQueryGenerator + MultiSeqHyFormerBlock`。
- 将不同业务行为域拆成独立 sequence domain。
- 加入多任务 head，把 CVR、CTR、时长或价值目标拆开优化。

**三类高风险坑**

1. 训练/评估 schema 或模型参数不一致：最常见表现是 shape mismatch、embedding index error、`d_model % T` 报错。
2. reinit 语义误用：`threshold=0` 是全量重置，`999/999999999` 是禁用，不要混淆。
3. 线上线下分布不一致：valid AUC 下降不一定代表官方 eval 下降，反之亦然；必须建立官方 eval 反馈表。

### 11.8 结构分析下一步（2026-04-29）

当前最强官方 eval 为 `swiglu + full reinit` 的 `0.806956`，说明方向有效，但不应只局限于 `sparse_lr/dropout`。

一个关键发现：当前实验传了 `--ns_groups_json ""`，所以没有使用 `train/ns_groups.json` 的语义分组；`rankmixer` 实际上把 46 个 user int fid 按 schema 顺序拼成长向量后均分成 5 个 token。由于 `46*64/5` 不是整数个 feature embedding，user token 边界会切进某些 fid embedding 中间。item 侧 `14*64/2` 则刚好每 token 7 个 fid。

下一轮高信息增益实验：

```bash
--seq_encoder_type swiglu
--ns_tokenizer_type group
--ns_groups_json "${SCRIPT_DIR}/ns_groups.json"
--num_queries 1
--d_model 64
--num_heads 4
--batch_size 128
--seq_max_lens "seq_a:128,seq_b:128,seq_c:256,seq_d:256"
--reinit_sparse_after_epoch 0
--reinit_cardinality_threshold 0
--sparse_lr 0.05
--dropout_rate 0.01
--amp
--amp_dtype bfloat16
```

该实验将 `T = 1*4 + 12 = 16`，仍满足 `d_model=64` 的 RankMixer full 约束。它直接检验“语义 NS token”是否优于当前 rankmixer 均分 chunk。

已新增 EDA 脚本：

```bash
python research/code/inspect_pcvr_structure.py --parquet sample_data/demo_1000.parquet
```

如果有平台 `schema.json`，可加 `--schema /path/to/schema.json --ns-groups train/ns_groups.json`，脚本会输出 skipped fids 和 RankMixer token chunk 细节。

### 11.9 今晚两卡实验执行卡片（2026-04-29）

当前目标是提分，不再复刻 `reinit_after=2, threshold=100000`。今晚优先验证两个高信息变量：放宽 `emb_skip_threshold` 恢复一部分高基数序列 ID、以及语义化 NS token。

**卡 1：适度放宽高基数序列 Embedding**

`emb_skip_threshold=0` 已验证不可行：它表示“不跳过任何 embedding”，会把 sparse params 从约 `2.37e8` 膨胀到约 `1.03e10`，Adagrad 初始化同尺寸 `sum` state 时直接 OOM。因此不能再用 0。卡 1 改为适度放宽阈值，目标是恢复一部分被 `1000000` 跳过的高基数序列 ID，而不是全量恢复所有超大 vocab。

```bash
--seq_encoder_type swiglu
--emb_skip_threshold 5000000
--ns_tokenizer_type rankmixer
--user_ns_tokens 5
--item_ns_tokens 2
--num_queries 2
--d_model 64
--num_heads 4
--batch_size 128
--seq_max_lens "seq_a:128,seq_b:128,seq_c:256,seq_d:256"
--num_epochs 8
--patience 4
--sparse_lr 0.05
--dropout_rate 0.01
--reinit_sparse_after_epoch 0
--reinit_cardinality_threshold 0
--amp
--amp_dtype bfloat16
```

如果仍在 optimizer 初始化阶段 OOM，说明 500 万阈值仍过高，改为：

```bash
--emb_skip_threshold 2000000
```

如果进入 forward/backward 后 OOM，再优先只把 `--batch_size 128` 改成 `--batch_size 64`，其他不动。

**卡 2：语义 NS token 分组**

目的：验证 `train/ns_groups.json` 的 7 个 user groups + 4 个 item groups 是否优于当前 `rankmixer` 均分 chunk。为保持 `d_model=64` 合法，需要把 `num_queries` 调为 1。

```bash
--seq_encoder_type swiglu
--ns_tokenizer_type group
--ns_groups_json "${SCRIPT_DIR}/ns_groups.json"
--num_queries 1
--d_model 64
--num_heads 4
--emb_skip_threshold 1000000
--batch_size 128
--seq_max_lens "seq_a:128,seq_b:128,seq_c:256,seq_d:256"
--num_epochs 8
--patience 4
--sparse_lr 0.05
--dropout_rate 0.01
--reinit_sparse_after_epoch 0
--reinit_cardinality_threshold 0
--amp
--amp_dtype bfloat16
```

该配置中 `num_ns=7 user groups + 1 user dense + 4 item groups = 12`，`T = 1*4 + 12 = 16`，`64 % 16 == 0`。

**infer 对应关系**

这两组实验都不需要改 `eval/infer.py` 的代码。原因是 `trainer.py` 保存 checkpoint 时会写 `train_config.json`，`eval/infer.py` 会优先从 checkpoint 目录读取真实训练配置，包括：

```text
seq_encoder_type
ns_tokenizer_type
ns_groups_json
num_queries
emb_skip_threshold
seq_max_lens
batch_size
```

但提交官方 eval 前必须确认 checkpoint 目录包含：

```text
model.pt
train_config.json
schema.json
```

对于卡 2 的 group tokenizer，还要确认 checkpoint 目录包含：

```text
ns_groups.json
```

如果缺 `train_config.json`，`eval/infer.py` 会走 `_FALLBACK_MODEL_CFG`，它只能匹配默认 rankmixer 配置，无法同时匹配这两组实验，容易 shape mismatch。

**结果记录**

每个实验至少记录：

```text
best epoch
best valid AUC / LogLoss
official eval AUC
是否 OOM
GPU MEM / DATA / CPU / GPU 利用率
是否出现 train_config/schema/ns_groups sidecar
```
