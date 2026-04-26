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
| `--batch_size` | 256 | 批量大小 |
| `--lr` | 1e-4 | 稠密参数学习率 |
| `--sparse_lr` | 0.05 | 稀疏 Embedding 学习率 |
| `--loss_type` | `bce` | BCE / Focal Loss |
| `--num_epochs` | 10 | 最大训练轮数（早停会提前终止） |
| `--patience` | 3 | 早停容忍轮数（验证 AUC 不提升） |
| `--reinit_sparse_after_epoch` | 2 | 从第 N 轮开始每轮重置高基数 Embedding |
| `--reinit_cardinality_threshold` | 100000 | 仅 vocab_size > 此值的 Embedding 被重置 |
| `--emb_skip_threshold` | 1000000 | 超过此 vocab_size 的特征不建 Embedding（省显存） |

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
| `TRAIN_TF_EVENTS_PATH` | TensorBoard 事件目录 |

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

> **注意**：`reinit_cardinality_threshold` 若设为 `0`，会导致**所有 Embedding**（包括低基数）每轮重置，Adagrad 累积历史全丢，模型性能大幅受损。默认已调整为 `100000`。

## 十、快速迭代建议

1. **数据侧**：先生成 schema.json 跑通 baseline，再研究数据分布和特征工程
2. **模型侧**：重点调 `d_model`, `num_hyformer_blocks`, `num_queries`, `seq_max_lens`
3. **训练侧**：BCE vs Focal Loss、学习率、早停 patience
4. **序列侧**：尝试 `seq_encoder_type=longer`（Top-K 压缩）处理超长序列
5. **评估侧**：确保 predictions.json 的键与测试集 user_id 完全一致

---

**文档生成时间**：2026-04-25 | **模型版本**：PCVRHyFormer Baseline
