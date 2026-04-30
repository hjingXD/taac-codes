# 外部 TAAC2026 代码仓库参考笔记

> 目的：记录公开仓库中与当前 PCVRHyFormer baseline 相关的思路，用于后续实验设计、数据分析和工程优化。当前笔记基于仓库 README / pyproject 可见内容，不等价于完整代码审查。

## 1. 当前本地 baseline 观察

### 训练日志确认

新任务日志显示当前训练配置已经正确生效：

| 项 | 当前值 | 说明 |
|---|---:|---|
| `num_epochs` | 10 | 最大训练轮数 |
| `patience` | 3 | AUC 连续 3 次不提升则早停 |
| `num_queries` | 2 | 每个序列域生成 2 个 query token |
| `user_ns_tokens` | 5 | user NS token 数 |
| `item_ns_tokens` | 2 | item NS token 数 |
| `emb_skip_threshold` | 1000000 | 超高基数特征不建 embedding |
| `reinit_sparse_after_epoch` | 2 | 第 2 轮后开始 sparse reinit |
| `reinit_cardinality_threshold` | 100000 | vocab > 100000 的 embedding 才重置 |

模型结构日志：

```text
PCVRHyFormer model created: num_ns=8, T=16, d_model=64, rank_mixer_mode=full
Total parameters: 239,931,649
Sparse params: 98 tensors, 237,435,776 parameters (Adagrad lr=0.05)
Dense params: 380 tensors, 2,495,873 parameters (AdamW lr=0.0001)
```

关键理解：

- **Sparse Embedding 是参数主体**：约 237M / 240M，优化重点不能只看 Transformer/MLP。
- **`T=16` 满足 `64 % 16 == 0`**：当前 rank mixer full mode 结构合法。
- **`emb_skip_threshold=1000000` 已生效**：日志显示 `seq_b skipped 1/13`、`seq_c skipped 3/11`，说明若 vocab 超过 100 万，会用零向量替代 embedding，节省显存。
- **后续需要关注 reinit 日志**：理想情况应出现 `Re-initialized X high-cardinality Embeddings (vocab>100000), kept Y`，其中 `kept` 应明显大于旧配置的 `1`。

## 2. 仓库一：Puiching-Memory/TAAC_2026

地址：https://github.com/Puiching-Memory/TAAC_2026

### 项目定位

该仓库更像一个规范化的实验工作区，而不是单个 notebook/baseline：

- 使用 `src/taac2026` 包结构。
- 提供 CLI：`taac-train`、`taac-evaluate`、`taac-search`、`taac-package-train`、`taac-dataset-eda` 等。
- 使用 `uv` 管理环境，并区分 CPU / CUDA profile。
- 引入 `optuna` 做搜索，`pytest/hypothesis` 做测试，`rich/loguru` 做工程化输出。

### 数据理解

README 对字段结构的描述很清楚：

| 类别 | 字段理解 |
|---|---|
| ID/Label | `user_id`, `item_id`, `label_type`, `label_time`, `timestamp` |
| User dense | `user_dense_feats_{61,87}` 是用户 embedding 特征；`user_dense_feats_{62-66,89-91}` 与对应 user int 数组对齐 |
| Item int | 大部分是标量，`item_int_feats_11` 是数组 |
| 序列域 | `domain_a_seq_{38-46}`、`domain_b_seq_{67-79,88}`、`domain_c_seq_{27-37,47}`、`domain_d_seq_{17-26}` |

对我们的启发：

- 当前 PCVRHyFormer 把 user/item dense 投影成 token，但还没有充分利用 **dense 与 int array 对齐** 这一点。
- 可以专门做一次 EDA：统计每个 list 特征长度分布、空值比例、vocab size、与 label 的关系。
- `user_dense_feats_{62-66,89-91}` 可能不是普通 dense，而是与对应离散 id 绑定的数值侧信息，后续可考虑在 tokenizer 内按元素融合。

### 工程启发

该仓库的工程化方向值得参考：

- 用配置文件定义 experiment，而不是分散在 `run.sh`、`train.py`、`infer.py`。
- 打包训练包用于平台上传，减少漏文件和跨文件参数不一致。
- 提供 EDA CLI 和搜索 CLI，适合后续系统化调参。

短期可借鉴点：

1. 建一个小型参数快照机制：训练启动时把最终 `args` 写入 ckpt 与 log。
2. 增加 EDA 脚本，输出 vocab/缺失率/序列长度/label 分布。
3. 增加配置一致性检查，避免 `train.py` 与 `eval/infer.py` fallback 漂移。

## 3. 仓库二：hojiahao/TAAC2026

地址：https://github.com/hojiahao/TAAC2026

### 项目定位

该仓库提出了一个更激进的 UniRec 架构设想：把序列建模和特征交互统一到一个同构可堆叠 backbone 中。

README 提到融合方向：

| 来源 | 思想 |
|---|---|
| OneTrans | 统一分词，S-token 共享参数、NS-token 独立参数 |
| InterFormer | backbone 前显式 feature cross |
| HSTU 2.0 | SiLU gated attention、semi-local attention、attention truncation、MoT |
| DIN | target-aware interest extraction |
| Kimi | block attention residuals |
| 本项目 | hybrid attention mask |

### 模型设计启发

该仓库给出的分阶段结构：

1. **统一分词**：每个非序列字段成 token，序列每步 concat 后投影成 token。
2. **骨干前预处理**：NS token self-attention、target-aware interest、target fusion、MoT。
3. **统一序列组装**：NS token + 多域序列 token + target/interest/mot token。
4. **统一 backbone**：hybrid attention mask，让 NS 全双向、序列局部/半局部、target 全可见。
5. **预测头**：target token 输出接 MLP。

对当前 PCVRHyFormer 的启发：

- 当前模型已经有 query generator + HyFormer block，但 target item 的显式查询能力还可以增强。
- 可以考虑加入轻量版 DIN：用 item 表征作为 query，对四个行为序列做 target-aware pooling。
- 可以考虑 NS-token 之间先做一层 self-attention 或 feature cross，再进入 HyFormer。
- 对长序列可尝试更激进的截断/半局部 attention，而不是固定 `seq_c/seq_d=512` 全量 Transformer。

### 损失函数启发

该仓库提出 `CombinedAUCLoss = WeightedBCE + PairwiseBPR`。

对当前 baseline 的启发：

- 现在只有 BCE / Focal。AUC 是排序指标，BCE 不直接优化排序。
- 后续可做小实验：
  - BCE baseline
  - Focal loss
  - BCE + sampled pairwise ranking loss
- 注意 pairwise loss 会增加 batch 内正负样本构造成本，先做轻量版本即可。

### 工程优化启发

README 中列出的优化方向：

| 方向 | 可借鉴点 |
|---|---|
| BF16 混合精度 | 当前训练看起来还未启用 AMP，可优先尝试 BF16 autocast |
| Gradient Checkpointing | 如果加深模型或增大序列长度，可以节省激活显存 |
| torch.compile | 可能提升推理/训练速度，但平台兼容性需验证 |
| Warmup + Cosine LR | 当前 AdamW lr 固定，可尝试 warmup/cosine |
| persistent_workers + prefetch | 当前 DataLoader 可进一步优化 worker 生命周期 |
| GPU 端累积评估 | 当前 evaluate 最后拼 CPU tensor，可考虑减少同步 |
| Attention truncation | 深层只处理最近 token，降低长序列成本 |

## 4. 与当前 baseline 的差距地图

| 维度 | 当前 PCVRHyFormer | 外部仓库启发 | 优先级 |
|---|---|---|---|
| 配置管理 | `run.sh` + argparse + infer fallback | experiment config / packaging | 高 |
| 数据分析 | 依赖 schema，缺独立 EDA | EDA CLI、字段结构分析 | 高 |
| NS tokenization | RankMixer 压缩为 5+2 token | per-field token / feature cross | 中 |
| 序列建模 | 4 域 Transformer，固定截断 | target-aware pooling、semi-local、truncation | 中 |
| Loss | BCE/Focal | WeightedBCE + PairwiseBPR | 中 |
| Optimizer | Embedding Adagrad + Dense AdamW | 混合优化器、warmup/cosine | 中 |
| 显存/速度 | 无 AMP/compile/checkpoint | BF16、compile、checkpoint | 中 |
| 平台可靠性 | best_model sidecar 曾出问题 | package-train/输出检查 | 高 |

## 5. 建议的下一批实验

### 实验 A：确认当前修正版 baseline

目标：验证配置修复是否带来更稳定的训练/评估链路。

关注日志：

- `Epoch N Validation | AUC, LogLoss`
- `earlyStopping counter`
- `Re-initialized X high-cardinality Embeddings (vocab>100000), kept Y`
- best_model 目录大小是否大于 0，是否包含 `model.pt`, `train_config.json`, `schema.json`

### 实验 B：Embedding reinit 消融

| 实验 | 参数 |
|---|---|
| 当前 | `reinit_after=2`, `threshold=100000` |
| 关闭 reinit | `reinit_after=999`, `threshold=999999999` |
| 更激进 MEDA | `reinit_after=1`, `threshold=0` 或低阈值 |

目的：确认 one-epoch / MEDA 机制在该数据上的真实收益。

### 实验 C：序列长度消融

| 实验 | `seq_max_lens` |
|---|---|
| 当前 | `seq_a:256,seq_b:256,seq_c:512,seq_d:512` |
| 省算力 | `seq_a:128,seq_b:128,seq_c:256,seq_d:256` |
| 更长行为 | `seq_a:256,seq_b:256,seq_c:768,seq_d:768`（若显存允许） |

目的：判断长序列是否贡献主要 AUC，还是只增加训练时间。

### 实验 D：Loss 消融

| 实验 | 参数 |
|---|---|
| BCE | `--loss_type bce` |
| Focal | `--loss_type focal --focal_alpha 0.1 --focal_gamma 2.0` |
| Pairwise 混合 | 需新增 sampled pairwise loss |

## 6. 数据分析待办

建议后续新增 `research/code/eda_plan.md` 或脚本，至少输出：

1. `label_type` 正负样本比例。
2. 每个 int/list 特征的 vocab size、缺失率、top value 占比。
3. 每个序列域长度分布：P50/P90/P99/max。
4. 序列最近行为时间间隔分布。
5. `user_id`、`item_id` 重复率和长尾程度。
6. 被 `emb_skip_threshold` 跳过的字段列表。
7. `reinit_cardinality_threshold=100000` 下会被重置的字段列表。

## 7. 结论

短期不要急着大改模型。当前最重要的是：

1. 跑通修正版 baseline，并拿到首个有效平台 eval 分数。
2. 用 EDA 找到 vocab、序列长度、正负样本比例、跳过/重置字段的真实分布。
3. 做 reinit、seq length、loss 三组低成本消融。
4. 再考虑引入 target-aware pooling、NS feature cross、BF16/warmup/cosine 等结构或训练优化。

## 8. 实验 A/B 复盘与单实验推荐（2026-04-27）

### 实验 A 结果

实验 A 已经完成训练和平台 eval：

| 指标 | 结果 |
|---|---:|
| 最佳验证 AUC | 0.8571 |
| 最佳 epoch | 1 |
| 后续验证 AUC | 0.8289 / 0.8541 / 0.8509 |
| 平台 eval AUC | 0.797713 |
| 实际训练 | 4 epoch 后 early stopping |

关键现象：

- 验证集在第 1 个 epoch 达到最佳，后续没有超过第 1 轮。
- 验证 AUC 从 0.8571 到 0.8289 的跌幅较大，说明训练存在明显震荡或泛化退化。
- 平台 eval AUC 与验证 AUC 存在较大 gap，说明下一步目标不只是提高 valid AUC，而是降低过拟合并提升测试泛化。

### 实验 B 结果

实验 B 只调整：

```bash
--sparse_lr 0.01 --dropout_rate 0.1 --patience 5
```

其他结构和 selective reinit 策略保持不变。

| 指标 | 结果 |
|---|---:|
| 平台 eval AUC | 约 0.791 |
| epoch1 valid AUC / LogLoss | 0.854510 / 0.228862 |
| epoch2 valid AUC / LogLoss | 0.826170 / 0.259480 |
| epoch3 valid AUC / LogLoss | 0.852282 / 0.232249 |
| epoch4 valid AUC / LogLoss | 0.850219 / 0.236205 |
| epoch5 valid AUC / LogLoss | 0.846593 / 0.235312 |

关键现象：

- 平台 eval 从实验 A 的约 `0.797713` 降到约 `0.791`。
- epoch1 valid AUC 也从实验 A 的 `0.8571` 降到 `0.8545`，说明更低 `sparse_lr` 与更高 `dropout_rate` 可能削弱了有效 embedding 信号。
- epoch2 仍然暴跌到 `0.8262`，说明问题不是简单由 sparse lr 太大或 dropout 太小造成。
- 每次 selective reinit 后日志均显示 `restored optimizer state for 0 low-cardinality params`，这比普通超参数问题更可疑。

### 对之前代码改动的判断

之前提交中同步 `train.py`、`run.sh`、`eval/infer.py` 的模型配置是必要且合理的：

- `num_queries=2`、`user_ns_tokens=5`、`item_ns_tokens=2` 使 `T=16`，满足 `d_model=64` 下 `64 % 16 == 0`。
- `emb_skip_threshold=1000000` 避免超高基数序列特征直接创建巨大 embedding，节省显存并降低极端 ID 记忆风险。
- `reinit_cardinality_threshold=100000` 修复了旧默认 `threshold=0` 导致几乎所有 embedding 被重置的问题。
- `trainer.py` 中重建 Adagrad 后只恢复未重置 embedding 的 optimizer state，符合 selective reinit 的设计：被重置的高基数 embedding 冷启动，低基数 embedding 保留 Adagrad 历史；但实验 B 暴露出 state restore 可能没有真正生效，需要优先修复或确认。
- checkpoint sidecar 可靠性修复有助于 eval 端优先从 `train_config.json` 和 `schema.json` 重建模型，减少 fallback 配置不一致风险。

这些改动主要解决的是“配置正确性”和“训练机制不明显错误”的问题。实验 A/B 的结果说明，下一步不应继续盲目调 `sparse_lr` / `dropout_rate`，而应优先验证 selective reinit 与 Adagrad state restore 是否按预期工作。

### 如果一次只能开一个实验

如果已经修复 `trainer.py` 的 Adagrad state restore 逻辑，推荐回到实验 A 原参数：

```bash
--sparse_lr 0.05 --dropout_rate 0.01 --patience 3
```

保持其他关键结构不变：

| 参数 | 保持值 |
|---|---:|
| `num_queries` | 2 |
| `user_ns_tokens` | 5 |
| `item_ns_tokens` | 2 |
| `d_model` | 64 |
| `num_hyformer_blocks` | 2 |
| `num_heads` | 4 |
| `emb_skip_threshold` | 1000000 |
| `reinit_sparse_after_epoch` | 2 |
| `reinit_cardinality_threshold` | 100000 |
| `loss_type` | bce |

选择这组的理由：

1. **最干净验证**：只修复 optimizer state restore，不同时引入新的超参数变化。
2. **保留 selective reinit 假设**：继续让高基数 embedding 冷启动，同时让低基数 embedding 保留 Adagrad 历史。
3. **直接验证关键日志**：`old_state candidates` 和 `restored optimizer state` 应明显大于 0，而不是继续为 0。
4. **对照实验 A**：结构、数据、参数回到已知 baseline，便于判断修复是否改善 valid/eval。

预期判断标准：

| 现象 | 结论 |
|---|---|
| `restored` 仍为 0 | state restore 仍未生效，继续查 optimizer state key 或参数匹配 |
| `restored` 明显大于 0，epoch2 不再大幅跌破 epoch1 | reinit 后丢失低基数 Adagrad 历史是关键问题之一 |
| `restored` 明显大于 0，但 valid/eval 仍差 | selective reinit 本身可能不适合当前数据，需要做 reinit 消融 |
| valid 接近或超过 0.8571，且平台 eval 高于 0.797713 | 修复方向有效，可再考虑小幅调参 |

如果暂时不能改代码，只能通过平台 `script_args` 做一次参数实验，则推荐关闭 reinit 做消融：

```bash
--reinit_sparse_after_epoch 999 --reinit_cardinality_threshold 999999999 --sparse_lr 0.05 --dropout_rate 0.01 --patience 5
```

## 2026-04-29 实验进展更新

### Full reinit Transformer OOM-safe

为解决云平台第一步 forward OOM，将配置调整为：

```bash
--batch_size 128
--seq_max_lens seq_a:128,seq_b:128,seq_c:256,seq_d:256
--amp
--amp_dtype bfloat16
--reinit_sparse_after_epoch 0
--reinit_cardinality_threshold 0
```

该配置官方 eval AUC 已达到 `0.804`，高于旧实验 A 的 `0.797713`。这说明 full reinit + OOM-safe 配置不是单纯降配，至少在官方 eval 上带来了正收益。

补充 valid 曲线：

| Epoch | Valid AUC | Valid LogLoss |
|---|---:|---:|
| 1 | 0.855688 | 0.228127 |
| 2 | 0.857923 | 0.230407 |
| 3 | 0.858478 | 0.226766 |
| 4 | 0.860081 | 0.227152 |
| 5 | 0.860202 | 0.224951 |
| 7 | 0.860406 | 0.225311 |

Best valid 在 epoch7，而不是 epoch1。结合官方 eval `0.804`，当前阶段应从 one-epoch 思维切换到“full reinit 下训练 6-8 epoch，提交 best checkpoint 做官方 eval”。

### Full reinit SwiGLU OOM-safe

第二张卡将唯一结构变量改为：

```bash
--seq_encoder_type swiglu
```

其他关键配置保持：

```bash
--batch_size 128
--seq_max_lens seq_a:128,seq_b:128,seq_c:256,seq_d:256
--reinit_sparse_after_epoch 0
--reinit_cardinality_threshold 0
--sparse_lr 0.05
--dropout_rate 0.01
--amp
--amp_dtype bfloat16
```

当前日志显示：

| Epoch | Valid AUC | Valid LogLoss |
|---|---:|---:|
| 1 | 0.856409 | 0.228545 |
| 2 | 0.858486 | 0.228177 |
| 3 | 0.859721 | 0.225764 |
| 4 | 0.860341 | 0.225996 |
| 5 | 0.859695 | 0.225844 |
| 6 | 0.861175 | 0.225692 |
| 7 | 0.860802 | 0.227167 |
| 8 | 0.859335 | 0.226809 |

关键判断：

- `swiglu + full reinit` 已经超过历史 one-epoch valid 最优 `0.8571`，说明 one-epoch 现象在该配置下被明显缓解。
- full reinit 日志为 `Re-initialized 97 high-cardinality Embeddings (vocab>0), kept 1`，参数确实生效。
- 该实验的官方 eval 是当前最重要下一步；如果 eval 高于 `0.804`，后续应围绕轻量序列编码器继续调参。
- 不建议再复刻 `reinit_after=2, threshold=100000` 作为主实验，因为旧实验已经证明其信息增益有限；除非要在同一 OOM-safe 配置下做严格对照。

### Adagrad reinit 内存实现建议

同事版本通过 clone 全部 optimizer state 再重建 optimizer，能避免部分引用问题，但在 full reinit 下会临时保留大量即将丢弃的 Adagrad 累积张量。更省显存的实现是：

1. 先执行 reinit，得到 `reinit_ptrs`。
2. 只保存 `ptr not in reinit_ptrs` 的旧 optimizer state。
3. 删除旧 optimizer 并 `torch.cuda.empty_cache()`。
4. 重建 Adagrad，只恢复未重置参数的 state。

这样 full reinit 时只保留少量 kept 参数的历史状态，避免 epoch 末尾因 optimizer state clone 造成额外显存压力。

## 2026-04-29 结构分析更新：不要只调参

当前最强官方结果：

| 实验 | 官方 eval AUC |
|---|---:|
| Transformer full reinit OOM-safe | 0.80332 / 0.804 左右 |
| SwiGLU full reinit OOM-safe | 0.806956 |

这说明 `seq_encoder_type=swiglu` 方向有效，但只靠 `sparse_lr/dropout` 小调不一定足够。下一步应围绕数据/schema 暴露出的结构问题做高信息增益实验。

### RankMixer NS token 当前的隐性问题

当前线上实验使用：

```bash
--ns_groups_json ""
--ns_tokenizer_type rankmixer
--user_ns_tokens 5
--item_ns_tokens 2
```

由于 `--ns_groups_json ""`，训练不会读取 `train/ns_groups.json`，而是把 46 个 user int 特征和 14 个 item int 特征分别当作 singleton groups。`RankMixerNSTokenizer` 的真实逻辑是：

1. 按 group 顺序把每个 fid 的 embedding 均值向量拼成长向量。
2. 将长向量平均切成 `user_ns_tokens` / `item_ns_tokens` 个 chunk。
3. 每个 chunk 线性投影到一个 NS token。

用 sample parquet 的 fid 顺序估算：

```text
user: 46 fids, 5 tokens, emb_dim=64
total_emb_dim=2944, chunk_dim=589, pad=1
WARNING: 589 % 64 != 0，token 边界会切进 feature embedding 中间

item: 14 fids, 2 tokens, emb_dim=64
total_emb_dim=896, chunk_dim=448
448 % 64 == 0，刚好每个 token 7 个 item fids
```

这意味着当前 user NS token 并不完全对应“若干完整特征的组合”，而会出现 fid 53/63/91/100 等 embedding 被跨 token 切开。它可能仍然有效，但不够语义干净。

### 推荐结构实验

优先实验：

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

理由：

- `group` tokenizer 使用 `ns_groups.json` 的 7 个 user groups + 4 个 item groups，加 user dense token 后 `num_ns=12`。
- 设 `num_queries=1` 时，`T = 1*4 + 12 = 16`，仍满足 `d_model=64` 的 RankMixer full 约束。
- 这能直接检验“语义 NS token 是否优于 rankmixer 均分 chunk”，比复刻 `reinit_after=2` 信息增益更高。

备选实验：

```bash
--seq_encoder_type swiglu
--ns_tokenizer_type group
--ns_groups_json "${SCRIPT_DIR}/ns_groups.json"
--num_queries 2
--d_model 80
--num_heads 4
```

此时 `T = 2*4 + 12 = 20`，`80 % 20 == 0`。它同时增加 query 容量和 hidden 维度，但变量更多，建议放在 group+num_queries=1 之后。

### EDA 脚本

新增只读脚本：

```bash
python research/code/inspect_pcvr_structure.py \
  --parquet sample_data/demo_1000.parquet
```

如果有平台 `schema.json`，可进一步分析 skipped fids 和 RankMixer chunk：

```bash
python research/code/inspect_pcvr_structure.py \
  --parquet /path/to/train_data \
  --schema /path/to/schema.json \
  --ns-groups train/ns_groups.json \
  --emb-skip-threshold 1000000 \
  --user-ns-tokens 5 \
  --item-ns-tokens 2
```

sample data 观察：

```text
label_type_counts={1: 876, 2: 124}
seq_a length mean=701, p50=577, p90=1562, max=1888
seq_b length mean=571, p50=405, p90=1393, max=1952
seq_c length mean=449, p50=322, p90=887, max=3894
seq_d length mean=1100, p50=1035, p90=2215, max=3951
```

因此当前 `seq_max_lens=128/128/256/256` 是强截断配置，提速明显，但可能损失长序列信息。后续在 SwiGLU 稳定后，可以单独尝试恢复 `seq_d` 或 `seq_a` 长度。

### 资源观察与调参含义

用户补充的最好实验资源画像：

```text
GPU MEM 约 8000MB
DATA 约 18000MB
CPU 利用率不超过 30%
GPU 利用率较高，约 100%~150%，但有明显波峰和波谷
1 epoch 约 35min
```

含义：

- 当前 `swiglu + batch_size=128 + seq=128/128/256/256` 并没有吃满显存，存在把 batch 或序列长度加回去的空间。
- CPU 利用率不高，主要瓶颈不像是纯 CPU 预处理；GPU 利用率波峰波谷更像 DataLoader/IO、row-group buffer、或不同 batch 序列有效长度差异造成的供给不均。
- 因为 `SwiGLUEncoder` 没有 self-attention 的 `O(L^2)`，序列长度翻倍的风险远小于 Transformer；下一步可以优先试恢复 `seq_d` 或全量恢复默认长度。
- batch size 从 128 回到 256 值得试，尤其在显存只有约 8GB 占用时；但 batch 变大可能降低梯度噪声，官方 eval 未必必然提升，需要单独消融。

### 当前结构问题逐项判断

1. `group` tokenizer 为什么值得试：
   - 当前 `rankmixer + ns_groups_json=""` 不使用语义分组，而是把 46 个 user int fid 按顺序拼接后均分 5 token。
   - user 侧 `46*64/5` 不是整数个 feature embedding，token 边界会切进 fid embedding 中间。
   - `group + ns_groups.json` 会把 user/item fid 按人工语义组聚合，token 更可解释；代价是需要把 `num_queries` 调为 1 才保持 `T=16,d_model=64`。

2. `num_queries` 是否合理：
   - 当前 `rankmixer` 下 `num_ns=8,num_queries=2,T=16`，每个序列域 2 个 query，4 个域共 8 个 query token，和 8 个 NS token 比例为 1:1。
   - `group` 下 `num_ns=12`，若还用 `num_queries=2` 则 `T=20`，`d_model=64` 不合法；所以最小实验必须 `num_queries=1`。
   - `num_queries=1` 会降低序列表达容量，但能验证“语义 NS token 是否重要”。若有效，再上 `d_model=80,num_queries=2,T=20`。

3. `num_heads` 是否要调：
   - 当前 `d_model=64,num_heads=4`，head_dim=16，是稳妥配置。
   - `swiglu` 序列编码器本身不用 heads，heads 只影响 query-to-sequence cross-attention。
   - 在没有确认 query/token 结构前，不优先调 heads；`num_heads=8` 会让 head_dim=8，未必更好。

4. `num_hyformer_blocks` 是否太少：
   - 2 blocks 已经能把 valid/eval 推高，说明不是明显欠拟合。
   - 增到 3 会增加 cross-attention/FFN 深度，可能提升表达，也可能加重过拟合和训练时间。
   - 建议放在 batch/seq/ns tokenizer 后面。

5. `dropout=0.03` 的当前判断：
   - 之前 `dropout=0.1 + sparse_lr=0.01` 明显削弱有效信号。
   - 现在 full reinit 已经是强正则，`dropout=0.01` 表现更好；`0.03` 可以试，但不再是最高优先级。

6. `emb_skip_threshold`：
   - 官方/原版默认 `0` 表示不跳过任何 embedding。
   - 当前 `1000000` 会跳过 seq_b 1 个、seq_c 3 个高基数字段，这可能省显存，也可能丢掉关键 ID 信号。
   - 但 `emb_skip_threshold=0` 已验证不可行：总参数约 `10,341,768,961`，sparse params 约 `10,339,307,392`，在 Adagrad 初始化同尺寸 `sum` state 时 OOM。
   - 后续不能再直接试 0，应改为阈值搜索，例如 `2000000 / 5000000 / 10000000`，逐步恢复部分高基数字段。

### `emb_skip_threshold=0` 失败结论

日志定位：

```text
torch.optim.Adagrad.__init__
state["sum"] = torch.full_like(...)
torch.OutOfMemoryError: CUDA out of memory
```

这不是 forward/backward OOM，而是 optimizer 初始化 OOM。原因是 Adagrad 会为每个 sparse parameter 维护同尺寸累计平方梯度 `sum`。

参数量对比：

```text
emb_skip_threshold=1000000:
Total parameters: 239,897,345
Sparse params: 237,435,776

emb_skip_threshold=0:
Total parameters: 10,341,768,961
Sparse params: 10,339,307,392
```

结论：

- `0` 在当前代码语义中是“不启用 skip”，不是“跳过所有特征”。
- 全量恢复高基数 embedding 参数量约放大 43 倍，且 Adagrad state 再额外翻倍，当前平台不可行。
- 下一轮应试 `emb_skip_threshold=5000000`；若 optimizer 初始化仍 OOM，退到 `2000000`。

### 2026-04-30 两组结构实验结果

| 实验 | 关键配置 | 参数量 | Best valid | 官方 eval AUC | 判断 |
|---|---|---:|---:|---:|---|
| RankMixer + threshold 5M | `swiglu, rankmixer, num_queries=2, emb_skip_threshold=5000000` | 305.9M | 0.861063@epoch6 | 0.809921 | 当前最佳；恢复部分高基数序列 ID 对官方 eval 有收益 |
| Group NS | `swiglu, group, num_queries=1, emb_skip_threshold=1000000` | 239.5M | 0.861189@epoch7 | 0.805905 | valid 高但官方 eval 低；不作为当前主线 |

RankMixer + 5M 的 skipped 情况：

```text
emb_skip_threshold=5000000:
seq_b skipped 1/13 features
seq_c skipped 2/11 features
```

对比 1M 时 `seq_c skipped 3/11`，5M 至少恢复了一个 seq_c 高基数字段。官方 eval 从 `0.806956` 提到 `0.809921`，说明被恢复的高基数字段含有测试集有效信号。

Group NS 实验解读：

- 它验证的是 `ns_groups.json` 语义分组，但为了满足 `d_model=64` 的 `T=16` 约束，`num_queries` 从 2 降到 1。
- 因此它同时改变了 NS token 语义和序列 query 容量。
- valid AUC 最高但官方 eval 低，说明当前不能用 valid AUC 单独选择模型；也说明 group+query=1 暂时不适合作为冲分主线。
- 若后续继续 group，应试 `d_model=80,num_queries=2,num_heads=4`，让 `T=2*4+12=20` 且 `80%20==0`，但变量更多，优先级低于阈值/序列长度搜索。

下一步两卡建议：

**卡 1：阈值继续放宽**

```bash
--seq_encoder_type swiglu
--ns_tokenizer_type rankmixer
--user_ns_tokens 5
--item_ns_tokens 2
--num_queries 2
--d_model 64
--num_heads 4
--emb_skip_threshold 10000000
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

如果 optimizer 初始化 OOM，退到 `--emb_skip_threshold 7000000` 或 `5000000`。

**卡 2：恢复长序列**

```bash
--seq_encoder_type swiglu
--ns_tokenizer_type rankmixer
--user_ns_tokens 5
--item_ns_tokens 2
--num_queries 2
--d_model 64
--num_heads 4
--emb_skip_threshold 5000000
--batch_size 128
--seq_max_lens "seq_a:256,seq_b:256,seq_c:512,seq_d:512"
--num_epochs 8
--patience 4
--sparse_lr 0.05
--dropout_rate 0.01
--reinit_sparse_after_epoch 0
--reinit_cardinality_threshold 0
--amp
--amp_dtype bfloat16
```

若 forward/backward OOM，优先降 `batch_size=64`，不要改结构。
