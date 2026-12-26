# ZhQuest v3 实验架构设计

适用分支为 `codex/zhquest-v3-unified`。数据层已接入 [ZhQuest 3.4 四表发布版](DATASET_SCHEMA.md)。模型方法层和评测层仍由各入口调用，后续再统一调度和结果格式。运行命令见[复现指南](REPRODUCE.md)。

**22 项都可共用数据、运行记录、排名格式和评测。** 方法层按执行方式分为全库检索、逻辑组合、智能体检索和候选重排。论文分类继续沿用[方法目录](README.md)。例如 LogiCoL 在论文中属于组合逻辑表示，导出后的检索过程可以直接复用密集检索流程。

## 1. 一次实验如何运行

```mermaid
flowchart TB
    C["实验配置与调度"] --> D["数据层 · 校验数据并冻结查询范围"]
    D --> T["文本查询、文档和授权的附加输入"]
    T --> R["全库检索 · 13 项"]
    T --> L["逻辑组合 · 3 项"]
    T --> A["智能体检索 · 2 项"]
    R --> P["冻结候选集"]
    P --> K["候选重排 · 4 项"]
    T --> K
    R --> O["排名与逐查询状态"]
    L --> O
    A --> O
    K --> O
    D --> G["评测专用 · 相关性标注和分组信息"]
    G --> E["评测层 · 校验、计分、对比"]
    O --> E
```

调度入口只负责解析配置、校验依赖、选择方法和记录结果。每个方法可以分批运行、复用索引或逐条恢复。评测层读取已保存的结果，修改指标时无需再次调用模型。

| 层 | 负责的工作 | 从现有代码提取 |
| --- | --- | --- |
| 数据层 | 校验冻结包和 ID，提供语料、查询、可选逻辑标注、抽样清单、候选集与独立的评测标签 | [加载与校验](zhquest/data/dataset.py)、[抽样](zhquest/data/sampling.py)、[原子和逻辑树](zhquest/data/annotations.py)、[重排候选](zhquest/data/candidates.py) |
| 模型方法层 | 加载权重、建立索引、打分、逻辑运算、工具调用、重排、生成有序结果与运行状态 | 见第 2 节。保留模型专用的编码、算子和运行环境 |
| 评测层 | 校验排名、处理空榜和失败、计算指标、分组与跨方法对比 | [Base 计分](run_experiment.py)、[LogiCoL 补充指标](run_logicol_zhquest_v3.py)、[ABSeeker 评测](run_agent_search.py)、[DCI 评测](run_dci.py)、[排名复核](summarize_zhquest_v3_base.py) |

### 建议目录

已实现 `contracts.py` 中的数据类型、`io.py` 和 `data/`。其余为目标结构，根目录保留各实验的命令行入口。

```text
zhquest/
  cli.py                 # 解析配置，执行准备、运行、评测、对比
  contracts.py           # 各层共享的数据类型与结果格式版本
  io.py                  # 指纹和 JSON 写入
  data/
    validation.py        # 发布和读取共用的四表校验、见证恢复
    dataset.py           # 冻结包、语料、查询、评测标签
    sampling.py          # 预先选定查询，保存查询 ID 和随机种子
    annotations.py       # 原始 AST、原子 ID 和题面一致性校验
    candidates.py        # 从已有排名冻结候选集
  methods/
    registry.py          # 22 个方法标识、支持的输入与执行器
    retrieval/           # BM25、通用密集编码、BGE-M3、LogiCoL 权重加载
    composition/         # 原子题面读取、ITLR、BoolDecomposed、Set-Comp LSR
    agents/              # DCI、ABSeeker、检索工具、轨迹与 RRF
    rerank/              # 通用重排、NS-IR、OrLog
  evaluation/
    rankings.py          # 统一排名读写、旧格式导入和合法性检查
    metrics.py           # 任意指定截断位置的排序指标
    diagnostics.py       # 候选覆盖、逻辑诊断、智能体成本与失败率
    reports.py           # 分组、逐查询结果与可比性检查
logicol/                 # 保留独立训练、导出和训练数据依赖
```

后续目标是让各层只使用公共类型交换数据。由调度入口调用三层，方法模块无需导入其他实验的命令行脚本。注册表按需加载依赖，离线复算指标时无需加载 PyTorch 模型、FlagEmbedding、DeepSpeed 或智能体服务。

## 2. 22 项如何接入

下表按执行方式分组。标识优先沿用现有配置，独立脚本缺少统一标识的项目给出建议名。模型大小、检索骨干、候选来源、分解方式和变体会写入运行配置。只有目录中单独列出的项目占用编号。

| 编号 | 模型或方法 | 建议标识 | 当前实现与接入方式 |
| --- | --- | --- | --- |
| 01 | BM25 | `bm25` | [全库打分](run_experiment.py)和[智能体检索工具](agent_retrieval.py)先核对分词、打分与同分顺序，再共用索引 |
| 02 | BGE-M3 Sparse | `bge-m3-sparse` | [M3 联合编码](m3_retrieval.py)，保留稀疏特征和文档分片 |
| 03 | BGE-small-zh-v1.5 | `bge-small` | [通用密集检索](run_experiment.py)，使用原始配置 |
| 04 | BGE-base-zh-v1.5 | `bge-base` | 通用密集检索，使用[扩展配置](experiment_zhquest_v3_extended.json) |
| 05 | BGE-large-zh-v1.5 | `bge-large` | 通用密集检索，文档向量也可供逻辑组合使用 |
| 06 | BGE-M3 Dense | `bge-m3-dense` | M3 联合编码，提供密集向量和精确检索 |
| 07 | Qwen3-Embedding-0.6B | `qwen3-0.6b` | 通用密集检索，保留[原始配置](experiment_zhquest_v3.json)中的指令与池化 |
| 08 | Qwen3-Embedding-4B | `qwen3-4b` | 同一编码器接口，单独锁定权重版本和维度 |
| 09 | Qwen3-Embedding-8B | `qwen3-8b` | 同一编码器接口，单独设置批大小 |
| 10 | Multilingual-E5-large-instruct | `m-e5-large-instruct` | 通用密集检索，保留均值池化和专用前缀 |
| 11 | GTE-Qwen2-1.5B-instruct | `gte-qwen2-1.5b` | 通用密集检索，保留模型加载配置与最后有效 token 池化 |
| 12 | BGE-M3 ColBERT | `bge-m3-colbert` | M3 联合编码，使用[多向量打分](m3_retrieval.py)，保留分片与断点 |
| 13 | LogiCoL | `logicol` | [加载本地导出权重](run_logicol_zhquest_v3.py)，遵守 `retrieval.json`，复用密集编码与精确检索 |
| 14 | BoolDecomposed | `booldecomposed` | [集合组合](run_booldecomposed_zhquest_v3.py)，需要标注树、原子向量和成员掩码，允许短榜和空榜 |
| 15 | ITLR | `itlr` | [分数组合](itlr.py)，需要标注树和每个原子对全库文档的分数 |
| 16 | Set-Comp LSR | `setcomp-lsr` | [稀疏组合](run_setcomp_lsr_zhquest_v3.py)和[递归 LAO](run_recursive_lao_zhquest_v3.py)作为同一方法的不同变体 |
| 17 | DCI-Agent-Lite | `dci-agent-lite` | [DCI](run_dci.py)，保留只读语料目录、运行隔离、超时、路径解析和失败状态 |
| 18 | ABSeeker | `abseeker` | [智能体循环](agent_search_native.py)和[轨迹评测](run_agent_search.py)，保留检索、阅读、提交及三路排名 |
| 19 | BGE-Reranker-v2-m3 | `bge-reranker-v2-m3` | [通用重排器](rerank_models.py)，对冻结候选逐对打分 |
| 20 | Qwen3-Reranker-4B | `qwen3-reranker-4b` | 同一打分接口，保留 yes/no 提示词及分数计算 |
| 21 | NS-IR | `nsir` | [NS-IR](logic_rerankers.py)，保留逻辑式生成、对齐、打分和回退记录 |
| 22 | OrLog | `orlog` | [OrLog](logic_rerankers.py)，保留谓词解析、概率推理和回退记录 |

### 方法层的四种接口

| 接口 | 方法可见的输入 | 需要保留的行为 |
| --- | --- | --- |
| 全库检索 | 文档、文本查询、权重与编码设置 | 可按批构建表示或复用已有索引。M3 三种模式满足相同加载条件时可以一次编码，分别产出三份排名 |
| 逻辑组合 | 文档、查询、显式授权的逻辑树、原子及对应表示 | 每个变体声明模板范围与所需表示。保留 3.4 原始 AND、OR、NOT 嵌套与否定作用域，单独验证旧版 DIFF 算子的适配。仅有 Top-K 排名无法恢复 ITLR 的全库原子分数 |
| 智能体检索 | 文本查询、受限的语料访问工具、执行预算 | 保留工具轨迹与终止原因。一次 ABSeeker 运行派生 `rrf_visible`、`rrf_backend`、`agent_ranking`，分别计分 |
| 候选重排 | 文本查询、候选文档、原始顺序及分数 | [四种打分器](run_rerank.py)共用一份固定候选，不能增删文档。同分或明确回退时保留原顺序 |

## 3. 数据边界与依赖

[基础配置](experiment_zhquest_v3.json)的 `data_dir` 指向 `data/releases/ZhQuest-3.4`，`dataset_sha256` 锁定发布清单文件的 SHA-256。清单包含各文件摘要及原始 ZIP 指纹。加载器核对四表的结构、计数、主外键、原子一致性和明确正负翻转，再按 ID 字典序排列语料与查询。数据层只读发布目录。

`load_dataset(config)` 返回 [Dataset](zhquest/contracts.py)。`corpus` 包含文档 ID、标题和正文，`queries` 仅含 ID 和自然语言题面。`metadata` 供抽样和评测按领域、模板及是否含否定分组。`labels` 单独存放正例、显式负例、题对和见证。`summary` 提供发布清单、计数和语料及查询顺序摘要。只有 `annotated=True` 才返回按查询 ID 索引的原始 `annotations`。

每次运行用 `sample.json` 固定数据指纹、有序语料 ID 摘要、种子、模板、查询 ID、指定的题对 ID 和是否使用标注分解。按模板抽样时用种子和模板编号独立初始化随机数生成器，确保部分模板与全模板运行的交集相同。Set-Comp 还按变体分别记录实际查询。复用同一目录时，清单变化会中止运行。

- **普通方法**只接收查询 ID、文本和允许的语料。相关性标注、正确答案和评测分组留在评测侧。DCI 的工具继续只能访问允许的语料与临时工作目录。
- **标注分解方法**从 `queries.ast_json` 读取逻辑树。原子叶子仅含 `op`、`atom`、`text`，直接使用正向原子题面。ITLR 按原树计算乘积、加和与补分。集合运算遇到多个否定时，Q9 转为排除并集，Q10 转为排除交集。BoolDecomposed 的 `gold_removed_by_difference` 由评测层根据被排除的文档计算。
- **逻辑配对样本**以 `contrast_pairs` 中每个题对为独立单位，依据 qrels 中明确的 1/0 判断生成见证，按题对等权平均。方法仅获得选中的查询，配对依据与相关性标注留在评测侧。
- **训练数据**仍由 [logicol/data.py](logicol/data.py) 管理。评测只加载事先选定的导出目录，禁止根据测试集成绩自动选轮次。

### 当前数据依赖

| 入口 | 当前依赖 | 复用方式 |
| --- | --- | --- |
| ITLR 和 BoolDecomposed | 标注树、对应 Base 的模型配置和文档向量 | 相同文本和编码设置下可复用向量，运行集合方法前无需先生成 ITLR 排名 |
| Set-Comp LSR 两个入口 | 标注树、BGE-M3 Sparse 指标和文档分片 | 无需先计算 ITLR 分数。递归变体可按需派生 CSC 索引 |
| 重排在多个 Base 目录中查找排名 | 显式指定来源运行和候选清单，保存原始顺序、分数及哈希 | 四个重排器只需冻结一次候选，方便核验候选一致性 |
| ABSeeker 在执行后读取轨迹计算多路排名 | 版本化的查询轨迹与排名策略 | 修改 RRF 同分规则时，只需从轨迹重新生成排名并评测 |

缓存按产物分别校验。文档向量依赖有序语料、文档格式、权重指纹、分词和截断、池化、精度与编码实现。查询向量额外记录查询文本、前缀及查询范围。候选集记录来源排名哈希和 K。历史缓存继续执行原校验，签名不兼容时保留原文件并新建输出目录。

### 示例：让四个重排器共用 BM25 Top-50

下面是拟议的配置格式，尚未接入命令行。现有实现可按[共享候选重排命令](REPRODUCE.md#shared-candidate-reranking)执行。

```json
{
  "dataset": "experiment_zhquest_v3.json",
  "sample": {"scope": "full", "seed": 42},
  "candidates": {"source_run": "zhquest-3.4-base-bge512-qwen8192-v1", "system": "bm25", "k": 50},
  "methods": ["bge-reranker-v2-m3", "qwen3-reranker-4b", "nsir", "orlog"],
  "evaluation": {"metrics": ["ndcg", "recall"], "cutoffs": [10, 50]}
}
```

调度器先验证 BM25 来源版本，冻结一份候选并保存原顺序作对照。四个方法可在不同设备、不同时间独立完成，运行清单必须引用相同的候选指纹。对比时读入原顺序和四份重排结果。若要追加 MRR@10，只需加载各自的清单、查询状态、排名与匹配的 qrels，另存新版评测报告。若要将候选量改为 100，则需重新冻结候选并执行重排。

## 4. 评测层如何接收不同结果

建议每次运行在独立目录中写入以下文件，`run_id` 关联同一批结果。评测以冻结清单为起点，不能仅从排名文件推断参与评测的查询。

| 文件 | 最少需要的字段或内容 |
| --- | --- |
| `manifest.json` | 格式版本、方法标识、骨干或变体、允许的输入、模型与代码版本、数据指纹、查询清单、预期路径、请求深度、候选来源、运行模式 |
| `queries.parquet` | 每个 `(route, query_id)` 一行，记录执行状态、实际返回数、失败原因、回退原因和耗时。即使返回 0 篇也写一行 |
| `ranking.parquet` | `route, query_id, corpus_id, rank, score`。单路结果用 `default`，无分数时存空值。组内名次从 1 连续递增，文档 ID 完整且唯一 |
| `per_query.csv`、`summary.csv`、`metrics.json` | 每条查询的指标、分组均值、分母、覆盖率、失败和回退统计、评测版本 |
| 可选的 `traces/`、`candidates.json`、`diagnostics/` | 智能体轨迹、候选顺序、逻辑诊断等方法特有内容 |

**保留方法产出的顺序。** Base 同分按语料顺序，重排同分按候选原顺序，[RRF](agent_search.py) 同分按去掉领域前缀的 QID 再按完整 ID。评测器检查名次、文档合法性和分数有效性，按 `rank` 读取，禁止统一按分数或文档 ID 重新排序。

### 指标与可比条件

主表采用 nDCG@10、nDCG@50、Recall@10、Recall@50。保留 MRR@10、MAP@100、Recall@100 和 Recall@1000，按运行深度决定可用性。采用冻结包的二元相关性，Recall 分母为该查询的全部已标相关文档，nDCG 的理想排序也由同一份标注计算。分数内部保留小数，展示时统一转为百分数。

| 情况 | 建议处理 |
| --- | --- |
| 主动限制深度 | 当前 [DCI 配置](experiment_zhquest_v3_dci.json)和[重排默认参数](run_rerank.py)均为 20。只请求 20 条的运行，@50 标为不可用。四种重排显式使用 BM25 Top-50。DCI 需要先验证上游支持并重新运行 |
| 正常短榜或空榜 | 允许返回至少 50 条、但实际只找到 47 条时，按 47 条已有结果计分，其余位置无增益。合法空榜贡献 0，不补文档 |
| 失败、回退或中断 | 失败单列并报告失败率，主表按预定查询集计分，失败查询贡献 0，全部失败时标记运行失败。回退用实际返回的排名计分，报告回退率。缺少状态记录视为未完成，阻止发布 |
| 查询范围不同 | 3.4 中 Q2 有 312 条，Q3/Q4/Q8/Q9 共 1,176 条。Set-Comp 分别记录 CPT 和 alpha、beta 的适用范围。递归 LAO 覆盖全量 3,212 条。只与同查询子集的基线比较 |
| 重排候选固定 | 校验候选指纹及逐查询文档集合。对全部 50 篇只改变顺序时，Recall@50 必须与候选池一致，重点看 nDCG 和 Recall@10 的变化 |
| 智能体多路输出 | 路径独立汇总。保留调用次数、可见池与后端池召回、失败率、耗时及配对指标。固定回复回放仅供测试，不能混入真实推理成绩 |

对比前检查数据版本、查询 ID 集合、评测规则和截止深度。按全体查询、领域、Q1–Q12、原子与组合、是否含否定分组。旧版推断 FALSE 依赖标记在 3.4 中不可用。模板宏平均先求模板内均值，再等权平均，注明实际覆盖的模板。使用标注分解、文本输入和固定候选的结果分栏展示。

## 5. 迁移顺序与验收

1. **统一数据（已接入）。** [数据层测试](test_zhquest_data.py)覆盖普通输入隔离、正负例与见证、模板抽样、全部 3,212 题的布尔等价及 ITLR 原树打分、旧候选拒绝。
2. **统一评测。** 只读导入原有 Parquet、逐查询状态与清单，兼容有分数、无分数、变长和多路输出。旧版 ABSeeker 的额外 `base` 路径单独保留。核对逐查询指标，拒绝重复文档、跳号、未知 ID 和缺失查询。
3. **迁移全库检索及逻辑组合。** 先用 BM25 和 LogiCoL 打通完整路径，再迁移 M3 联合编码与三项组合方法。用相同权重、精度及样本对比原有向量、排名和逐查询指标，保留现有分片恢复与算子参考测试。
4. **接入重排与智能体。** 验证重排候选集合与回退顺序。用固定轨迹回放 ABSeeker 三路排名，核对 RRF 同分用例。验证 DCI 文件隔离、空榜和超时，再单独做真实服务验证。
5. **收敛入口。** 为准备、运行、离线评测和对比提供统一命令。旧入口与新入口在对照样本上通过一致性检查后再切换默认命令。保留按方法选择依赖的能力。

### 本次设计的可行性核对

以下检查基于旧版 3,222 题的结果。在本地只读抽查 10 组历史输出，覆盖 BM25、ITLR、BoolDecomposed、Set-Comp 的 alpha 与 CPT、递归 LAO、两个通用重排器、ABSeeker 和 DCI。按运行、路径和查询对齐，读取排名前 50 位，用同一份 qrels 和[现有截断指标函数](run_agent_search.py)复算。20,909 条逐查询记录中，已有的 42,010 个 nDCG 与 Recall 数值全部在绝对误差 `1e-10` 内一致。该检查验证历史结果能否共用计分逻辑，未重新运行模型。

其中，BoolDecomposed 使用 BGE-large 的全量结果有 934 条查询返回不足 1,000 篇，最短为 47 篇。DCI 的一组 24 条历史小样本全为 `agent_error`，排名文件为空。两例说明独立保存查询状态和请求深度是完整评测的必要条件。
