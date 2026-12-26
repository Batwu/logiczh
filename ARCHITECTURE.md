# ZhQuest v3 实验架构设计

适用分支为 `codex/zhquest-v3-unified`。数据层已接入 [ZhQuest 3.4 四表发布版](DATASET_SCHEMA.md)。22 项方法已接入[模型方法层](zhquest/methods/)，支持公共 Python 接口和原命令行入口，统一通过 [评测层](zhquest/evaluation/evaluator.py) 保存状态、校验排名并生成报告。运行命令见[复现指南](REPRODUCE.md)。

**22 项都可共用数据、运行记录、排名格式和评测。** 方法层按执行方式分为全库检索、逻辑组合、智能体检索和候选重排。论文分类继续沿用[方法目录](README.md)。例如 LogiCoL 在论文中属于组合逻辑表示，导出后的检索过程可以直接复用密集检索流程。

## 1. 一次实验如何运行

```mermaid
flowchart TB
    C["实验配置与调度"] --> D["数据层 · 校验数据并冻结查询范围"]
    D --> T["文本查询、文档和授权的附加输入"]
    T --> R["全库检索 · 13 项"]
    T --> L["逻辑组合 · 3 项"]
    R -->|Base 文档向量或稀疏分片| L
    T --> A["智能体检索 · 2 项"]
    R --> P["冻结候选集"]
    P --> K["候选重排 · 4 项"]
    T --> K
    R --> O["排名与逐查询状态"]
    L --> O
    A --> H["逐题轨迹 · 终止原因与工具开销"]
    H --> O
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
| 评测层 | 校验排名、处理空榜和失败、计算指标、分组与跨方法对比 | [评测器](zhquest/evaluation/evaluator.py)、[批量复算](zhquest/evaluation/__main__.py)、[Base 独立复核](summarize_zhquest_v3_base.py) |

### 目录与迁移边界

模型方法层第二阶段将 13 项全库检索迁入 [retrieval/](zhquest/methods/retrieval/)，第三阶段将 3 项组合逻辑检索迁入 [composition/](zhquest/methods/composition/)。第四阶段将 2 项智能体检索的运行和评测衔接迁入 [agents/](zhquest/methods/agents/)。第五阶段将 4 项候选重排迁入 [rerank/](zhquest/methods/rerank/)。至此，22 项方法均已按执行方式归入对应子目录。根目录保留原命令行入口、兼容导入和上游运行环境适配器。

```text
zhquest/
  contracts.py           # 各层共享的数据类型与结果格式版本
  io.py                  # 指纹和 JSON 写入
  data/
    validation.py        # 发布和读取共用的四表校验、见证恢复
    dataset.py           # 冻结包、语料、查询、评测标签
    sampling.py          # 预先选定查询，保存查询 ID 和随机种子
    annotations.py       # 原始 AST、原子 ID 和题面一致性校验
    candidates.py        # 从已有排名冻结候选集
  methods/
    registry.py          # 22 个方法标识、执行方式、骨干、变体、路径和默认深度
    config.py            # 单方法配置、现有 JSON 配置校验与环境默认值
    runner.py            # 按需绑定原实验入口，统一 prepare、run、close
    base.py              # MethodInput、QueryResult、矩阵与短榜写入
    resources.py         # 权重解析、模型工厂、设备与精度
    encoding.py          # 分词、池化、分批编码、归一化与同分顺序
    cache.py             # 缓存目录、锁、签名、向量断点与生成缓存
    vectors.py           # Base 文档向量和标注原子向量的读取、校验与复用
    retrieval/
      core.py            # 建索引、编码、检索协议，逐行选取 Top-K 和结果校验
      batch.py           # 分派 12 个 Base 系统，合并同一批 M3 任务
      bm25.py            # 离线检索和智能体共用的稀疏矩阵打分实现
      dense.py           # 8 个密集模型与 LogiCoL 共用向量索引和精确搜索
      m3.py              # BGE-M3 三路编码、文档分片与分数矩阵断点
      logicol.py         # 训练导出检查、Qwen3 基座匹配与权重指纹
    composition/
      cli.py             # 保持四个脚本的命令行接口和默认值
      core.py            # 标注输入、模板抽样、原子去重、排名回读与评测
      dense.py           # 共用 Base 密集向量和全库原子分数
      sparse.py          # 共用 BGE-M3 Sparse 文档与原子编码，按变体分发
      booldecomposed.py  # 候选成员掩码、集合运算与差集诊断
      itlr.py            # 原树、公式解析与数值逻辑运算
      setcomp.py         # 模板形状、alpha、beta 和两种 CPT
      recursive_lao.py   # 一阶 CSC 索引与递归高阶特征
    agents/
      core.py            # 宿主输入、抽样、逐题断点、路径与排名校验
      abseeker.py        # 上游循环调度、运行清单、进程隔离
      episode.py         # 模型调用、回放、搜索与文档阅读
      retrieval.py       # 智能体工具使用的本地索引
      protocol.py        # 提示词、工具定义、提交校验和 RRF
      abseeker_results.py # 三路排名、探索和提交诊断、运行对比
      dci.py             # 语料导出、隔离执行、路径解析与失败状态
    rerank/
      batch.py           # 冻结多个 Base 候选池、按方法加载模型、汇总对比
      core.py            # 逐题打分与恢复、稳定排序、回退和评测导出
      models.py          # 二分类 token 概率和贪心生成
      pointwise.py       # BGE 分类器、Qwen3 指令与 yes/no 打分
      nsir.py            # 一阶逻辑式、最优传输与连接词约束
      orlog.py           # 谓词解析、事实判断和 ProbLog 推理
  evaluation/
    __main__.py          # 离线批量复算和跨运行汇总
    evaluator.py         # 在线导出后和离线评测共用入口
    rankings.py          # 排名与状态读写、合法性检查
    legacy.py            # 只读导入有冻结样本的旧 3.4 结果
    grouping.py          # 查询分组、模板宏平均
    contrast.py          # 对照题对明细与汇总，计算 pMRR、见证覆盖率与正负向命中率
    metrics.py           # 全库和候选池内的排序指标
    diagnostics.py       # 候选覆盖、逻辑诊断、智能体成本与失败率
    reports.py           # 逐题与汇总报告写入
logicol/                 # 保留独立训练、导出和训练数据依赖
```

[注册表](zhquest/methods/registry.py)和公共接口只依赖 Python 标准库。读取目录时不初始化模型或设备。离线复算继续直接使用评测层，无需加载 PyTorch、FlagEmbedding、DeepSpeed 或智能体服务。

## 2. 22 项如何接入

下表按执行方式分组。标识与 `METHODS` 和评测清单一致。模型大小、检索骨干、候选来源、分解方式和变体会写入运行配置。只有目录中单独列出的项目占用编号。

| 编号 | 模型或方法 | 评测标识 | 当前实现与接入方式 |
| --- | --- | --- | --- |
| 01 | BM25 | `bm25` | [离线检索](zhquest/methods/retrieval/bm25.py)和[智能体工具](zhquest/methods/agents/retrieval.py)调用同一索引构建和查询打分实现 |
| 02 | BGE-M3 Sparse | `bge-m3-sparse` | [M3 联合编码](zhquest/methods/retrieval/m3.py)，保留稀疏特征和文档分片 |
| 03 | BGE-small-zh-v1.5 | `bge-small` | [通用密集检索](zhquest/methods/retrieval/dense.py)，使用原始配置 |
| 04 | BGE-base-zh-v1.5 | `bge-base` | 通用密集检索，使用[扩展配置](experiment_zhquest_v3_extended.json) |
| 05 | BGE-large-zh-v1.5 | `bge-large` | 通用密集检索，文档向量也可供逻辑组合使用 |
| 06 | BGE-M3 Dense | `bge-m3-dense` | M3 联合编码，提供密集向量和精确检索 |
| 07 | Qwen3-Embedding-0.6B | `qwen3-0.6b` | 通用密集检索，使用[统一配置](experiment_zhquest_v3.json)中的指令 B 和最后有效 token 池化 |
| 08 | Qwen3-Embedding-4B | `qwen3-4b` | 同一编码器接口，单独锁定权重版本和维度 |
| 09 | Qwen3-Embedding-8B | `qwen3-8b` | 同一编码器接口，单独设置批大小 |
| 10 | Multilingual-E5-large-instruct | `m-e5-large-instruct` | 通用密集检索，保留均值池化和专用前缀 |
| 11 | GTE-Qwen2-1.5B-instruct | `gte-qwen2-1.5b` | 通用密集检索，保留模型加载配置与最后有效 token 池化 |
| 12 | BGE-M3 ColBERT | `bge-m3-colbert` | M3 联合编码，使用[多向量打分](zhquest/methods/retrieval/m3.py)，保留分片与断点 |
| 13 | LogiCoL | `logicol` | [加载本地导出权重](zhquest/methods/retrieval/logicol.py)，复用同规模 Qwen3-Embedding 的推理配置与检索流程 |
| 14 | BoolDecomposed | `booldecomposed` | [集合组合](zhquest/methods/composition/booldecomposed.py)，需要标注树、原子向量和成员掩码，允许短榜和空榜 |
| 15 | ITLR | `itlr` | [分数组合](zhquest/methods/composition/itlr.py)，需要标注树和每个原子对全库文档的分数 |
| 16 | Set-Comp LSR | `setcomp-lsr` | [稀疏组合](zhquest/methods/composition/setcomp.py)和[递归 LAO](zhquest/methods/composition/recursive_lao.py)作为同一方法的不同变体 |
| 17 | DCI-Agent-Lite | `dci-agent-lite` | [DCI 运行适配](zhquest/methods/agents/dci.py)，保留只读语料目录、运行隔离、超时、路径解析和失败状态 |
| 18 | ABSeeker | `abseeker` | [调度](zhquest/methods/agents/abseeker.py)和[轨迹评测](zhquest/methods/agents/abseeker_results.py)，保留检索、阅读、提交及三路排名 |
| 19 | BGE-Reranker-v2-m3 | `bge-reranker-v2-m3` | [通用重排器](zhquest/methods/rerank/pointwise.py)，对冻结候选逐对打分 |
| 20 | Qwen3-Reranker-4B | `qwen3-reranker-4b` | 同一打分接口，保留 yes/no 提示词及分数计算 |
| 21 | NS-IR | `nsir` | [NS-IR](zhquest/methods/rerank/nsir.py)，保留逻辑式生成、对齐、打分和回退记录 |
| 22 | OrLog | `orlog` | [OrLog](zhquest/methods/rerank/orlog.py)，保留谓词解析、概率推理和回退记录 |

### 全库检索的复现约定

[共同流程](zhquest/methods/retrieval/core.py)为 `build_index(documents) → encode_queries(queries) → search(encoded, k)`。每个后端接收纯文本列表，结果以系统标识映射到 `Ranking(ranks, scores, details)`。内部保留从 0 起的语料行号，统一按得分降序、同分时按语料行号升序取前 `min(K, 文档数)` 条。写出时映射回文档 ID 和从 1 起的排名。暂停的 M3 任务只保存断点，完成后才交给评测层。

[Base 入口](run_experiment.py)使用 [BaseSearch](zhquest/methods/retrieval/batch.py) 调度。文档按 ID 排列，输入为标题、换行符和正文。文档不加查询指令。模型参数以[基础配置](experiment_zhquest_v3.json)、[扩展配置](experiment_zhquest_v3_extended.json)和[权重锁](models.lock.json)为准。单独的 [LogiCoL 入口](run_logicol_zhquest_v3.py)处理本地权重、抽样和落盘，也使用同一检索流程。

#### 查询指令与输入模板

- **指令 A** 采用 [BAAI 中文检索指令](https://huggingface.co/BAAI/bge-small-zh-v1.5)，原文为 `为这个句子生成表示以用于检索相关文章：`
- **指令 B** 由本研究针对 ZhQuest 电影和图书检索任务设计，原文为 `Given a Chinese search query, retrieve film or book entries that satisfy the requirements expressed in the query.`

下表用 `\n` 表示实际换行，`{document}` 表示 `{title}\n{text}`。文档保留首尾空白，标题为空时也保留换行。查询前缀由[指令模块](zhquest/methods/instructions.py)校验，原子查询使用同一模型的模板。

| 模型或方法 | 输入模板 |
| --- | --- |
| BM25、BGE-M3 Sparse / Dense / ColBERT | `{query}` |
| BGE-small / base / large-zh-v1.5 | `{A}{query}` |
| Qwen3-Embedding 0.6B / 4B / 8B、LogiCoL 0.6B / 4B | `Instruct: {B}\nQuery:{query}` |
| Multilingual-E5-large-instruct、GTE-Qwen2-1.5B-instruct | `Instruct: {B}\nQuery: {query}` |
| BGE-Reranker-v2-m3 | `(query, document)` 文本对 |
| Qwen3-Reranker-4B | `<Instruct>: {B}\n<Query>: {query}\n<Document>: {document}` |

Qwen3-Embedding 和 LogiCoL 在 `Query:` 后直接拼接查询，E5 和 GTE 多一个空格。[Qwen3-Reranker](zhquest/methods/rerank/pointwise.py) 在表中输入外保留系统提示和回答模板，继续用 no / yes 两个 token 的分数计算相关性。智能体和组合逻辑重排的专用提示词保持原样。

#### 全库编码与检索

| 方法 | 索引与输入 | 编码和打分 |
| --- | --- | --- |
| BM25 | jieba 默认词典，HMM 开启，保留全文和查询词频，只保留含 Unicode 字母或数字的词元 | `k1=1.2`、`b=0.75`，IDF 为 `ln(1+(N-df+0.5)/(df+0.5))`。文档饱和词频乘 IDF 和线性查询词频，再按词求和。无匹配时全库零分 |
| BGE-small / base / large | 指令 A，最长 512，右侧补齐 | CLS 池化，维度分别为 512、768、1024 |
| Qwen3-Embedding 0.6B / 4B / 8B | 指令 B，最长 8192，左侧补齐 | 最后一个有效 token，维度分别为 1024、2560、4096 |
| Multilingual-E5-large-instruct | 指令 B，最长 512，右侧补齐 | 按注意力掩码求均值，1024 维 |
| GTE-Qwen2-1.5B-instruct | 指令 B，最长 8192，左侧补齐，按配置允许加载锁定快照内的模型代码 | 最后一个有效 token，1536 维 |
| BGE-M3 三种模式 | 同一权重锁，最长 8192，默认批大小 8。官方 `encode_queries` 和 `encode_corpus` 只打开所选输出头 | Dense 取向量点积，Sparse 对词项权重做稀疏点积，ColBERT 对每个有效查询 token 取文档有效 token 的最大相似度，再对查询 token 求均值。三路独立排名 |
| LogiCoL | 指令 B，最长 8192，左侧补齐。按基座加载本地 `epoch-N` 权重 | 最后有效 token，0.6B 为 1024 维，4B 为 2560 维 |

通用密集检索和 LogiCoL 将向量转换为 FP32 后做 L2 归一化，分块逐一计算与全库的点积。动态工具查询单独编码，避免覆盖固定测试查询的向量。M3 延迟到打分时逐片加载或构建文档表示，每片 128 篇，共享同一批次的模型和分片。恢复时重新核对模式、文档、查询、模型和环境签名。保留 [旧模块导入路径](m3_retrieval.py)。

#### LogiCoL 与 Qwen3-Embedding 的对照

同规模、同设备、同一查询集合下，唯一替换的是编码器权重。按导出的 `hidden_size` 选择 `qwen3-0.6b` 或 `qwen3-4b`，默认批大小分别为 2 和 1。两者调用同一 [load_retriever](zhquest/methods/retrieval/dense.py)，共用输入、截断、排序分批、池化、归一化、精确检索和同分规则。允许显式覆盖运行批大小。8B 仅作为基础模型参评。

[加载器](zhquest/methods/resources.py)从本地锁定快照读取基座配置和分词器，核对导出架构、分词器、完整权重分片和加载报告。只有权重来自指定轮次。缓存签名包含基座版本、导出文件摘要、推理配置和有序输入。

[训练](logicol/train.py)默认使用同规模 Qwen3-Embedding 的指令 B、8192 token 上限和锁定版本，开启 Flip，保留原有导出格式。新训练写入 `outputs/logicol-v2/`。`retrieval.json` 作为训练记录校验，保存在结果的 `training_retrieval`，实际推理参数保存在 `retrieval`。即使训练时关闭指令，推理也使用指令 B。基础检索、基础结果汇总、LogiCoL 和重排默认写入 `v2` 目录，旧排名可离线复算原指标。要对比新指令的效果，需重新检索或重排。

验收核对相同输入、相同权重下两条推理路径的行为，以及替换权重后加载的实际参数。相关测试见[检索接口](zhquest/methods/retrieval/test_retrieval.py)、[基础检索](test_experiment.py)、[扩展检索](test_extended_retrieval.py)和 [LogiCoL](test_logicol_zhquest_v3.py)。

### 第三阶段的组合逻辑检索

[组合检索模块](zhquest/methods/composition/)承接三个注册方法。保留四个命令行入口、`create_method` 参数、原有结果目录及根目录 `itlr.py`、`logic_composition.py` 的算子导入路径。Recursive LAO 仍是 `setcomp-lsr` 的一个变体。

1. [准备输入](zhquest/methods/composition/core.py)。从四表读取标注分解，按支持的模板筛选、按种子抽样，冻结 `sample.json`。`CompositionBatch` 保存完整 Base 输入顺序和本次选中的题目。按原子 `text` 去重并排序，评分函数只接收查询结构与检索表示。相关性标签由宿主留给评测和诊断。
2. **生成计划**。ITLR 的 `plans.json` 保留原始 AST、原子、数值树和可回读的公式。其余方法在 `query_inputs.json` 记录[集合视图](zhquest/data/annotations.py)。Q9 排除并集，Q10 排除交集。这种改写会改变数值补分，因此 ITLR 直接使用原始否定作用域。
3. **编码与组合**。[密集流程](zhquest/methods/composition/dense.py)验证已有 Base 的设备、精度、输入和文档签名，复用同一原子向量缓存，每 64 个原子分块计算 FP32 全库点积。[稀疏流程](zhquest/methods/composition/sparse.py)核对 BGE-M3 版本、数据和分片覆盖，用 Base 的设备、精度、批大小与长度，仅启用 Sparse 查询输出头。原始四个变体在一次调用中共用原子编码，各自冻结实际参评查询。递归变体复用或构建独立 CSC 索引。
4. **排序与评测**。按得分降序，同分按原语料行号升序。排名保留请求深度和实际长度。统一导出前先写临时文件，逐行回读核对查询、文档、名次、分数和路径，再替换正式文件并调用 `finish_run`。保留可离线复算的排名、状态、逐题和逐对报告。

| 方法或变体 | 模板 | 保留的算子和诊断 |
| --- | --- | --- |
| BoolDecomposed | Q1–Q12 | 每个原子取前 `min(2K, N)` 篇。交集加分，并集取已命中分支的最大值。差集先剔除右侧候选，再减去右侧表达式的全库分数。中间集合不截断，最终短榜和空榜不补齐。评测层在排序后统计被剔除的正例，写入 `candidate_diagnostics.csv` |
| ITLR | Q1–Q12 | AND 乘积、OR 加和、NOT 用 `1 − s`。原始相似度不裁剪，不套用候选掩码 |
| Set-Comp LSR alpha / beta | Q3、Q4、Q8、Q9 | alpha 使用稀疏加减。beta 并集逐维取最大值，差集只在左侧没有正权重的维度扣分。保留带符号的查询权重 |
| Set-Comp LSR CPT | Q2 | 论文版每侧最多 5 个词项，查询权重乘积开平方。代码版每侧最多 15 个，保留原乘积。两者都对文档词项权重乘积开平方 |
| Recursive LAO | Q1–Q12 | 交集做多项式乘法，合并同类项并保留重复词项。并集逐特征取最大值，差集仅扣除左侧缺失的特征。高阶文档乘积只开一次平方根，以 FP64 累加后排序。`timings.csv` 保留各阶特征数和编译、检索时间 |

[组合检索回归测试](zhquest/methods/composition/test_composition.py)通过公开方法入口检查密集输入、否定作用域、空榜、稀疏输出头、变体样本、索引复用和离线复算。`--per-template` 仍对完整语料执行各算子的独立参考检查。命令见[复现指南](REPRODUCE.md#annotated-composition)。

### 第四阶段的智能体检索

[共享流程](zhquest/methods/agents/core.py)由宿主运行，沿用 [DCI 命令](run_dci.py)、[ABSeeker 命令](run_agent_search.py)和 `create_method`。两种方法独立选择模型、工具和并发方式。

1. **准备和抽样**。`AgentRun` 加载冻结数据，按模板、题对、完整集合或单题 ID 选题，写入 `sample.json`。工作进程只接收题目 ID、题面和方法所需的工具输入。语料仅投影 `id/title/text`。分组、AST、对照关系和正负例留在宿主。
2. **冻结配置**。同一输出目录通过文件锁保护。DCI 遇到并发写入立即退出，ABSeeker 等待已有写入完成。`config.json` 或 `manifest.json` 记录各自的模型、运行参数与实现指纹。配置变化时使用新目录。
3. **逐题执行与恢复**。`TraceStore` 按查询 ID 的摘要定位记录，检查已有轨迹的题目身份，只分派待运行查询。每完成一题就原子写入，允许并发任务乱序结束。DCI 保留 `runs/<摘要>/launch.json`，ABSeeker 保留 `traces/<摘要>.json`。
4. **生成排名**。按冻结的题目顺序将记录转为 `QueryResult`。`publish` 按注册表检查每条查询的路径和请求深度，分批写出 `ranking.parquet`，再通过 `finish_run` 保存 `queries.parquet`、`evaluation.json` 和指标。空榜保留状态，失败按原协议计分。评测标签只参与宿主的诊断和评测。

| 复现约定 | DCI-Agent-Lite | ABSeeker |
| --- | --- | --- |
| 模型和协议 | `gpt-5.4-nano`，high 推理，level3 上下文，`read,bash`。保留 [IR 提示适配](dci_ir.py)及官方脚本摘要校验 | `PolarSeeker/ABSeeker-4B-RL`，保留[上游循环](agent_search_native.py)、对话模板、流式请求、上下文限制和结构化提交恢复 |
| 工具输入 | 只读 `QID.txt` 语料和单题临时目录。保留 [macOS Seatbelt](dci_macos.py) 与 Docker 只读挂载 | BM25 每个子查询检索 100 篇，展示前 5 篇。预览和摘要上限各 512 token，允许全文或摘要阅读 |
| 并发和默认预算 | 每题独立进程，宿主最多 4 路线程并发，每题 300 轮、5400 秒 | 默认单进程，BM25 可用 `spawn` 多进程，每题 1800 秒。生成和工具次数沿用上游默认值或显式参数 |
| 恢复条件 | 复用 `completed`、`turn_limit`、`timeout`。重试 `launcher_error` 和 `agent_error` | 已保存的轨迹可直接复用。`evaluate` 读取原轨迹生成排名，不发起推理。`replay` 使用固定回复并单独标识 |
| 输出路径 | `default` 从相关文档段解析合法文件路径，按首次出现去重，默认最多 50 篇 | 一次探索生成 `rrf_visible`、`rrf_backend`、`agent_ranking` 三路 Top-50。RRF 按去重子查询累加 `1/(60+rank)`，同分先按 QID 后缀再按完整 ID。最终提交只接受已见文档 |

两路 RRF 按探索状态判断失败，最终排名按提交状态判断。合法空提交不会触发补交。三路共享同一份模型调用、工具调用和耗时记录，统计成本时只计一次。DCI 的启动失败、轮次耗尽和超时保留原始原因。

[共享回归测试](zhquest/methods/agents/test_agents.py)覆盖输入字段、断点恢复、身份校验、写锁、空榜、独立路径状态和离线复算。运行及历史轨迹复算见[复现指南](REPRODUCE.md#agent-retrieval)。

### 第五阶段的候选重排

[命令行](run_rerank.py)和 `create_method` 共用[批量入口](zhquest/methods/rerank/batch.py)。Python 接口一次指定一个方法和一个 Base，默认使用 BM25。命令行可指定多个 Base 和方法，默认运行两种通用重排。每个候选池同时输出保留原顺序和原分数的 `base` 对照。

1. **冻结候选。** [数据层](zhquest/data/candidates.py)从已完成的 Base 排名读取每题前 K 篇，默认 K 为 50。核对数据指纹、连续名次、互异且合法的文档 ID、有限分数。某题不足 K 篇时停止。每个 Base 按 K 和抽样范围独立保存 `sample.json` 与 `candidates.json`。`--prepare-only` 在这一步结束，不加载权重。
2. **按方法打分。** 一个打分器依次处理本次选中的各个候选池。`score(query, documents)` 只接收题面及按原顺序排列的本题文档（`id`、`title`、`text`），按相同顺序返回分数和诊断记录。Base 分数只供宿主记录和回退。完成或异常退出时释放打分器，清理 NS-IR 表示缓存及设备缓存。
3. **恢复和导出。** [公共流程](zhquest/methods/rerank/core.py)核对运行配置。每题原子写入 `per_query/NNNNNN.json`，记录查询 ID、原顺序、原顺序下的分数、耗时及 `trace`。恢复时复核查询 ID、候选顺序、分数数量和有限性。分数降序排列，同分保持原顺序。显式回退保留 Base 排名和分数，状态记为完成并报告回退原因。推理异常或非法分数会中止运行，已完成的逐题断点可复用。
4. **统一评测。** 逐题输出 `QueryResult` 并分批写入排名。评测层校验候选指纹、集合及回退顺序。`comparison.csv` 汇总该池下设置匹配的已完成方法。离线复算需要保留上一级的 `candidates.json`，无需加载模型或重放逐题推理。

| 打分器 | 保留的输入和模型用法 | 分数与回退 |
| --- | --- | --- |
| BGE-Reranker-v2-m3 | 无指令的查询与“标题 + 换行 + 正文”文本对，最多 8,192 token | 直接使用分类器输出的 logit |
| Qwen3-Reranker-4B | 指令 B、原系统提示和回答模板，文档拼接同上，总长最多 8,192 token | 在末位 `no`、`yes` 两个 logits 上做 softmax，取 `yes` 概率 |
| NS-IR | Qwen2.5-32B-Instruct 分别生成查询和候选的一阶逻辑式，BGE-large-zh-v1.5 编码原文和逻辑式，最多 512 token | 沿用精确最优传输和连接词约束，LA、CC 两项余弦各映射至 [0, 1] 后相加。任一逻辑式为空则整题回退 |
| OrLog | 保留 Parametric+。Qwen2.5-32B-Instruct 解析查询，Qwen2.5-7B-Instruct 按文档、谓词顺序判断事实，正文按标题和提示剩余空间截断，总长最多 2,048 token | 取 `False`、`True` 二分类中的 `True` 概率，按原布尔式用 ProbLog 推理。解析无效则整题回退，解析输出和可用的谓词概率写入 `trace` |

两种逻辑方法共用[解析模型加载和生成代码](zhquest/methods/rerank/models.py)，保留各自中文提示词，输入上限 2,048 token，贪心生成最多 512 个新 token。`parser_device` 可与打分设备分开。模型版本、精度及填充方向由[公共资源层](zhquest/methods/resources.py)管理。原有 [rerank_models.py](rerank_models.py) 和 [logic_rerankers.py](logic_rerankers.py) 保留兼容导入。见[回归测试](zhquest/methods/rerank/test_rerank.py)和[重排复现命令](REPRODUCE.md#shared-candidate-reranking)。

### 公共接口与配置

```python
from zhquest.methods import METHODS, create_method

print([(key, spec.interface) for key, spec in METHODS.items()])
with create_method("bm25", device="cpu", offline=True) as method:
    output = method.run()
```

`create_method(name, **settings)` 创建一个绑定 [MethodConfig](zhquest/methods/config.py) 的执行器。构造时校验骨干、变体、深度和选项组合。`prepare()` 解析配置并按需导入脚本。`run()` 可自动准备，使用进程内参数列表调用对应入口，返回本次输出根目录。模型在实际需要时加载，运行结束或异常退出时清理已选加速设备的空闲缓存。`close()` 解除入口绑定，可用 `with` 管理。输出根目录可能包含多个子运行，复算时由评测层递归查找完成清单。

| 调用选项 | 适用范围和默认行为 |
| --- | --- |
| `config`、`offline`、`device`、`batch_size` | Base 自动选择原始或扩展配置。保留 JSON 继承、权重版本锁、模型专用前缀和长度。运行时批大小覆盖不改原配置。BM25 使用 CPU |
| `checkpoint` | LogiCoL 读取本地锁定基座配置与分词器，校验训练导出及权重加载报告 |
| `backbone`、`variant` | 单方法调用时 BoolDecomposed 默认 BGE-large，ITLR 默认 BGE-base。Set-Comp LSR 使用 BGE-M3 Sparse，默认跑四个原始变体，也可指定单个变体。指定 `recursive-lao` 进入递归适配。组合方法沿用 Base 设备、精度和输入设置 |
| `backbone`、`base_dir`、`top_k`、`parser_device` | 重排默认 BM25 Top-50，候选来源限 12 个 Base 系统。逻辑重排可单独配置解析模型设备。保留原顺序的 `base` 对照单独输出 |
| `mode`、`output` | 智能体须显式选模式。ABSeeker 指定目录并选 `replay`、`run` 或 `evaluate`，正式推理需服务和分词器。DCI 选 `prepare`、`verify` 或 `run`，保留原生隔离和 1–50 篇限制。离线模式禁止调用在线智能体 |

原命令行保留多系统联合编码、多候选池、断点和完整服务参数。重排的 `base`、ABSeeker 的三路排名、Set-Comp 的各变体和辅助解析模型均不另占方法编号。

### 四类方法的输入和输出

[MethodInput](zhquest/methods/base.py) 从数据层投影题面和允许的文档字段。组合方法显式获取 AST，重排只保留候选并集，打分时每题只看到本题候选。智能体的语料由受限工具提供。相关性、对照关系与分组信息由宿主用于抽样、诊断和计分。

`QueryResult` 按查询和排名路径记录有序文档、可选分数、状态、回退、耗时与诊断。`export_ranking` 将全库矩阵和不等长排名转换成逐题结果，`write_results` 每批最多写入 32 条查询结果，按传入顺序分配名次。无分数时留空，空榜仍保留状态。默认成功状态可由评测层依据清单补全。方法专用诊断由宿主随状态交给 `finish_run`。

| 接口 | 方法可见的输入 | 需要保留的行为 |
| --- | --- | --- |
| 全库检索 | 文档、文本查询、权重与编码设置 | 可按批构建表示或复用已有索引。M3 三种模式满足相同加载条件时可以一次编码，分别产出三份排名 |
| 逻辑组合 | 文档、查询、显式授权的逻辑树、原子及对应表示 | 每个变体声明模板范围与所需表示。保留 3.4 原始 AND、OR、NOT 嵌套与否定作用域，单独验证旧版 DIFF 算子的适配。仅有 Top-K 排名无法恢复 ITLR 的全库原子分数 |
| 智能体检索 | 文本查询、受限的语料访问工具、执行预算 | 保留工具轨迹与终止原因。一次 ABSeeker 运行派生 `rrf_visible`、`rrf_backend`、`agent_ranking`，分别计分 |
| 候选重排 | 文本查询、候选文档、原始顺序及分数 | [四种打分器](zhquest/methods/rerank/core.py)共用一份固定候选，不能增删文档。同分或明确回退时保留原顺序 |

## 3. 数据边界与依赖

[基础配置](experiment_zhquest_v3.json)的 `data_dir` 指向 `data/releases/C-SCIR`，`dataset_sha256` 锁定发布清单文件的 SHA-256。清单包含各文件摘要及原始 ZIP 指纹。加载器核对四表的结构、计数、主外键、原子一致性和明确正负翻转，再按 ID 字典序排列语料与查询。数据层只读发布目录。

`load_dataset(config)` 返回 [Dataset](zhquest/contracts.py)。`corpus` 包含文档 ID、标题和正文，`queries` 仅含 ID 和自然语言题面。`metadata` 供抽样和评测按领域、模板、是否含否定及树深度分组。`labels` 单独存放正例、显式负例、题对和见证。`summary` 提供发布清单、计数和语料及查询顺序摘要。只有 `annotated=True` 才返回按查询 ID 索引的原始 `annotations`。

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

### 设备、权重与缓存

- `auto` 依次尝试 MPS、CUDA、NPU、CPU。显式指定的设备不可用或编号越界时中止。支持 `cuda:N` 和 `npu:N`。通用密集编码与 LogiCoL 均使用 CPU FP32、加速器 FP16。保留 NPU 的 eager 注意力与密集编码显存不足时的批大小减半重试。
- 远程权重通过 `models.lock.json` 固定仓库与提交，BGE-M3 三种模式共用同一版本。新增版本在写锁内再次检查。离线加载只读已锁定的本地快照。Hugging Face 默认缓存位于 `.cache/huggingface`，尊重预设的 `HF_HOME`。外部模型服务与 DCI 运行环境各自管理资源。
- 密集向量沿用原有签名，包含配置、权重版本、设备、精度、有序语料及查询文本摘要。断点按稳定长度顺序记录进度，先刷新向量再更新状态。只读复用要求进度完整、维度和类型匹配。BGE-M3 文档分片单独校验模型、模式、编码设置、代码和依赖版本，查询打分断点再加入查询摘要。签名匹配时可恢复 `f74d6ae` 和 `3ceed11` 的同格式 M3 打分断点，组合方法可只读复用对应文档分片。
- 原子向量缓存绑定 Base 签名、原子文本、前缀和实现摘要，ITLR 与 BoolDecomposed 可以共用。逻辑重排生成缓存按解析设备分目录，按模型版本和完整提示词区分。候选清单保留来源排名摘要和 K。保留既有目录和专用断点格式。实现摘要变化时，已有完成目录可能拒绝续跑，应保留历史结果并使用新目录。历史评测清单仍可离线复算。

## 4. 统一评测协议

[各入口](README.md)写入排名后调用 `finish_run`，固定本次方法、查询、路径、请求深度和运行模式。它与离线命令共用 `score_saved`。只有通过校验和计分才写入完成标记 `evaluation.json`。方法特有的配置、权重版本、轨迹和断点由各入口保留。

| 评测输入 | 约束 |
| --- | --- |
| `evaluation.json` | 格式版本、方法、变体、模式、数据指纹、查询 ID、路径、指定题对、是否使用标注分解、请求深度、排名与状态文件摘要、可选候选指纹及运行耗时 |
| `queries.parquet` | 每个 `(route, query_id)` 一行，含 `status`、`requested_k`、`returned_count`、`fallback` 和可选耗时、失败原因或方法诊断。空榜也必须有状态 |
| `ranking.parquet` | `query_id, corpus_id, rank, score, route`。单路使用 `default`，无分数时留空。名次从 1 连续递增，文档唯一且属于语料，行数与状态相符 |
| 上级目录的 `candidates.json` | 重排必须保留。记录候选来源、冻结 ID、原顺序与分数、数据与候选指纹。基线对照使用方法标识 `base` |

按已保存的 `rank` 读取。Base 同分按语料顺序，重排同分按候选原顺序，[RRF](agent_search.py) 同分按去掉领域前缀的 QID 再按完整 ID。评测层不重新排序。重复文档、名次跳号、非法 ID、非有限分数、缺少状态或摘要不符都中止复算。

### 截断、失败与候选

主表为 nDCG@10/50、Recall@10/50 和 PairAcc@50，补充 MRR@10、MAP@100、Recall@100/1000。所有分数保留原始小数。对每个查询，令 G 为全部明确正例，命中指排名中的文档属于 G。未判断文档增益为零，不能用于构造负例。

- Recall@K 为前 K 位命中数除以 |G|。DCG@K 对命中名次 i 累加 `1/log2(i+1)`，nDCG 的理想分母使用前 `min(K, |G|)` 位。MRR 取首个命中的倒数名次，无命中得 0。AP@100 对命中位置的精度求和，除以 `min(100, |G|)`，逐题均值得到 MAP。
- 仅当 `requested_k >= K` 时计算对应指标。更深指标在 JSON 为 `null`，CSV 留空。允许返回 50 篇但只找到 7 篇时，@10 与 @50 均按已有 7 篇计算，空缺无增益。正常空榜的 nDCG、Recall、MRR 和 AP 得 0，PairAcc@50 按下节的并列规则计分。旧 Top-20 运行不可补算 @50。
- 失败查询以零分进入固定查询分母，保留原始返回数和失败原因。一路全部失败时 `run_failed=true`。合法回退按实际顺序计分，回退率单列。按全部查询、领域、Q1–Q12、原子与组合、是否含否定、树深度（原子为 0）分组。模板宏平均对实际覆盖的模板均值等权。
- 四种重排默认使用 Top-50，来源由 `--base-systems` 指定。检查候选指纹、完整集合和回退顺序。成功重排的 Recall@50 必须与原候选召回相等。主表始终用全部正例。诊断另用池内正例计算 pool nDCG@10/50，池内无正例时留空并统计数量。
- DCI 默认最多 50 篇。[适配器](dci_ir.py)校验官方脚本摘要后在运行时调整两处提示词，主机按同一上限解析、去重和校验路径。ABSeeker 的两路 RRF 按探索状态判断失败，最终排名按提交状态判断。回放标为 `replay`，三条路径共享一次探索成本。

### 同一查询的正负文档配对

[配对指标](zhquest/evaluation/metrics.py)使用同一查询 q 下全部显式正例 P 和显式负例 N，构造 P × N。每种方法只看保存排名的前 50 位。未标注文档保留原名次，不参与配对。候选重排也使用全库的已标注集合。文档在第 50 位之后或没有返回，统一记为第 51 名。

令 D = |P| × |N|，W 为正例排在负例前面的文档对数，T 为双方均未进入前 50 的文档对数。实现只扫描一次前 50 位，每遇到一个正例，将尚未出现的负例数累加到 W。两侧剩余数量相乘得到 T。

| 表格 | 逐题指标 | 计算与含义 |
| --- | --- | --- |
| 主实验 | PairAcc@50 ↑ | `(W + 0.5 × T) / D`。正例靠前得 1，负例靠前得 0，双方均在榜外得 0.5 |
| 诊断实验 | Pair Coverage@50 ↑ | `(D − T) / D`。至少一篇进入前 50 的文档对比例，用于判断有多少顺序可以确定 |

- 同一题内按文档对平均，再对适用查询等权平均。查询范围受抽样、模板筛选和路径限制。全量 3,212 题中有 3,040 题可用，共 2,806,158 个文档对。Q6 的 115 题和 Q3 的 57 题无显式负例，仅从这两项的分母中排除。模板宏平均另对有有效值的模板等权。
- 请求深度不足 50 或缺少任一侧标注时，两项均留空。适用查询正常空榜时，PairAcc 为 0.5，Pair Coverage 为 0。执行失败时两项均为 0，查询保留在分母内并计入失败率。合法回退使用实际排名。
- `pair_query_count` 记录参与均值的查询数，`document_pair_count` 记录对应的文档对总数。逐题结果与离线 `comparison.csv` 同时包含 `pair_acc_at_50`、`pair_coverage_at_50`。后者与下节来自跨查询见证的 `coverage_at_50` 独立计算。已有 `pair_count` 仍指对照题对数。

### 对照评测与输出

[对照指标](zhquest/evaluation/contrast.py)取范围内两端都在场的题对。指定抽样题对时仅取清单内的题对。每个见证必须有明确的正负判断。K 取 10、50、1000，缺失或越界的名次按 K+1 处理。pMRR 单条得分为 `(rF-rT)/max(rT,rF)`，两侧均未命中或任一侧执行失败时得 0。先在题对内平均，再对题对等权平均。Coverage 按见证计算至少一侧命中的比例。无适用题对时留空。分别报告整体、logic、replace 和 add_remove。

在 K=50 时，以下三项都以当前路径和分组内的全部明确翻转见证数 `transitions` 为分母。每个见证等权，按 qrels 的 1 和 0 确定正负方向，题对的存储顺序不影响方向。

| 指标 | 分子 | 解读 |
| --- | --- | --- |
| Positive Hit@50 ↑ | 文档在正向查询前 50 位出现的见证数 | 应保留的文档被找到的比例 |
| Negative Hit@50 ↓ | 文档在负向查询前 50 位出现的见证数 | 应排除的文档仍被返回的比例 |
| Coverage@50 ↑ | 文档在任一侧前 50 位出现的见证数 | 两侧都出现时只计一次 |

两侧都命中时，正负向各计一次。两侧均未命中时仍保留该见证。正常短榜按实际结果计算，失败侧按未命中处理，另一侧独立判断。请求深度不足 50 或没有适用见证时，两个命中率均留空。低 Negative Hit 也可能来自短榜或执行失败，应结合 Positive Hit、Coverage、平均返回数和失败率解读。

#### 逐对照关系明细

每个运行在生成排名或离线复算后写出 `per_pair.csv`。每个 `(route, pair_id)` 组合占一行，按运行清单的路径顺序和题对 ID 升序排列。全量每条路径 3,858 行，合计 51,262 条见证。抽样或按模板筛选后仅保留查询两端都在范围内的已选题对。没有适用题对时仅写表头。

| 字段 | 含义 |
| --- | --- |
| `pair_id`、`query_a`、`query_b`、`contrast_type` | 沿用发布表的题对 ID、端点顺序和对照类型。正负方向由每篇见证文档的标注确定 |
| `transition_count` | 该题对全部明确翻转的见证数，包含两侧均未命中的见证 |
| `pmrr_at_10`、`pmrr_at_50`、`pmrr_at_1000` | 该题对内的见证 pMRR 均值 |
| `coverage_at_10`、`coverage_at_50`、`coverage_at_1000` | 该题对内至少一侧命中的见证比例 |
| `positive_hit_at_50`、`negative_hit_at_50` | 该题对内正向、负向查询分别命中的见证比例 |
| `route` | 排名路径，可与 `per_query.csv` 的路径和查询 ID 联合关联两端的状态和指标 |

请求深度不足的列留空。复核 `contrast.csv` 时，先按路径、对照类型和 K 选取相应明细，整体组取全部类型。pMRR 对各题对直接求均值。Coverage 与两个方向的命中率用 `sum(指标 × transition_count) / sum(transition_count)` 还原。两份报告共用同一批见证计数。单个查询内部的正负文档配对仍记录在 `per_query.csv`。

#### 输出文件

| 输出 | 内容 |
| --- | --- |
| `per_query.csv`、`summary.csv` | 逐题状态、分组信息、正例数和指标，以及各分组的查询数、配对分母和含 PairAcc@50 的指标均值 |
| `per_pair.csv` | 每条路径的逐对照题对指标及见证数 |
| `contrast.csv` | 按路径、类别和 K 的题对数、见证数、pMRR 和 Coverage。仅 K=50 行计算 `positive_hit` 和 `negative_hit` |
| `diagnostics.csv` | Pair Coverage@50、配对分母、平均返回数、空榜和不足 10/50 的比例、失败与回退率。按可用记录汇总耗时、调用、访问、token、候选覆盖和集合排除统计。批处理摊销时间与实测单题时间分列 |
| `report.json` | 评测版本、输入、实际范围摘要及以上汇总。原入口的 `metrics.json` 等文件继续供原流程使用 |

## 5. 离线复算与可比性

```bash
python -m zhquest.evaluation results --output reports/cscir-all
```

可一次指定多个目录或排名文件。实验根目录递归发现含 `evaluation.json` 的已完成运行。每次写入新目录，批内所有结果通过后发布。每组有独立子目录，根目录的 `comparison.csv` 每个运行、每条路径各一行。输入与旧报告保持原样。仅有排名无法区分合法空榜、未执行和执行失败，归档时应保留上表中的全部评测输入。

- 报告版本 `evaluation_version=3` 在 `summary` 和 `diagnostics` 分别记录 PairAcc@50 与 Pair Coverage@50，在 `report.json` 的 `contrast` 中保留分组命中率。离线 `comparison.csv` 以 `positive_hit_at_50`、`negative_hit_at_50` 汇总每条路径的整体结果，取值为 0 至 1。排名输入格式版本仍为 1，已有排名可直接复算。
- 对比前核对数据、查询集合摘要和指标深度。比较对照指标时再核对题对摘要，比较重排时核对候选指纹。区分文本输入、标注分解、候选重排和回放，禁止混合求均值。
- Set-Comp 的 CPT 对应 Q2（312 条），alpha、beta 对应 Q3/Q4/Q8/Q9（1,176 条）。用 `--templates Q2` 或 `--templates Q3 Q4 Q8 Q9` 同时筛选对应变体和基线。递归 LAO 可覆盖全部 3,212 条查询。
- 旧 3.4 结果用 `--legacy` 逐个指定方法目录，保留 `sample.json`、逐题记录、配置及方法诊断。只接受当前发布指纹或四表完全相同的改名前 3.4 指纹。旧格式没有原始排名摘要，导入只能校验现存内容和记录的一致性。更早的 3,222 题版本不能与本版混用。

[评测回归测试](test_evaluation.py)覆盖深度、短榜、失败、候选回退、见证聚合、文件损坏、模板范围、批量输出和历史状态。运行示例见[复现指南](REPRODUCE.md#offline-evaluation)。
