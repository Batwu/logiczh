# C-SCIR 论文复现实验

目标是在同一份 [C-SCIR 四表数据](DATASET_SCHEMA.md)上比较 [22 个模型和方法](#2-22-项如何接入)。实验只需要选择方法、生成排名、对照结果三步。训练的 LogiCoL 权重由 [logicol/](logicol/) 单独导出。

组织方式参考 [BEIR 的检索示例](https://github.com/beir-cellar/beir#quick-example)中分开的数据加载、检索与评测，以及 [MTEB 的示例](https://github.com/embeddings-benchmark/mteb)中显式选择模型和任务的做法。C-SCIR 使用本地四表与现有指标，下面的运行流程无需这两个框架。

## 1. 一次实验如何运行

```mermaid
flowchart TB
    C["选择实验脚本和方法"] --> D["数据层 · 校验数据并冻结查询范围"]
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

本轮正式对比在新的结果目录中重新运行全部 22 项方法。先生成 Base 排名、文档向量和稀疏分片，组合方法复用本轮表示，重排方法从本轮 Base 排名冻结候选。LogiCoL 从选定的训练导出权重重新检索，智能体重新执行并保存轨迹。历史结果与本轮输出分开存放。

| 层 | 负责的工作 | 代码 |
| --- | --- | --- |
| 数据层 | 校验冻结包和 ID，提供语料、查询、可选逻辑标注、抽样清单、候选集与独立的评测标签 | [加载与校验](zhquest/data/dataset.py)、[抽样](zhquest/data/sampling.py)、[原子和逻辑树](zhquest/data/annotations.py)、[重排候选](zhquest/data/candidates.py) |
| 模型方法层 | 加载权重、建立索引、打分、逻辑运算、工具调用、重排、生成有序结果与运行状态 | 见第 2 节。保留模型专用的编码、算子和运行环境 |
| 评测层 | 校验排名、处理空榜和失败、计算指标、分组与跨方法对比 | [评测器](zhquest/evaluation/evaluator.py)、[批量复算](zhquest/evaluation/__main__.py)、[Base 独立复核](summarize_zhquest_v3_base.py) |

### 实验入口

| 实验 | 操作 | 需要提前准备 |
| --- | --- | --- |
| 12 个 Base | [run_experiment.py](run_experiment.py) 用 `--systems` 选择模型，BGE-M3 三路可一次编码 | C-SCIR 和对应权重。BM25 无需权重 |
| LogiCoL | [run_logicol_zhquest_v3.py](run_logicol_zhquest_v3.py) 指定 `--checkpoint` | 导出目录及匹配的 Qwen3-Embedding 快照 |
| BoolDecomposed、ITLR | [run_composition.py](run_composition.py) 选择 `booldecomposed` 或 `itlr` | 对应 Base 的文档向量 |
| Set-Comp LSR | `python run_composition.py setcomp-lsr` 运行 Recursive LAO | BGE-M3 Sparse 文档分片 |
| DCI-Agent-Lite、ABSeeker | [run_dci.py](run_dci.py) 和 [run_agent_search.py](run_agent_search.py) | 各自的上游运行环境和服务。ABSeeker 使用 BM25 |
| 四种重排 | [run_rerank.py](run_rerank.py) 用 `--methods` 指定方法 | 论文对比使用相同的 BM25 Top-50 候选 |
| 全部方法对比 | `python -m zhquest.evaluation results --output reports/cscir` | 已保存排名、查询状态、评测清单和必要的候选池 |

[复现指南](REPRODUCE.md)给出完整命令。直接运行对应脚本即可，实验间只交换文件。`create_method` 提供同一组实验的 Python 调用方式。智能体运行环境隔离和费时的编码、生成断点保留在对应方法内。实验不需要额外的任务调度服务。

## 2. 22 项如何接入

下表按执行方式分组。标识与 `METHODS` 和评测清单一致。模型大小、检索骨干、候选来源、分解方式会写入运行配置。只有目录中单独列出的项目占用编号。

| 编号 | 模型或方法 | 评测标识 | 当前实现与接入方式 |
| --- | --- | --- | --- |
| 01 | BM25 | `bm25` | [离线检索](zhquest/methods/retrieval/bm25.py)和[智能体工具](zhquest/methods/agents/retrieval.py)调用同一索引构建和查询打分实现 |
| 02 | BGE-M3 Sparse | `bge-m3-sparse` | [M3 联合编码](zhquest/methods/retrieval/m3.py)，保留稀疏特征和文档分片 |
| 03 | BGE-small-zh-v1.5 | `bge-small` | [通用密集检索](zhquest/methods/retrieval/dense.py)，使用指令 A |
| 04 | BGE-base-zh-v1.5 | `bge-base` | 通用密集检索，使用指令 A |
| 05 | BGE-large-zh-v1.5 | `bge-large` | 通用密集检索，文档向量也可供逻辑组合使用 |
| 06 | BGE-M3 Dense | `bge-m3-dense` | M3 联合编码，提供密集向量和精确检索 |
| 07 | Qwen3-Embedding-0.6B | `qwen3-0.6b` | 通用密集检索，使用[统一配置](experiment.json)中的指令 B 和最后有效 token 池化 |
| 08 | Qwen3-Embedding-4B | `qwen3-4b` | 同一编码器接口，单独锁定权重版本和维度 |
| 09 | Qwen3-Embedding-8B | `qwen3-8b` | 同一编码器接口，单独设置批大小 |
| 10 | Multilingual-E5-large-instruct | `m-e5-large-instruct` | 通用密集检索，保留均值池化和专用前缀 |
| 11 | GTE-Qwen2-1.5B-instruct | `gte-qwen2-1.5b` | 通用密集检索，保留模型加载配置与最后有效 token 池化 |
| 12 | BGE-M3 ColBERT | `bge-m3-colbert` | M3 联合编码，使用[多向量打分](zhquest/methods/retrieval/m3.py)，保留分片与断点 |
| 13 | LogiCoL | `logicol` | [加载本地导出权重](zhquest/methods/retrieval/logicol.py)，复用同规模 Qwen3-Embedding 的推理配置与检索流程 |
| 14 | BoolDecomposed | `booldecomposed` | [集合组合](zhquest/methods/composition/booldecomposed.py)，需要标注树、原子向量和成员掩码，允许短榜和空榜 |
| 15 | ITLR | `itlr` | [分数组合](zhquest/methods/composition/itlr.py)，需要标注树和每个原子对全库文档的分数 |
| 16 | Set-Comp LSR | `setcomp-lsr` | [稀疏编码](zhquest/methods/composition/sparse.py)与 [Recursive LAO](zhquest/methods/composition/recursive_lao.py) |
| 17 | DCI-Agent-Lite | `dci-agent-lite` | [DCI 运行适配](zhquest/methods/agents/dci/runner.py)，保留只读语料目录、运行隔离、超时、路径解析和失败状态 |
| 18 | ABSeeker | `abseeker` | [调度](zhquest/methods/agents/abseeker.py)和[轨迹评测](zhquest/methods/agents/abseeker_results.py)，保留检索、阅读、提交及三路排名 |
| 19 | BGE-Reranker-v2-m3 | `bge-reranker-v2-m3` | [通用重排器](zhquest/methods/rerank/pointwise.py)，对冻结候选逐对打分 |
| 20 | Qwen3-Reranker-4B | `qwen3-reranker-4b` | 同一打分接口，保留 yes/no 提示词及分数计算 |
| 21 | NS-IR | `nsir` | [NS-IR](zhquest/methods/rerank/nsir.py)，保留逻辑式生成、对齐、打分和逐题回退记录 |
| 22 | OrLog | `orlog` | [OrLog](zhquest/methods/rerank/orlog.py)，保留谓词解析、概率推理和回退记录 |

### 全库检索的复现约定

[共同流程](zhquest/methods/retrieval/core.py)为 `build_index(documents) → encode_queries(queries) → search(encoded, k)`。每个后端接收纯文本列表，结果以系统标识映射到 `Ranking(ranks, scores, details)`。内部保留从 0 起的语料行号，统一按得分降序、同分时按语料行号升序取前 `min(K, 文档数)` 条。写出时映射回文档 ID 和从 1 起的排名。暂停的 M3 任务只保存断点，完成后才交给评测层。

[Base 入口](run_experiment.py)使用 [BaseSearch](zhquest/methods/retrieval/batch.py) 调度。文档按 ID 排列，输入为标题、换行符和正文。文档不加查询指令。模型参数以[统一配置](experiment.json)和[权重锁](models.lock.json)为准。单独的 [LogiCoL 入口](run_logicol_zhquest_v3.py)处理本地权重、抽样和落盘，也使用同一检索流程。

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

通用密集检索和 LogiCoL 将向量转换为 FP32 后做 L2 归一化，分块逐一计算与全库的点积。M3 延迟到打分时逐片加载或构建文档表示，每片 128 篇，共享同一批次的模型和分片。恢复打分时核对文档缓存签名、查询顺序和参考打分检查选项。

BGE-M3 ColBERT 在 CPU、CUDA、MPS 和 NPU 上使用相同的分块策略。以下四项位于 `models.bge-m3-colbert`，只控制 MaxSim 打分时的分块。

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `colbert_query_batch_size` | 64 | 每块最多容纳的查询数 |
| `colbert_query_token_budget` | 1536 | 每个查询块补齐后的 token 总预算 |
| `colbert_document_batch_size` | 32 | 每块最多容纳的文档数 |
| `colbert_document_token_budget` | 65536 | 每个文档块补齐后的 token 总预算 |

查询和分片内的文档分别按有效向量长度排序。每块按“条数 × 块内最大长度”计算预算，超出时减少条数。单条超预算时独立打分，保留全部已编码向量。计算后按原顺序写回得分。编码仍使用 `batch_size` 和 `max_length`。

#### LogiCoL 与 Qwen3-Embedding 的对照

同规模、同设备、同一查询集合下，唯一替换的是编码器权重。按导出的 `hidden_size` 选择 `qwen3-0.6b` 或 `qwen3-4b`，默认批大小分别为 2 和 1。两者调用同一 [load_retriever](zhquest/methods/retrieval/dense.py)，共用输入、截断、排序分批、池化、归一化、精确检索和同分规则。允许显式覆盖运行批大小。8B 仅作为基础模型参评。

[加载器](zhquest/methods/resources.py)从本地锁定快照读取基座配置和分词器，核对导出架构、分词器、完整权重分片和加载报告。只有权重来自指定轮次。缓存签名包含基座版本、导出文件摘要、推理配置和有序输入。

[训练](logicol/train.py)与推理共用同规模 Qwen3-Embedding 的锁定版本、8192 token 上限和编码方式。训练语料是动植物领域的维基百科条目，4B 和 0.6B 默认使用指令 C，模板为 `Instruct: {C}\nQuery:{query}`。指令 C 仅用于训练。

> Given a Chinese search query, retrieve Wikipedia articles about entities that satisfy all logical conditions expressed in the query.

每条查询抽取一篇正例。默认正例掩码为 `I + subset.T`，保留组内子集传播。完整正例纠正（Flip）默认关闭，显式传入 `--flip-false-negative-full` 时额外识别本卡同一微批次中的已标注正例。保留原始标注和逻辑关系，标注重叠见[训练说明](logicol/README.md#适配说明与实验口径)。

[独立训练数据](data/logicol/hybrid/README.md)随仓库和训练包提供。新训练写入 `outputs/logicol-v3/<size>/`，第 5、10 轮导出目录均保留原始 `run.json`，包含训练参数、分组统计和数据指纹。正式评测预先固定第 10 轮。评测将导出的 `retrieval.json` 记录为 `training_retrieval`，实际推理设置记录为 `retrieval`。C-SCIR 推理始终与基座共用指令 B。

基础检索默认写入 `results/zhquest-3.4-base-v3/`，基础结果汇总写入 `results/zhquest-3.4-base-unified-v2/`，LogiCoL 评测写入 `results/zhquest-3.4-logicol-v2/`，重排写入 `results/zhquest-3.4-rerank-v2/`。LogiCoL 将排名交给统一评测层读取、校验和计分。更改推理指令后需重新检索或重排。

### 组合逻辑检索

[组合检索模块](zhquest/methods/composition/)承接三个注册方法。统一从 [run_composition.py](run_composition.py) 选择方法。`setcomp-lsr` 统一使用 Recursive LAO，覆盖 Q1–Q12。

1. [准备输入](zhquest/methods/composition/core.py)。从四表读取标注分解，运行全量查询或按种子分模板抽样，冻结 `sample.json`。`CompositionBatch` 保存完整 Base 输入顺序和本次选中的题目。按原子 `text` 去重并排序，评分函数只接收查询结构与检索表示。相关性标签由宿主留给评测和诊断。
2. **查询树**。三个方法都从 `CompositionBatch.trees` 读取按查询 ID 索引的树，并将本次输入统一保存为 `query_inputs.json`。ITLR 使用原始 AST，NOT 保留 `arg` 和原始作用域。BoolDecomposed 和 Recursive LAO 使用[集合视图](zhquest/data/annotations.py)，Q9 排除并集，Q10 排除交集。这两种布尔改写会改变 ITLR 的数值结果。查询顺序以 `sample.json` 为准。
3. **编码与组合**。[密集流程](zhquest/methods/composition/dense.py)验证已有 Base 的设备、精度、输入和文档签名，复用同一原子向量缓存，每 64 个原子分块计算 FP32 全库点积。[稀疏流程](zhquest/methods/composition/sparse.py)核对 BGE-M3 版本、数据和分片覆盖，用 Base 的设备、精度、批大小与长度，仅启用 Sparse 查询输出头。Recursive LAO 复用或构建独立 CSC 索引。
4. **排序与评测**。按得分降序，同分按原语料行号升序。导出前在内存中检查深度、重复文档、分数有限性和顺序。[公共导出函数](zhquest/methods/base.py) 通过临时文件写入排名，随后由 [统一评测层](zhquest/evaluation/evaluator.py) 的 `finish_run` 读取排名并计算指标。保留可离线复算的排名、执行状态、逐题和逐对报告。

| 方法 | 模板 | 保留的算子和诊断 |
| --- | --- | --- |
| BoolDecomposed | Q1–Q12 | 每个原子取前 `min(2K, N)` 篇。交集加分，并集取已命中分支的最大值。差集先剔除右侧候选，再减去右侧表达式的全库分数。一次遍历同时计算候选集合和分数，复用差集左侧结果统计剔除文档和扣分前后的顺序变化。中间集合不截断，最终短榜和空榜不补齐。评测层在排序后统计被剔除的正例，写入 `candidate_diagnostics.csv` |
| ITLR | Q1–Q12 | AND 乘积、OR 加和、NOT 用 `1 − s`。原始相似度不裁剪，不套用候选掩码 |
| Set-Comp LSR（Recursive LAO） | Q1–Q12 | 连续交集展平，每个操作数最多取 15 项。查询和文档均对每组词项的权重乘积开一次平方根。跨阶并集和差集先对角提升，再逐特征取最大值或仅扣除左侧缺失的特征。以 FP64 累加后排序。`timings.csv` 保留各阶特征数和编译、检索时间 |

[Recursive LAO](zhquest/methods/composition/recursive_lao.py) 采用[论文式 6–8](https://arxiv.org/pdf/2501.07679#page=4)的二元 CPT 权重 `sqrt(a_i * b_j)` 和 `sqrt(d_i * d_j)`，沿用公开代码配置的 Top-15 选词数。同权重时按特征 ID 升序选取。仅在交集入口截断。Q5 的三个原子分别选词，最多形成 3,375 个组合，每组计算 `sqrt(a_i * b_j * c_k)`。先对每个组合开方，再把排序后键相同的权重相加，保留重复词项。Q12 先计算完整并集，再对并集和另一侧原子分别选词。

Q7、Q10、Q11 将一阶侧的每个 `(i,)` 映射到 `(i,i)`，保留完整权重。由于文档权重非负，`sqrt(d_i * d_i) = d_i`，提升保持单侧得分。Q7 和 Q10 分别提升负向侧和正向侧，执行解耦否定。Q11 提升原子侧后逐特征取最大值。只有相同的对角键会触发保护或去重，`(i,j)` 在 `i != j` 时仍是独立联合证据。三元交集与跨阶对角提升均为 C-SCIR 扩展。`metrics.json` 记录 `cpt_terms_per_operand=15`、`cpt_query_weight=sqrt_product` 和 `mixed_degree_alignment=diagonal`，新排名写入 `results/zhquest-3.4-recursive-lao-v3/`。

`--per-template` 只改变查询抽样范围，抽样和全量实验都使用完整语料及相同的评分流程。三种方法的 `metrics.json` 均记录数据集指纹、文档向量签名 `document_cache_signature`、查询和文档数量、原子文本数量、检索深度及评测摘要。密集方法通过 `source_base` 和 `system` 定位基座配置。缓存命中信息仅写入运行日志。命令见[复现指南](REPRODUCE.md#annotated-composition)。

### 智能体检索

[共享流程](zhquest/methods/agents/core.py)由宿主运行，沿用 [DCI 命令](run_dci.py)、[ABSeeker 命令](run_agent_search.py)和 `create_method`。两种方法独立选择模型、工具和并发方式。

1. **准备和抽样**。`AgentRun` 加载冻结数据，按模板、题对、完整集合或单题 ID 选题，写入 `sample.json`。工作进程只接收题目 ID、题面和方法所需的工具输入。语料仅投影 `id/title/text`。分组、AST、对照关系和正负例留在宿主。
2. **冻结配置**。同一输出目录通过文件锁保护。DCI 遇到并发写入立即退出，ABSeeker 等待已有写入完成。`config.json` 或 `manifest.json` 记录各自的模型、运行参数和运行环境。配置变化时使用新目录。
3. **逐题执行与恢复**。`TraceStore` 按查询 ID 的摘要定位记录，检查已有轨迹的题目身份，只分派待运行查询。每完成一题就原子写入，允许并发任务乱序结束。DCI 保留 `runs/<摘要>/result.json`，ABSeeker 保留 `traces/<摘要>.json`。
4. **生成排名**。按冻结的题目顺序将记录转为 `QueryResult`。`publish` 按注册表检查每条查询的路径和请求深度，分批写出 `ranking.parquet`，再通过 `finish_run` 保存 `queries.parquet`、`evaluation.json` 和指标。空榜保留状态，失败按原协议计分。评测标签只参与宿主的诊断和评测。

| 复现约定 | DCI-Agent-Lite | ABSeeker |
| --- | --- | --- |
| 模型和协议 | `deepseek-v4-flash`（通过 Pi 的 Chat Completions 接口调用，实际版本依 [DeepSeek 官方路由](https://api-docs.deepseek.com/updates/) 而定），默认关闭思考，level3 上下文，`read,grep`。保留 [IR 提示适配](zhquest/methods/agents/dci/prompt.py)及[源码来源](zhquest/methods/agents/dci/upstream/README.md) | `PolarSeeker/ABSeeker-4B-RL`，保留[上游循环](agent_search_native.py)、对话模板、流式请求、上下文限制和结构化提交恢复 |
| 工具输入 | 一个容器仅挂载只读的 `QID.txt` 语料。模型请求与两个工具共用容器 | BM25 每个子查询检索 100 篇，展示前 5 篇。预览和摘要上限各 512 token，允许全文或摘要阅读 |
| 并发和默认预算 | 宿主默认最多同时运行 10 条查询，空闲线程接取下一题。每题独立的 Pi 进程和内存会话。每题最多 300 轮、1800 秒（30 分钟），先到者为准 | 默认单进程，BM25 可用 `spawn` 多进程，每题 1800 秒。生成和工具次数沿用上游默认值或显式参数 |
| 恢复条件 | 仅重试 `launcher_error` 和 `agent_error`。完成、超时、轮数耗尽、API 拒绝和输出失败记录直接复用 | 已保存的轨迹可直接复用。`evaluate` 读取原轨迹生成排名，不发起推理。`replay` 使用固定回复并单独标识 |
| 输出路径 | `default` 从相关文档段解析合法文件路径，按首次出现去重，默认最多 50 篇 | 一次探索生成 `rrf_visible`、`rrf_backend`、`agent_ranking` 三路 Top-50。RRF 按去重子查询累加 `1/(60+rank)`，同分先按 QID 后缀再按完整 ID。最终提交只接受已见文档 |

#### DCI 的 Docker 权限边界

本配置记为 **DCI-Agent-Lite（read + grep，L3，思考关闭）**。工具选择对应[论文 Table 5 和 RQ6](https://arxiv.org/pdf/2605.05242#page=10) 的受限工具消融。论文该表使用 BrowseComp-Plus 子集和 L4。[官方 BRIGHT 入口](https://github.com/DCI-Agent/DCI-Agent-Lite/blob/271f37e71f053bf0c99c05ce6d2fb53b841d922e/scripts/bright/run_bio.sh)使用 `read,bash`。本项目保留 C-SCIR 的模型、L3、预算和排名深度，调整工具、对应说明和思考模式。受限配置在观察到 Open Bash 结果后选定，报告实验时分别标明两组设置和结果，不能把速度或得分变化单独归因于工具或思考模式。

[运行入口](zhquest/methods/agents/dci/runner.py)使用仓库内的 DCI 源码及锁定的 Pi 依赖。[来源和改动](zhquest/methods/agents/dci/upstream/README.md)记录两个上游版本。构建和运行均无需克隆外部仓库或改写上游文件。

1. 宿主将标题和正文导出为 UTF-8 的 `QID.txt`，核对文件集合并拒绝符号链接。每次运行只启动一个非 root、根文件系统只读的 Docker 容器，唯一的宿主挂载为只读的 `/corpus`。标注、查询表、代码仓库和结果目录都留在宿主。
2. 每题通过 `docker exec -i` 启动一个 Pi 进程，独立内存会话和临时目录。仅推理进程从环境变量接收 API 密钥。宿主和容器内的单题时限分别防止客户端挂起和查询进程残留。保留 Node 堆参数 8192 MiB，沿用 Docker 默认资源配置。
3. [Pi 会话](zhquest/methods/agents/dci/pi/src/agent-session.ts)仅注册 `read` 和 `grep`，禁用项目指令、外部扩展和技能。工具仅可读取合法语料文件或在语料根目录搜索，ripgrep 以 `--` 分隔搜索词。正式推理需要网络，工具与模型在同一容器，工具访问范围由路径限制和实际挂载共同保证。独立的 `--verify-sandbox` 模式断网验证。
4. 每次 DeepSeek 请求均显式发送 `{"thinking":{"type":"disabled"}}`。保留 Pi 的并行工具调用和系统提示词。[L3](zhquest/methods/agents/dci/pi/src/context.ts)将单次成功工具结果的文本截到 20,000 字符。累计工具结果超过 240,000 字符时，按上游算法保留最近 12 轮附近的内容并将更早的工具结果替换为 `[cleared]`，不调用模型生成循环内摘要。此操作只影响推理上下文。
5. [Python RPC](zhquest/methods/agents/dci/rpc.py) 使用 `pi-rpc-v3`。模型仍向 Pi 流式生成。Pi 向宿主发送 `agent_start`、`turn_start`、`message_end`、`tool_execution_start`、`tool_execution_end` 和 `agent_end`，并保留命令确认与中止。大消息写入遇到背压时等待 `drain`。宿主只从最后一条已结束的助手消息提取文本块，交给[提交解析器](zhquest/methods/agents/dci/parser.py)。不会拼接前几轮排名，最后一轮为空也不会回退。中断时保留已收到的完整消息和工具记录，不保存尚未结束的流式文本。

#### DCI 运行参数

| 记录位置 | 参数来源与含义 |
| --- | --- |
| `config.json → settings` | [experiment.json](experiment.json) 的模型名、轮数、并发、时限、Node 堆大小、榜长和语料说明 |
| `config.json → runtime` | 用运行镜像内的 [Pi 会话](zhquest/methods/agents/dci/pi/src/agent-session.ts) 在启动检查时读取 Pi 版本、提供商、模型、思考等级、工具、上下文窗口及模型声明上限。L3 的截断阈值、压缩阈值和保留轮数取自[同一份实现](zhquest/methods/agents/dci/pi/src/context.ts) |
| `conversation.json → messages[].request_settings` | 每条已结束的助手消息附带该轮请求的 `model`、`max_tokens` 和 `thinking`。只记录发出前的这三个字段，无需额外模型调用 |

当前模型在 Pi 中声明的输出上限为 65,536，锁定版本的 SDK 在默认请求中实际发送 `max_tokens=32000`，思考模式为 `disabled`。记录逻辑不覆盖 SDK 的输出预算。实际生成量见消息的 `usage`。

默认结果目录为 `results/zhquest-3.4-dci-read-grep-off-v3/`。每题在 `runs/<摘要>/` 保存 `result.json` 作为唯一的续跑记录，包含排名、状态、耗时和用量。`conversation.json` 保存原始查询、系统和用户提示、完整消息、工具参数和耗时。通过 `toolCallId` 关联工具结果。失败时保存可用对话和 `error.log`。不写逐事件文件或高频快照，宿主被强制终止时当前未结束的题目需重跑。重试覆盖该题上次失败记录。旧实验保留在原目录，禁止混用不同工具和参数的记录。[复现步骤](REPRODUCE.md#dci-agent-lite)。

DCI 提交协议 v3 使用最后一条助手消息的文本，避免将搜索过程中的临时列表当成最终提交。正常编号列表沿用官方解析函数。无匹配时要求在 `Relevant Documents` 标题下单独写 `[]`。只要有合法文档，就保留过滤、去重后的排名。仅有无效路径、缺少排名段、无输出和最终 `stopReason=length` 均记为失败。即使截断前已经生成合法文档，也只保留作诊断。API 拒绝记为 `api_rejected`。超时、轮数耗尽、启动和智能体异常都按失败计分。

#### ABSeeker 输出

ABSeeker 提交协议 v2 保存最后一次流式生成的 `original_finish_reason`、补交的 `structured_finish_reason` 和各自的解析状态。沿用既有补交条件和次数。显式 `ranked_doc_ids: []` 为正常空提交，不触发补交。最终采用的输出若因 `length` 截断，即使能解析出列表也计失败。最终提交格式错误、包含未见 ID 或没有提交时同样失败。

`agent_ranking` 按最终提交独立判断。补交成功可正常计分。两路 RRF 只看探索是否成功。例如，探索超时后补交成功，两路 RRF 仍失败。探索正常结束但提交格式错误且未修复，两路 RRF 仍可计分。三路共享同一份模型调用、工具调用和耗时记录，统计成本时只计一次。

运行及历史轨迹复算见[复现指南](REPRODUCE.md#agent-retrieval)。

### 候选重排

[命令行](run_rerank.py)和 `create_method` 共用[批量入口](zhquest/methods/rerank/batch.py)。Python 接口一次指定一个方法和一个 Base，默认使用 BM25。命令行可指定多个 Base 和方法，默认运行两种通用重排。每个候选池同时输出保留原顺序和原分数的 `base` 对照。

1. **冻结候选。** [数据层](zhquest/data/candidates.py)从已完成的 Base 排名读取每题前 K 篇，默认 K 为 50。核对数据指纹、连续名次、互异且合法的文档 ID、有限分数。某题不足 K 篇时停止。每个 Base 按 K 和抽样范围独立保存 `sample.json` 与 `candidates.json`。`--prepare-only` 在这一步结束，不加载权重。
2. **按方法打分。** 每个打分器依次处理各个候选池。BGE 和 Qwen3 在同一候选池内展平尚未完成的查询和候选，记录查询 ID、候选位置和文档 ID。按原模板分块分词，按截断后的实际 token 数降序排列，跨查询组批，每批动态补齐到批内最长输入。首批直接用于推理，若显存不足则将当前批量减半并从该批起点重试，后续沿用缩小后的批量。单对仍无法运行时抛出异常。NS-IR 和 OrLog 继续按题调用 `score(query, documents)`。Base 分数只供宿主记录和回退。
   通用重排器按原候选位置回填分数，每题的全部候选完成后立即保存该题断点。中断后只重算未完成的题。分词和排序耗时按待处理文档对均摊，每批推理耗时按批内文档对均摊，再累加到各题的 `elapsed_seconds`。`trace.timing=amortized_per_pair` 表示分摊耗时，不能作为单条查询独立运行的延迟。
3. **恢复和导出。** [公共流程](zhquest/methods/rerank/core.py)核对运行配置。每题原子写入 `per_query/NNNNNN.json`，记录查询 ID、原顺序、原顺序下的分数、耗时及 `trace`。恢复时复核查询 ID、候选顺序、分数数量和有限性。分数降序排列，同分保持原顺序。NS-IR 和 OrLog 返回 `None` 及 `trace.fallback` 时，整题恢复 Base 原始顺序和分数，记为 `status=completed`、`fallback=true`。续跑复用这些断点。正常同分仍按 Base 顺序排列，不计回退。未处理的异常和非法分数仍会中止运行。
4. **统一评测。** 逐题输出 `QueryResult` 并分批写入排名。评测层校验候选指纹、集合及回退顺序。`comparison.csv` 汇总该池下设置匹配的已完成方法。离线复算需要保留上一级的 `candidates.json`，无需加载模型或重放逐题推理。

| 打分器 | 保留的输入和模型用法 | 分数与回退 |
| --- | --- | --- |
| BGE-Reranker-v2-m3 | 无指令的查询与“标题 + 换行 + 正文”文本对，最多 8,192 token | 直接使用分类器输出的 logit |
| Qwen3-Reranker-4B | 指令 B、原系统提示和回答模板，文档拼接同上，总长最多 8,192 token | 在末位 `no`、`yes` 两个 logits 上做 softmax，取 `yes` 概率 |
| NS-IR | DeepSeek V4 Flash 分别生成查询和候选的一阶逻辑式。BGE-large-zh-v1.5 分别编码原文和逻辑式，均不加检索指令，每段最多 512 token | 精确最优传输、完整矩阵 LA 和缩放注意力 CC。两项余弦各映射至 [0, 1] 后相加。查询或任一候选翻译失败时整题回退 Base |
| OrLog | Parametric+。先用 Qwen3-32B 解析查询，释放后再用 Qwen3-8B 判断候选正文及代入标题的原子陈述 | 取带前导空格的 `" False"`、`" True"` 两个 logits 做 softmax，将 True 概率写入 ProbLog。单题解析失败、原子陈述超长或求解失败时整题回退 Base |

#### NS-IR 的逻辑式与编码

- [两个中文模板与解析](zhquest/methods/rerank/nsir_fol.py)依据[论文附录 B](https://aclanthology.org/2025.findings-acl.92.pdf#page=14)和[作者的 query2fol、doc2fol](https://github.com/xgl-git/NS-IR-main/blob/5490b8487c2c093aab99533c295b203ac9a9fbb7/utils.py#L138-L187)。查询和文档各有两个中文示例，使用电影和图书语境，保留八条语法规则与原示例的逻辑结构。修正附录颠倒的量词，∀ 表示全称，∃ 表示存在。文档示例按作者解析器使用 `Premises:`。两个模板分别插入完整查询、标题加换行加正文，不输入人工 AST 或标注。
- 仅调用 [DeepSeek Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/)，模型为 `deepseek-v4-flash`。温度按论文 §6.3 设为 0.5，关闭[会忽略温度的思考模式](https://api-docs.deepseek.com/guides/thinking_mode/)。沿用 system 和 user 消息，设置 `max_tokens=32768`，其他采样参数使用服务默认值。每次请求只转换一个对象，不在本地截断生成输入。
- 输出按顺序包含 `Predicates:` 和公式段标题，查询用 `Conclusion:`，文档用 `Premises:`。沿用作者的提取规则，先去掉公式段首尾空白，再按换行拆分，每行取首个 ` ::: `（两侧各一个普通空格）之前的内容，未匹配时取整行。用单个空格按序拼接，保留内部空行和行内空白。只编码合并结果，不检查括号、运算符或逻辑真值。
- 每题先完成查询和候选中缺失的[翻译](zhquest/methods/rerank/nsir_fol.py)，在线并发数由 `--nsir-concurrency` 控制，默认 10。空回复或空公式（`empty_fol`）、缺少指定段落（`invalid_fol`）重新生成一次。仍不可提取、生成截断（`truncated_fol`）或内容过滤（`finish_reason=content_filter`）时，将失败详情单独保存到 `<请求摘要>.failed.json`，后续命中时直接复用该失败状态。
- 超时、连接中断、HTTP 408、429、5xx、响应结构异常或其他异常结束的请求，依次等待 1、2、4 秒，最多额外重试 3 次。仍未成功则按 `api_error` 回退。密钥缺失、认证失败、余额不足、参数错误等配置问题中止运行。参见 [DeepSeek 错误码](https://api-docs.deepseek.com/quick_start/error_codes/)。
- 按查询、候选原序记录首个翻译失败，整题保留 Base 顺序和分数，继续下一题。断点记录 `query_id`、`trace.fallback` 和 `trace.error`。在 `queries.parquet` 和 `per_query.csv` 中按 `fallback=true` 筛选，查看 `fallback_reason`、`execution_status`、`document_id`（查询异常为空）、`failure_reason`、`api_status`、`api_error_code` 和 `finish_reason`。`metrics.json` 的 `status_counts` 按翻译状态统计。
- 成功翻译的原文、请求配置、返回模型、生成状态、原始回复和完整 `fol` 存入 `results/nsir-fol/{query,document}/<请求摘要>.json`。断点中的 `trace.query_fol` 和 `trace.document_fol[文档ID]` 保存相对路径。直接复用已保存的 `fol`，无效输出不写入成功缓存。缓存缺失或损坏时在线重新生成，离线中止运行。

**编码与打分**

- [NS-IR 编码器](zhquest/methods/rerank/nsir.py)使用 [experiment.json](experiment.json) 中的 `models.bge-large`（`BAAI/bge-large-zh-v1.5`），与对应 Base 共用权重版本、设备精度和 CLS 池化。候选来源仍由 `--base-systems` 选择。查询和候选的原文、FOL 均不加检索指令，各自最多 512 token，含 CLS 和 SEP。右侧补齐，OT 和 CC 仅排除补齐位。原文最后一层的 CLS 经 L2 归一化得到 1,024 维句向量。
- 仅在送入 BGE 前，将 FOL 中的 `∧ ∨ ⊕ ¬ → ↔ ∀ ∃` 依次替换为带分隔空格的“且、或、异或、非、蕴含、当且仅当、任意、存在”。记录替换词的结束位置，通过分词偏移仅给完整替换词的最后一个 token 赋权。`¬` 为 −1，`∧ ∨ ⊕ → ↔` 为 +1。量词、被截断的词、原有中文词和特殊 token 权重均为 0。原文和磁盘中的 FOL 保持原样。
- 进程内按角色和原文复用最近 2,048 条表示。未命中的原文和 FOL 按两者较长的长度分组，组内按实际 token 数降序排列、动态补齐。`--batch-size` 控制每次前向的序列数上限，默认 4，显存不足时缩小批量重试。按原始索引配对并计算表示，分数按候选原顺序返回。

打分遵循[论文式 (3)–(10)](https://aclanthology.org/2025.findings-acl.92.pdf#page=5)。与[作者实现](https://github.com/xgl-git/NS-IR-main/blob/5490b8487c2c093aab99533c295b203ac9a9fbb7/utils.py#L89-L132)有差异的计算以论文为准。记原文和 FOL 的末层 token 矩阵为 H、Z，每行对应一个有效 token，原文句向量为 s。

1. **OT** 使用 `1 − cos(Hᵢ, Zⱼ)` 作为代价，两侧质量分别均匀分配，通过精确 EMD 求传输矩阵 P。去掉位置惩罚和代价的极差归一化。
2. **LA** 计算 `Hᵀ P Z s`，保留跨维度交互。实现从右向左依次相乘，避免构造 1,024 × 1,024 的中间矩阵。
3. **CC** 每个位置对独立赋权。当 `Pᵢⱼ > 0` 时令 `wᵢⱼ = 0`，其余位置沿用第 j 个 FOL token 的符号权重。令 `Vᵢⱼ = Hᵢ + wᵢⱼ Zⱼ`。对每个 j，将 `Zⱼ · Vᵢⱼ / √1024` 沿原文位置 i 做 softmax，用得到的注意力对 V 加权求和，再对所有 j 取平均。实现保留独立掩码，避免共享内存写入影响其他位置。
4. **重排得分** 将 LA 和 CC 各自按 `eps=1e-6` 做 L2 归一化。查询与候选的两项余弦各按 `(cos + 1) / 2` 映射后相加。更换编码器或打分公式时使用新的结果目录，原始翻译缓存可以复用。

#### OrLog 的两阶段推理

采用 [OrLog 论文 §3.4–3.7](https://arxiv.org/pdf/2601.23085#page=6) 的 Parametric+ 流程和[公开实现 f8c29aa](https://github.com/informagi/OrLog/tree/f8c29aa)。C-SCIR 默认重排 Top-50。所有查询都参与，方法层不接收 Gold 或标注 AST，也不根据候选池是否命中正例跳过推理。

1. [批量入口](zhquest/methods/rerank/batch.py)从各 Base 候选池收集尚无结果断点或断点状态为 `failed` 的查询，按文本去重。查询解析和重排共用断点复用条件，已完成的回退断点也会复用。两个 BF16 生成模型分别注册为 `qwen3-causal-32b` 和 `qwen3-causal-8b`，与嵌入模型的版本锁独立。解析设备默认与判断设备相同，`--parser-device` 可单独指定。
2. [查询解析](zhquest/methods/rerank/orlog_parser.py)使用[中文模板](zhquest/methods/rerank/orlog_prompts.py)，保留作者的四个示例及逻辑结构。Qwen3-32B 使用聊天模板并关闭思考，预填 JSON 代码块开头，贪心生成最多 500 个新 token。只从预填部分和生成回答中提取 JSON。原始 `atoms` 含实体占位符 `{x}`，`logical query` 直接引用原子陈述。按[作者的 BoolParser](https://github.com/informagi/OrLog/blob/f8c29aa/src/reasoner/prolog_parser.py) 去除末尾英文句点，左括号多时在末尾补右括号，右括号多时在开头补左括号。原子按最长原文优先匹配，使用 `findall` 跳过未匹配片段，递归解析括号及 NOT、AND、OR。此处理仅用于编译，保留模型输出的原始表达式。
3. 每条可解析结果按模型版本、实际提示词与生成设置写入 `.cache/orlog/qwen3-32b/parses/<摘要>.json`。缓存与候选池、设备无关。缓存无法解码、JSON 损坏或布尔式无法解析时按未命中处理，只在新解析成功后原子替换文件。缓存全部命中时跳过 32B 加载。解析结束后释放模型，再为可打分的查询加载 8B。仅有完整断点时不加载任一模型。
4. [事实判断](zhquest/methods/rerank/orlog.py)将候选 title 代入每条原子，正文后接换行、陈述及真假询问。按文档、谓词顺序批量输入原始文本，不加聊天模板，不生成答案。总长上限 32,768 token，超长仅裁去正文尾部。仅 OrLog 在左侧动态补齐后按注意力掩码计算 `position_ids`，每条输入的有效 token 从 0 开始编号。取最后位置两个标签的 logits，用 FP32 计算二分类概率。
5. 每个不同的原子原文对应一个内部谓词名 `pN(doc)`。同一原子每篇文档只估计一次概率，按原始 `atoms` 顺序逐项写入概率事实。公式中的重复引用共享同一谓词，列表中的重复定义按[作者实现](https://github.com/informagi/OrLog/blob/f8c29aa/src/reasoner/problog_reasoner.py#L43-L51)保留，ProbLog 将多条同名事实视作独立的成立来源。每篇文档独立求解，事实概率固定保留六位小数。按论文对同分文档保持原候选顺序。逐题 `trace.parse` 保留解析结果，`trace.predicate_scores` 按 `base_order` 保存以原子原文为键的未舍入概率。逐题耗时仅覆盖第二阶段的打分。
6. 无法提取 JSON 或解析布尔式时记录 `invalid_parse`，去掉正文后陈述与真假询问仍超长时记录 `statement_too_long` 和文档 ID，单题 ProbLog 求解异常记录 `problog_error`。不重新生成，记录错误并整题回退，计入 `fallback_rate`。回退断点属于已完成结果，与可跨实验复用的解析缓存分开。模型加载、设备及依赖故障仍会中止运行。

### 公共接口与配置

[experiment.json](experiment.json) 集中保存数据集路径和指纹、Base 检索参数及两个智能体的设置。根级 `systems` 列出 12 个 Base 系统，`models` 和 `bm25` 保存各自参数。组合检索与重排默认从 `output_dir` 指向的 `results/zhquest-3.4-base-v3/` 读取 Base 结果。ABSeeker 和 DCI 分别读取 `agents.abseeker` 和 `agents.dci-agent-lite`，与 Base 共用数据集设置。Base 运行快照排除 `agents`，单独调整智能体参数不会影响 Base 缓存。模型版本锁和 DeepSpeed 训练设置仍分别由 `models.lock.json` 和 `logicol/zero3.json` 管理。

```python
from zhquest.methods import METHODS, create_method

print([(key, spec.interface) for key, spec in METHODS.items()])
with create_method("bm25", device="cpu", offline=True) as method:
    output = method.run()
```

`create_method(name, **settings)` 创建一个绑定 [MethodConfig](zhquest/methods/config.py) 的执行器。构造时校验骨干、深度和选项组合。`prepare()` 解析配置并按需导入脚本。`run()` 可自动准备，使用进程内参数列表调用对应入口，返回本次输出根目录。模型在实际需要时加载，运行结束或异常退出时清理已选加速设备的空闲缓存。`close()` 解除入口绑定，可用 `with` 管理。输出根目录可能包含多个子运行，复算时由评测层递归查找完成清单。

| 调用选项 | 适用范围和默认行为 |
| --- | --- |
| `config`、`offline`、`device`、`batch_size` | 默认读取 `experiment.json`。保留权重版本锁、模型专用前缀和长度。运行时批大小覆盖不改原配置。BM25 使用 CPU |
| `checkpoint` | LogiCoL 读取本地锁定基座配置与分词器，校验训练导出及权重加载报告 |
| `backbone` | BoolDecomposed 和 ITLR 共用九个可选密集基座，命令行和 Python 接口均默认使用 Qwen3-Embedding-4B（`qwen3-4b`）。Set-Comp LSR 固定使用 BGE-M3 Sparse。组合方法沿用 Base 设备、精度和输入设置 |
| `backbone`、`base_dir`、`top_k`、`parser_device` | 重排默认 BM25 Top-50，候选来源限 12 个 Base 系统。仅 OrLog 可单独配置解析模型设备。保留原顺序的 `base` 对照单独输出 |
| `mode`、`output` | 智能体须显式选模式。ABSeeker 指定目录并选 `replay`、`run` 或 `evaluate`，正式推理需服务和分词器。DCI 选 `prepare`、`verify` 或 `run`，使用 Docker 隔离，返回上限可设为 1–50 篇。离线模式禁止调用在线智能体 |

实验脚本支持多系统联合编码、多候选池、断点和完整服务参数。重排的 `base`、ABSeeker 的三路排名和辅助解析模型均不另占方法编号。

### 四类方法的输入和输出

[MethodInput](zhquest/methods/base.py) 从数据层投影题面和允许的文档字段。组合方法显式获取 AST，重排只保留候选并集，打分时每题只看到本题候选。智能体的语料由受限工具提供。相关性、对照关系与分组信息由宿主用于抽样、诊断和计分。

`QueryResult` 按查询和排名路径记录有序文档、可选分数、状态、回退、耗时与诊断。`export_ranking` 将全库矩阵和不等长排名转换成逐题结果，`write_results` 每批最多写入 32 条查询结果，按传入顺序分配名次。无分数时留空，空榜仍保留状态。默认成功状态可由评测层依据清单补全。方法专用诊断由宿主随状态交给 `finish_run`。

| 接口 | 方法可见的输入 | 需要保留的行为 |
| --- | --- | --- |
| 全库检索 | 文档、文本查询、权重与编码设置 | 可按批构建表示或复用已有索引。M3 三种模式满足相同加载条件时可以一次编码，分别产出三份排名 |
| 逻辑组合 | 文档、查询、显式授权的逻辑树、原子及对应表示 | 三个方法均覆盖 Q1–Q12。ITLR 使用原始逻辑树，BoolDecomposed 和 Set-Comp LSR 使用等价的集合表达式。仅有 Top-K 排名无法恢复 ITLR 的全库原子分数 |
| 智能体检索 | 文本查询、受限的语料访问工具、执行预算 | 保留工具轨迹与终止原因。一次 ABSeeker 运行派生 `rrf_visible`、`rrf_backend`、`agent_ranking`，分别计分 |
| 候选重排 | 文本查询、候选文档、原始顺序及分数 | [四种打分器](zhquest/methods/rerank/core.py)共用一份固定候选，成功时不能增删文档。同分或明确回退时保留原顺序 |

## 3. 数据边界与依赖

[基础配置](experiment.json)的 `data_dir` 指向 `data/releases/C-SCIR`，`dataset_sha256` 锁定发布清单文件的 SHA-256。清单包含各文件摘要及原始 ZIP 指纹。加载器核对四表的结构、计数、主外键、原子一致性和明确正负翻转，再按 ID 字典序排列语料与查询。数据层只读发布目录。

`load_dataset(config)` 返回 [Dataset](zhquest/contracts.py)。`corpus` 包含文档 ID、标题和正文，`queries` 仅含 ID 和自然语言题面。`metadata` 供抽样和评测按领域、模板、是否含否定及树深度分组。`labels` 单独存放正例、显式负例、题对和见证。`summary` 提供发布清单、计数和语料及查询顺序摘要。只有 `annotated=True` 才返回按查询 ID 索引的原始 `annotations`。

每次运行用 `sample.json` 固定数据指纹、有序语料 ID 摘要、种子、模板、查询 ID、指定的题对 ID 和是否使用标注分解。按模板抽样时用种子和模板编号独立初始化随机数生成器，确保部分模板与全模板运行的交集相同。复用同一目录时，清单变化会中止运行。

- **普通方法**只接收查询 ID、文本和允许的语料。相关性标注、正确答案和评测分组留在评测侧。DCI 的两个工具只访问允许的语料。
- **标注分解方法**从 `queries.ast_json` 读取逻辑树。原子叶子仅含 `op`、`atom`、`text`，直接使用正向原子题面。ITLR 按原树计算乘积、加和与补分。集合运算遇到多个否定时，Q9 转为排除并集，Q10 转为排除交集。BoolDecomposed 的 `gold_removed_by_difference` 由评测层根据被排除的文档计算。
- **逻辑配对样本**以 `contrast_pairs` 中每个题对为独立单位，依据 qrels 中明确的 1/0 判断生成见证，按题对等权平均。方法仅获得选中的查询，配对依据与相关性标注留在评测侧。
- **训练数据**仍由 [logicol/data.py](logicol/data.py) 管理。评测只加载事先选定的导出目录，禁止根据测试集成绩自动选轮次。

### 当前数据依赖

| 入口 | 当前依赖 | 复用方式 |
| --- | --- | --- |
| ITLR 和 BoolDecomposed | 标注树、对应 Base 的模型配置和文档向量 | 相同文本和编码设置下可复用向量，运行集合方法前无需先生成 ITLR 排名 |
| Set-Comp LSR | 标注树、BGE-M3 Sparse 指标和文档分片 | 无需先计算 ITLR 分数。Recursive LAO 可按需派生 CSC 索引 |
| 重排在多个 Base 目录中查找排名 | 显式指定来源运行和候选清单，保存原始顺序、分数及哈希 | 四个重排器只需冻结一次候选，方便核验候选一致性 |
| ABSeeker 在执行后读取轨迹计算多路排名 | 版本化的查询轨迹与排名策略 | 修改 RRF 同分规则时，只需从轨迹重新生成排名并评测 |

### 设备、权重与缓存

- `auto` 依次尝试 MPS、CUDA、NPU、CPU。显式指定的设备不可用或编号越界时中止。支持 `cuda:N` 和 `npu:N`。通用密集编码与 LogiCoL 均使用 CPU FP32、加速器 FP16。保留 NPU 的 eager 注意力与密集编码显存不足时的批大小减半重试。
- 远程权重通过 `models.lock.json` 固定仓库与提交，BGE-M3 三种模式共用同一版本。新增版本在写锁内再次检查。离线加载只读已锁定的本地快照。Hugging Face 默认缓存位于 `.cache/huggingface`，尊重预设的 `HF_HOME`。外部模型服务与 DCI 运行环境各自管理资源。
- [向量缓存](zhquest/methods/cache.py)统一放在 `.cache/embeddings/<模型>/<指纹>/`。指纹包含 `encoding_version`、模型及权重版本、设备、精度、输入上限和有序文本。LogiCoL 另计导出权重摘要。Top-K、ColBERT 打分分块、其他模型参数、结果目录和源文件哈希均不参与向量指纹。
- 通用密集模型分别保存 `documents.npy`、`queries.npy` 和 `atoms.npy`，每类输入有独立指纹。密集指纹包括池化、维度及归一化设置，查询和原子还包含指令。编码按稳定长度顺序逐批落盘，先刷新向量再记录进度。只读复用要求进度完整、维度和类型匹配。
- BGE-M3 在 `bge-m3/<指纹>/shards/` 保存文档分片，指纹还包含输出头集合和分片大小。相同模式的抽样与全量实验可共享分片。完整查询向量在打分时生成，`m3-checkpoints/` 留在各自的结果目录，每片完成后保存打分进度。
- [组合检索](zhquest/methods/vectors.py)从对应 Base 的 `metrics.json` 读取设备、精度与模型信息，按当前文档文本重算指纹。BoolDecomposed 与 ITLR 共享文档向量和去重排序后的原子向量，各自计算相似度。Recursive LAO 将 `documents.csc.npz` 保存到对应 Sparse 分片的同级目录。逻辑重排仍按模型和提示词复用生成结果。
- 更换打分算法或实验配置时选用新的 `output_dir` 重新排名，匹配的向量仍可复用。相同目录下已完成的系统默认跳过。编码实现、依赖行为或存储格式变化且现有字段无法区分时，递增 `encoding_version`。不扫描或迁移旧版缓存，首次运行使用新结果目录。
- 正式对比保留发布数据、模型版本、查询范围、候选、请求深度和执行状态。运行前选择同一实验条件。无需为了比较两个模型而维护独立的实验管理系统。

## 4. 统一评测协议

[各入口](README.md)写入排名后调用 `finish_run`，固定本次方法、查询、路径、请求深度和运行模式。它与离线命令共用 `score_saved`。所有方法统一由 `metrics_for_ranking` 计算单条查询指标，`evaluate_contrasts` 一次生成分组结果与逐对照题对明细，智能体也沿用相同的截断规则。只有通过校验和计分才写入完成标记 `evaluation.json`。方法特有的配置、权重版本、轨迹和断点由各入口保留。

| 评测输入 | 约束 |
| --- | --- |
| `evaluation.json` | 格式版本、方法、变体、模式、数据指纹、查询 ID、路径、指定题对、是否使用标注分解、请求深度、排名与状态文件摘要、可选候选指纹及运行耗时 |
| `queries.parquet` | 每个 `(route, query_id)` 一行，含 `status`、`result_reason`、`requested_k`、`returned_count`、`fallback` 和可选耗时、失败原因或方法诊断。空榜也必须有状态 |
| `ranking.parquet` | `query_id, corpus_id, rank, score, route`。单路使用 `default`，无分数时留空。名次从 1 连续递增，文档唯一且属于语料，行数与状态相符 |
| 上级目录的 `candidates.json` | 重排必须保留。记录候选来源、冻结 ID、原顺序与分数、数据与候选指纹。基线对照使用方法标识 `base` |

按已保存的 `rank` 读取。Base 同分按语料顺序，重排同分按候选原顺序，[RRF](zhquest/methods/agents/protocol.py) 同分按去掉领域前缀的 QID 再按完整 ID。评测层不重新排序。重复文档、名次跳号、非法 ID、非有限分数、缺少状态或摘要不符都中止复算。

### 统一执行状态与空榜原因

22 个方法逐查询、逐路径保存 `status` 和 `result_reason`，并保留各自的原始执行信息。评测层根据状态、原始返回数 N 和请求深度 K 生成 `per_query.csv` 中的 `result_type` 和 `effective_count`。失败优先于榜长判断。缺失查询或损坏文件按不完整运行处理。

| status | result_type | 条件及参与计分的篇数 | result_reason |
| --- | --- | --- | --- |
| completed | full | N = K，使用全部 K 篇 | ranked |
| completed | short | 0 < N < K，使用全部 N 篇，不补齐 | ranked |
| completed | empty | N = 0，按正常空榜处理 | no_match 检索无命中，empty_set 集合组合为空，explicit_empty 智能体显式提交空列表 |
| failed | failed | 即使有原始排名也按 0 篇计分，适用的 PairAcc 同样计零 | invalid_format 格式错误，invalid_documents 非法文档，no_submission 缺失输出，output_truncated 输出截断，timeout 超时，budget_exceeded 预算耗尽，api_error 接口异常，execution_error 其他执行异常 |

- 旧状态文件缺少 `result_reason` 时按已有记录还原。证据不足时标为 `unknown`，沿用原始状态计分。无法仅凭旧排名识别历史截断。合法回退由 `fallback` 单独标识。
- 每条路径以范围内全部查询为分母。`full_rate`、`valid_short_rate`、`valid_empty_rate`、`failure_rate` 四者之和为 1。报告中正常短榜率@50 为成功且返回 1–49 篇的比例。对应 `valid_short_at_10_rate`、`valid_short_at_50_rate` 仅在请求深度足够时可用。
- `mean_returned`、`empty_rate`、`under_10_rate` 和 `under_50_rate` 保留原始口径，包含失败时保存的排名。`mean_effective_returned` 按实际计分篇数求均值。各空榜、失败原因及未知原因按 `<原因>_count` 统计。`invalid_output_rate` 汇总格式错误、非法文档和缺失输出，`truncation_rate` 单列输出截断。这些失败子类已经计入失败率。
- NS-IR 和 OrLog 的回退题按 Base 排名正常计分，计入 `fallback_rate`，不计入 `failure_rate`。离线复算沿用已保存的状态和排名。固定候选池不足 K 篇时重排输入校验失败，不能作为正常短榜参评。

### 截断、失败与候选

主表为 nDCG@10/50、Recall@10/50 和 PairAcc@50，补充 MRR@10、MAP@100、Recall@100/1000。所有分数保留原始小数。对每个查询，令 G 为全部明确正例，命中指排名中的文档属于 G。未判断文档增益为零，不能用于构造负例。

- Recall@K 为前 K 位命中数除以 |G|。DCG@K 对命中名次 i 累加 `1/log2(i+1)`，nDCG 的理想分母使用前 `min(K, |G|)` 位。MRR 取首个命中的倒数名次，无命中得 0。AP@100 对命中位置的精度求和，除以 `min(100, |G|)`，逐题均值得到 MAP。
- 仅当 `requested_k >= K` 时计算对应指标。更深指标在 JSON 为 `null`，CSV 留空。允许返回 50 篇但只找到 7 篇时，@10 与 @50 均按已有 7 篇计算，空缺无增益。正常空榜的 nDCG、Recall、MRR 和 AP 得 0，PairAcc@50 按下节的并列规则计分。请求 Top-20 的运行不可补算 @50。
- 失败查询以零分进入固定查询分母，保留原始返回数和失败原因。一路全部失败时 `run_failed=true`。合法回退按实际顺序计分，回退率单列。按全部查询、领域、Q1–Q12、原子与组合、是否含否定、树深度（原子为 0）分组。模板宏平均对实际覆盖的模板均值等权。
- 四种重排默认使用 Top-50，来源由 `--base-systems` 指定。检查候选指纹、完整集合和回退顺序。成功重排的 Recall@50 必须与原候选召回相等。主表始终用全部正例。诊断另用池内正例计算 pool nDCG@10/50，池内无正例时留空并统计数量。
- DCI 默认最多 50 篇。[适配器](zhquest/methods/agents/dci/prompt.py)保留官方 IR 模板，调整工具说明、语料布局、两处数量上限、三个文件名示例和显式空榜约定。宿主使用上游 `parse_retrieved_docs` 和 `normalize_retrieved_path` 提取并规范化文件名。宿主只把 `.txt` 文件名转换为语料中存在的 QID，保留首次出现的顺序，去重后取到指定深度。此处仅转换字符串，不打开模型返回的路径。ABSeeker 的两路 RRF 按探索状态判断失败，最终排名按提交状态判断。回放标为 `replay`，三条路径共享一次探索成本。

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
| `diagnostics.csv` | Pair Coverage@50、配对分母、原始与有效平均返回数、空榜和不足 10/50 的比例、正常短榜率、失败原因计数与回退率。按可用记录汇总耗时、调用、访问、token、候选覆盖和集合排除统计。批处理摊销时间与实测单题时间分列 |
| `report.json` | 评测版本、输入、实际范围摘要及以上汇总。原入口的 `metrics.json` 等文件继续供原流程使用 |

## 5. 离线复算与可比性

```bash
python -m zhquest.evaluation results --output reports/cscir-all
```

可一次指定多个目录或排名文件。实验根目录递归发现含 `evaluation.json` 的已完成运行。每次写入新目录，批内所有结果通过后发布。每组有独立子目录。根目录的 `RESULTS.md` 按模式、查询集、对照题对集和候选池分组展示主实验、组合逻辑理解和诊断表，分数乘以 100 并保留两位小数。`comparison.csv` 每个运行、每条路径各一行，保留原始精度。输入与旧报告保持原样。仅有排名无法区分合法空榜、未执行和执行失败，归档时应保留上表中的全部评测输入。

- 报告版本 `evaluation_version=4` 在 `summary` 和 `diagnostics` 分别记录 PairAcc@50 与 Pair Coverage@50，在 `report.json` 的 `contrast` 中保留分组命中率。离线 `comparison.csv` 以 `positive_hit_at_50`、`negative_hit_at_50` 汇总每条路径的整体结果，取值为 0 至 1。排名输入格式版本为 1。
- 对比前核对数据、查询集合摘要和指标深度。比较对照指标时再核对题对摘要，比较重排时核对候选指纹。区分文本输入、标注分解、候选重排和回放，禁止混合求均值。
- Set-Comp LSR 全量评测覆盖 3,212 条查询。按模板比较时，对该方法和基线使用相同的 `--templates` 筛选条件。
- 离线复算只接受当前 C-SCIR 数据指纹和格式版本 1 的运行。单独指定 `ranking.parquet` 时，同目录必须有 `evaluation.json` 与 `queries.parquet`。重排还需要父目录下本轮的 `candidates.json`。缺少清单的旧排名须重新运行对应方法，不能从历史 CSV 推断执行状态。

运行示例见[复现指南](REPRODUCE.md#offline-evaluation)。
