# ZhQuest v3 统一检索实验

本分支按模型或方法统计 22 项。检索骨干和候选池的不同组合共用同一方法入口。各入口共用 [ZhQuest 3.4 四表发布版](data/releases/C-SCIR/README.md)，包含 21,514 篇文档和 3,212 条主测试查询。依赖和运行命令见[复现指南](REPRODUCE.md)。

运行 `python run_experiment.py --prepare-only` 可校验四表并冻结全量查询清单。实验直接读取仓库内的发布目录，无需原始 ZIP。构建、打包与 MTEB 验证见[发布规范](DATASET_SCHEMA.md)。3.4 使用独立的结果目录，旧版排名和向量请单独保留。

[三层架构设计](ARCHITECTURE.md)说明 22 项方法如何共享数据和评测、哪些执行流程需要单独保留，以及各执行流程的代码位置。13 项全库检索已迁入 [retrieval/](zhquest/methods/retrieval/)，共用[索引构建、编码和检索流程](ARCHITECTURE.md#全库检索的复现约定)。3 项组合逻辑检索已迁入 [composition/](zhquest/methods/composition/)，2 项智能体检索共用 [agents/](zhquest/methods/agents/) 的抽样、断点和评测流程。4 项[候选重排](ARCHITECTURE.md#第五阶段的候选重排)共用 [rerank/](zhquest/methods/rerank/) 的候选冻结、断点恢复、稳定排序和评测导出。下表中的入口均接入[模型方法层公共接口](ARCHITECTURE.md#公共接口与配置)和统一评测层。运行 `python -c "from zhquest.methods import METHODS; print(*METHODS)"` 可列出全部方法标识，无需加载权重。

| 类别 | 模型或方法 | 入口 |
| --- | --- | --- |
| 稀疏检索（2） | BM25、BGE-M3 Sparse | [Base](run_experiment.py) |
| 密集检索（9） | BGE-small-zh-v1.5、BGE-base-zh-v1.5、BGE-large-zh-v1.5、BGE-M3 Dense、Qwen3-Embedding-0.6B、Qwen3-Embedding-4B、Qwen3-Embedding-8B、Multilingual-E5-large-instruct、GTE-Qwen2-1.5B-instruct | [Base](run_experiment.py) |
| 多向量检索（1） | BGE-M3 ColBERT | [Base](run_experiment.py)、[多向量打分](zhquest/methods/retrieval/m3.py) |
| 智能体检索（2） | DCI-Agent-Lite、ABSeeker | [DCI](run_dci.py)、[ABSeeker](run_agent_search.py) |
| 组合逻辑检索 · 集合（1） | BoolDecomposed | [集合运算](run_booldecomposed_zhquest_v3.py) |
| 组合逻辑检索 · 分数（1） | ITLR | [分数合成](run_itlr_zhquest_v3.py) |
| 组合逻辑检索 · 表示（2） | Set-Comp LSR、LogiCoL | [Set-Comp LSR](run_setcomp_lsr_zhquest_v3.py)、[递归适配](run_recursive_lao_zhquest_v3.py)、[LogiCoL 训练与导出](logicol/README.md)、[检索评测](run_logicol_zhquest_v3.py) |
| 通用重排（2） | BGE-Reranker-v2-m3、Qwen3-Reranker-4B | [共享候选入口](run_rerank.py)、[通用打分](zhquest/methods/rerank/pointwise.py) |
| 组合逻辑重排（2） | NS-IR、OrLog | [共享候选入口](run_rerank.py)、[NS-IR](zhquest/methods/rerank/nsir.py)、[OrLog](zhquest/methods/rerank/orlog.py) |

基础检索使用[原始配置](experiment_zhquest_v3.json)和[扩展配置](experiment_zhquest_v3_extended.json)。完成全量运行后可用 [summarize_zhquest_v3_base.py](summarize_zhquest_v3_base.py) 汇总。ITLR、BoolDecomposed 和 Set-Comp LSR 共用[组合检索流程](ARCHITECTURE.md#第三阶段的组合逻辑检索)，直接读取标注树，原子输入统一使用叶子 `text`。前两项复用对应的 Base 密集文档向量，后者使用 BGE-M3 Sparse 文档分片。Recursive LAO 是面向 Q1–Q12 的递归适配，计入同一项。

LogiCoL 使用同规模 Qwen3-Embedding 的配置、分词器和检索流程，权重来自训练导出的 `epoch-N`。各模型的[查询指令与输入模板](ARCHITECTURE.md#查询指令与输入模板)按 C-SCIR 实验统一。运行示例见[独立评测说明](REPRODUCE.md#logicol)。

[智能体检索](ARCHITECTURE.md#第四阶段的智能体检索)保留各自的工具、执行预算与模型配置。ABSeeker 回放使用固定回复，正式推理需要模型服务。重排默认使用 Top-50，指定 `--base-systems bm25` 可共用一份候选池。DCI 最多返回 50 篇。

## 运行测试

先按[复现指南](REPRODUCE.md#test-prerequisites)准备 LogiCoL 训练数据、分词器和上游源码，再在干净检出的仓库中执行以下命令。模型权重、训练数据和实验结果单独保存。

```bash
python -m pip install -r requirements-extended.txt
python -m unittest discover -v
```

## 离线复算

```bash
python -m zhquest.evaluation results --output reports/cscir-all
```

一次扫描已完成的运行，从保存的排名、逐题状态和必要的候选清单计算所有适用指标，无需加载模型。新目录中包含 `comparison.csv` 和每组实验的独立报告。查看 `per_query.csv` 可定位单条查询，查看 [`per_pair.csv`](ARCHITECTURE.md#逐对照关系明细) 可定位每个对照题对的 pMRR、Coverage 和正负向命中率。

主指标为 nDCG@10/50、Recall@10/50 和 PairAcc@50。诊断表同时报告 Pair Coverage@50。后两项仅使用同一查询下的显式正负文档对，全量共 3,040 道适用查询。请求深度不足时留空，正常短榜按已有结果计分。范围筛选与旧版导入见[复现指南](REPRODUCE.md#offline-evaluation)。
