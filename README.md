# ZhQuest v3 统一检索实验

本分支按模型或方法统计 22 项。检索骨干和候选池的不同组合共用同一方法入口。各入口共用 [ZhQuest 3.4 四表发布版](data/releases/ZhQuest-3.4/README.md)，包含 21,514 篇文档和 3,212 条主测试查询。依赖和运行命令见[复现指南](REPRODUCE.md)。

运行 `python run_experiment.py --prepare-only` 可校验四表并冻结全量查询清单。实验直接读取仓库内的发布目录，无需原始 ZIP。构建、打包与 MTEB 验证见[发布规范](DATASET_SCHEMA.md)。3.4 使用独立的结果目录，旧版排名和向量请单独保留。

[三层架构设计](ARCHITECTURE.md)说明 22 项方法如何共享数据和评测、哪些执行流程需要单独保留，以及如何分阶段迁移。当前仍使用下表中的入口。

| 类别 | 模型或方法 | 入口 |
| --- | --- | --- |
| 稀疏检索（2） | BM25、BGE-M3 Sparse | [Base](run_experiment.py) |
| 密集检索（9） | BGE-small-zh-v1.5、BGE-base-zh-v1.5、BGE-large-zh-v1.5、BGE-M3 Dense、Qwen3-Embedding-0.6B、Qwen3-Embedding-4B、Qwen3-Embedding-8B、Multilingual-E5-large-instruct、GTE-Qwen2-1.5B-instruct | [Base](run_experiment.py) |
| 多向量检索（1） | BGE-M3 ColBERT | [Base](run_experiment.py)、[多向量打分](m3_retrieval.py) |
| 智能体检索（2） | DCI-Agent-Lite、ABSeeker | [DCI](run_dci.py)、[ABSeeker](run_agent_search.py) |
| 组合逻辑检索 · 集合（1） | BoolDecomposed | [集合运算](run_booldecomposed_zhquest_v3.py) |
| 组合逻辑检索 · 分数（1） | ITLR | [分数合成](run_itlr_zhquest_v3.py) |
| 组合逻辑检索 · 表示（2） | Set-Comp LSR、LogiCoL | [Set-Comp LSR](run_setcomp_lsr_zhquest_v3.py)、[递归适配](run_recursive_lao_zhquest_v3.py)、[LogiCoL 训练与导出](logicol/README.md)、[检索评测](run_logicol_zhquest_v3.py) |
| 通用重排（2） | BGE-Reranker-v2-m3、Qwen3-Reranker-4B | [共享候选入口](run_rerank.py)、[模型](rerank_models.py) |
| 组合逻辑重排（2） | NS-IR、OrLog | [共享候选入口](run_rerank.py)、[逻辑重排](logic_rerankers.py) |

基础检索使用[原始配置](experiment_zhquest_v3.json)和[扩展配置](experiment_zhquest_v3_extended.json)。完成全量运行后可用 [summarize_zhquest_v3_base.py](summarize_zhquest_v3_base.py) 汇总。ITLR、BoolDecomposed 和 Set-Comp LSR 直接读取标注树，原子输入统一使用叶子 `text`。前两项复用对应的 Base 密集文档向量，后者使用 BGE-M3 Sparse 文档分片。Recursive LAO 是面向 Q1–Q12 的递归适配，计入同一项。

LogiCoL 直接加载训练导出的 `epoch-N` 目录进行检索。运行示例见[独立评测说明](REPRODUCE.md#logicol)。

ABSeeker 回放使用固定回复，正式推理需要模型服务。对比重排结果时显式传入 `--base-systems bm25 --top-k 50`，四个方法使用相同的候选池。

## 运行测试

先按[复现指南](REPRODUCE.md#test-prerequisites)准备 LogiCoL 训练数据、分词器和上游源码，再在干净检出的仓库中执行以下命令。模型权重、训练数据和实验结果单独保存。

```bash
python -m pip install -r requirements-extended.txt
python -m unittest discover -v
```
