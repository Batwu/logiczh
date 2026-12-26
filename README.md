# C-SCIR 中文组合逻辑检索基准

在同一份 [C-SCIR 数据](data/releases/C-SCIR/README.md)上比较 22 个检索、组合逻辑、智能体和重排方法。发布版包含 21,514 篇文档和 3,212 条查询。复现实验直接读取四表，无需原始 ZIP。详见[数据格式](DATASET_SCHEMA.md)、[模型输入和评测协议](ARCHITECTURE.md)及[复现命令](REPRODUCE.md)。

## 从 BM25 到重排对比

在仓库根目录执行下列命令。第二步需要对应权重，已有排名可以直接执行第三步。

```bash
python -m pip install -r requirements-extended.txt
python run_experiment.py --systems bm25 --device cpu
python run_rerank.py --base-systems bm25 --methods bge-reranker-v2-m3 qwen3-reranker-4b
python -m zhquest.evaluation results --output reports/cscir
```

先看 `reports/cscir/RESULTS.md`。重排组的 `base` 行是同一批候选的原始顺序，其他行是各模型对这批文档的重排。对比 nDCG@10 和 Recall@10 可观察前排变化，完整 Top-50 重排的 Recall@50 保持不变。`comparison.csv` 保留原始精度。

## 模型和方法

| 类别 | 模型或方法 | 入口 |
| --- | --- | --- |
| 稀疏检索（2） | BM25、BGE-M3 Sparse | [Base](run_experiment.py) |
| 密集检索（9） | BGE-small-zh-v1.5、BGE-base-zh-v1.5、BGE-large-zh-v1.5、BGE-M3 Dense、Qwen3-Embedding-0.6B、Qwen3-Embedding-4B、Qwen3-Embedding-8B、Multilingual-E5-large-instruct、GTE-Qwen2-1.5B-instruct | [Base](run_experiment.py) |
| 多向量检索（1） | BGE-M3 ColBERT | [Base](run_experiment.py)、[多向量打分](zhquest/methods/retrieval/m3.py) |
| 智能体检索（2） | DCI-Agent-Lite、ABSeeker | [DCI](run_dci.py)、[ABSeeker](run_agent_search.py) |
| 组合逻辑检索 · 集合（1） | BoolDecomposed | [集合运算](run_composition.py) |
| 组合逻辑检索 · 分数（1） | ITLR | [分数合成](run_composition.py) |
| 组合逻辑检索 · 表示（2） | Set-Comp LSR、LogiCoL | [Set-Comp LSR（Recursive LAO）](run_composition.py)、[LogiCoL 训练与导出](logicol/README.md)、[检索评测](run_logicol_zhquest_v3.py) |
| 通用重排（2） | BGE-Reranker-v2-m3、Qwen3-Reranker-4B | [共享候选入口](run_rerank.py)、[通用打分](zhquest/methods/rerank/pointwise.py) |
| 组合逻辑重排（2） | NS-IR、OrLog | [共享候选入口](run_rerank.py)、[NS-IR](zhquest/methods/rerank/nsir.py)、[OrLog](zhquest/methods/rerank/orlog.py) |

基础检索使用[原始配置](experiment_zhquest_v3.json)和[扩展配置](experiment_zhquest_v3_extended.json)。完成全量运行后可用 [summarize_zhquest_v3_base.py](summarize_zhquest_v3_base.py) 汇总。ITLR、BoolDecomposed 和 Set-Comp LSR 共用[组合检索流程](ARCHITECTURE.md#组合逻辑检索)，直接读取标注树，原子输入统一使用叶子 `text`。前两项复用对应的 Base 密集文档向量，后者使用 BGE-M3 Sparse 文档分片。运行 `python run_composition.py setcomp-lsr` 即可用 Recursive LAO 评测 Q1–Q12。

LogiCoL 使用同规模 Qwen3-Embedding 的配置、分词器和检索流程，权重来自训练导出的 `epoch-N`。各模型的[查询指令与输入模板](ARCHITECTURE.md#查询指令与输入模板)按 C-SCIR 实验统一。运行示例见[独立评测说明](REPRODUCE.md#logicol)。

[智能体检索](ARCHITECTURE.md#智能体检索)保留各自的工具、执行预算与模型配置。ABSeeker 回放使用固定回复，正式推理需要模型服务。重排默认使用 Top-50，指定 `--base-systems bm25` 可共用一份候选池。DCI 最多返回 50 篇。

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

一次扫描已完成的运行，从保存的排名、逐题状态和必要的候选清单计算所有适用指标，无需加载模型。输出目录须为新目录。`RESULTS.md` 分组展示主实验、组合逻辑理解与诊断结果，另有 `comparison.csv` 和每组实验的独立报告。查看 `per_query.csv` 可定位单条查询，查看 [`per_pair.csv`](ARCHITECTURE.md#逐对照关系明细) 可定位每个对照题对的 pMRR、Coverage 和正负向命中率。

主指标为 nDCG@10/50、Recall@10/50 和 PairAcc@50。诊断表同时报告 Pair Coverage@50。后两项仅使用同一查询下的显式正负文档对，全量共 3,040 道适用查询。请求深度不足时留空，正常短榜按已有结果计分。仅复算当前 C-SCIR 格式的已完成运行。输入文件和范围筛选见[复现指南](REPRODUCE.md#offline-evaluation)。
