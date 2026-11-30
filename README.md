# ZhQuest v3 检索方法复现

ZhQuest v3 的复现实验覆盖中文电影和图书检索，使用固定的 21,514 篇文档和 3,222 条主测试查询。依赖、数据包校验值、模型版本和运行命令见 [复现指南](REPRODUCE.md)。

| 方法 | 运行入口 | 已核对的实验进度 |
| --- | --- | --- |
| Base 和 Extended Base | [run_experiment.py](run_experiment.py) | BM25、BGE-small/base/large、Qwen3-Embedding 0.6B/4B/8B 和 BGE-M3 三种模式已有全量结果。Multilingual E5 和 GTE 已接入。 |
| ITLR | [run_itlr_zhquest_v3.py](run_itlr_zhquest_v3.py) | BGE-large 与 BGE-M3 Dense 已完成全量。BGE-base、BGE-small 和 Qwen3-Embedding 0.6B 已做小样本验证。 |
| BoolDecomposed | [run_booldecomposed_zhquest_v3.py](run_booldecomposed_zhquest_v3.py) | BGE-large 与 BGE-M3 Dense 已完成全量。 |
| Search-R1 | [run_search_r1.py](run_search_r1.py) | 已接入官方 checkpoint 和 ZhQuest 检索后端。有 BF16 和 FP16 运行入口，模型运行结果待核实。 |
| DCI-Agent-Lite | [run_dci.py](run_dci.py) | 已接入 macOS 和 Docker。302.AI 小样本的 24 条查询均未产出排名。 |
| 共享候选重排 | [run_rerank.py](run_rerank.py) | 已实现 BGE、Qwen3、NS-IR 和 OrLog，已核对 BM25 Top-50 候选池和原始顺序的基准输出。 |

ITLR 和 BoolDecomposed 使用标注中的查询分解。NS-IR 和 OrLog 使用中文模型和提示词适配。Base 全量排名可用 [summarize_zhquest_v3_base.py](summarize_zhquest_v3_base.py) 复算并汇总。冻结数据包需单独取得，模型权重下载到缓存，运行结果写入 `results/`。

## 运行测试

```bash
python -m pip install -r requirements-extended.txt
python -m unittest discover
```

在新检出的仓库中运行上述命令。依赖本地模型分词器或上游源码的测试按各自的前置条件运行。
