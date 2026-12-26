---
language:
- zh
task_categories:
- text-retrieval
configs:
- config_name: corpus
  data_files:
  - split: test
    path: corpus/test.parquet
- config_name: queries
  data_files:
  - split: test
    path: queries/test.parquet
- config_name: qrels
  data_files:
  - split: test
    path: qrels/test.parquet
- config_name: contrast_pairs
  data_files:
  - split: test
    path: contrast_pairs/test.parquet
---

# ZhQuest 3.4 · 中文组合逻辑检索

在同一语料库的 21,514 篇中文文档上评测 3,212 道图书与影视查询。仅含测试集。普通检索使用前三个配置，标注分解和对照评测使用扩展字段或第四个配置。文件指纹与数据版本见 [manifest.json](manifest.json)。

## 本地加载

在数据集上级目录运行。读取给模型的文本时显式选择列，查询和文档 ID 仅用于关联。

```python
from datasets import load_dataset

root = "./ZhQuest-3.4"
def read(name):
    return load_dataset(root, name, split="test")

corpus = read("corpus")
queries = read("queries")
qrels = read("qrels")
plain_queries = queries.select_columns(["id", "text"])
positive_qrels = qrels.filter(lambda row: row["score"] == 1)
pairs = read("contrast_pairs")
assert (len(corpus), len(queries), len(qrels), len(positive_qrels), len(pairs)) == (
    21514, 3212, 236402, 49633, 3858
)
```

## 四张表

除 `score` 为 int64 外，所有字段均为字符串。使用完整 ID 关联，文档 ID 为 Wikidata QID。

| 配置 | 字段与含义 |
| --- | --- |
| corpus | `id` 文档 ID，`title` 标题，`text` 正文 |
| queries | `id` 查询 ID，`text` 原始题面，`domain` 领域（book、film），`template_id` 逻辑模板（Q1–Q12），`ast_json` 原始逻辑树及正向原子题面 |
| qrels | `query-id` 查询 ID，`corpus-id` 文档 ID，`score` 整题判断（1 为 T，0 为 F）。每个题文对至多一条 |
| contrast_pairs | `pair_id` 题对 ID，`query_a` 与 `query_b` 两侧查询 ID，`contrast_type` 对照类型。每个无向题对只存一次 |

## 模型输入与逻辑结构

普通检索、智能体和自主解析方法只使用查询原文和文档标题、正文。全库检索保留 15 篇整体标注范围外文档。不得把模板、领域、逻辑树、标签或对照关系泄露给这些方法。

标注分解实验可额外解析 `json.loads(row["ast_json"])`，并与原始题面实验分开报告。叶子仅含 `op="ATOM"`、稳定标识 `atom` 和正向题面 `text`。AND、OR 使用 `left` 和 `right`，NOT 使用 `arg`。保留原树的括号和否定作用域。266 道 Q1 与 2,946 道组合题共引用 1,351 个不同原子。原子文本只用于分解，不能作为新增主查询计分。

## 评测

- 图书有 1,060 题，影视有 2,152 题。49,633 条正例构成相关文档集合，186,769 条显式负例用于识别已确认的翻转。未列出的题文对可能为未知、范围外、跨域或逐题排除，计分时保留原排名，按零增益处理，不能当作已确认 F。
- 建议报告 nDCG 和 Recall 在 10、50 的结果。Recall 分母是每题全部已标正例。记录请求深度、实际返回数和运行状态；未请求足够深度的指标标为不可用。
- 3,858 个题对覆盖 3,037 道查询。其中逻辑改变（logic）2,262 对，原子替换（replace）1,086 对，增删原子（add_remove）510 对。只使用登记的题对。各题对独立等权，甲乙顺序不代表正负。
- 对每个题对，取同一文档在两题上的显式判断分别为 1 和 0 的记录，两个方向都计入，共 51,262 条。不能使用正例集合的对称差。计算截断 pMRR@K 时，令 rT、rF 为该文档在相应两侧的名次，未进入 Top-K 取 K+1。单条得分为 `(rF - rT) / max(rT, rF)`。先在题对内平均，再在题对间平均。两侧都未命中时计零。按查询子集评测时只取两端均在子集内的题对。

## 来源和局限

语料取自中文维基百科的 C16 冻结正文，事实版本 C16-R2H，查询来源 C16-R2I。文档 ID 使用 Wikidata 标识。逐页修订来源保存在原始包的 `metadata/corpus_info.parquet`。本版保留原文和原始题文判断，合并逻辑结构与原子题面，并精简对照关系。

标注为既有标注、模型补核与人工裁定的混合结果。F 可包括冻结正文证据不足的判断，已标正例不保证穷尽。不能将其描述为纯人工标注或独立三人一致性结果。语料与新增标注的权利分别归各自权利人，公开再分发前需核实适用许可和署名要求。
