# ZhQuest 3.4 四表发布规范

[发布目录](data/releases/C-SCIR/) · [数据卡](data/releases/C-SCIR/README.md) · [校验清单](data/releases/C-SCIR/manifest.json) · [构建与验证工具](zhquest_release.py)

本版对应 `data/raw/MTEB-3.4.zip` 的 Wikidata QID 修订版，SHA-256 为 `b35175b488ac977ce725e87ffddc1d9b95c9547f37d724c0b6e600810e2ef742`。同名旧包使用带领域前缀的文档 ID。构建器锁定新版指纹，避免同名覆盖导致实验不可复现。

## 1. 文件与字段

发布包只包含以下六个文件。四个配置均为 `test` 分割，除 `score` 为 int64 外，所有列均为非空字符串。

| 路径 | 行数 | 字段和约束 |
| --- | ---: | --- |
| `corpus/test.parquet` | 21,514 | `id` 为全局唯一的 Wikidata QID，如 `Q300356`。`title` 标题，`text` 正文 |
| `queries/test.parquet` | 3,212 | `id` 查询主键，`text` 自然语言原题，`domain` 领域（book 或 film），`template_id` 逻辑模板 Q1–Q12，`ast_json` 序列化逻辑树 |
| `qrels/test.parquet` | 236,402 | `query-id` 与 `corpus-id` 分别引用前两表，组合唯一。`score` 取 1（整题判 T）或 0（整题判 F） |
| `contrast_pairs/test.parquet` | 3,858 | `pair_id` 题对主键，`query_a` 和 `query_b` 指向不同的同域查询，`contrast_type` 说明变化类型。无向边唯一 |
| `README.md` | | 数据卡声明四个加载配置、使用示例、来源和评测协议 |
| `manifest.json` | | 数据版本、格式与评测版本、分割、标注方式、原始包指纹、各文件摘要和表行数 |

原始包和本地 ZIP 归档均独立于发布目录。仓库保存四表、数据卡与清单。打包采用文件白名单，避免附带缓存、权重、运行结果或内部标注材料。数据为混合标注。公开分发前须核实正文与新增标注的许可和署名条件，原始包中保留逐篇修订来源。

## 2. 逻辑结构和模型输入

标准检索仅使用 `corpus`、`queries` 的标准列，关联用 ID 不作为提示词。标注分解方法可按协议额外使用 `ast_json`。解析后叶子只含 `op`、`atom`、`text` 三个键。以下展示解码后的结构，ID 和文字为示例。

```json
{
  "op": "AND",
  "left": {"op": "ATOM", "atom": "a", "text": "哪些电影是由张艺谋执导的？"},
  "right": {"op": "NOT", "arg": {"op": "ATOM", "atom": "b", "text": "哪些电影有巩俐参演？"}}
}
```

- AND 和 OR 使用 `left`、`right`，NOT 使用 `arg`。保留原顺序和嵌套。逻辑表达式、叶子路径、原子数量、深度、运算符及否定作用域均由树派生。
- 以稳定的 `atom` 关联正向原子题面。1,347 条来自原子查询表，另 4 条来自仅用于 Q1 的原题。已有 262 条重叠题面逐字一致。共 1,351 个原子，8,227 次引用。否定只由树表达。
- 不发布属性编号、属性值、紧凑表示或源码中的旧模板。ITLR、BoolDecomposed、Set-Comp LSR 和递归 LAO 直接读取叶子 `text`，编码器按各自设置添加查询前缀。
- ITLR 按原始 NOT 作用域和嵌套打分。[集合转换](zhquest/data/annotations.py)只用于采用 DIFF 的方法。Q9 排除两个条件的并集，Q10 排除交集。3.4 中 Q2 有 312 条，Q3/Q4/Q8/Q9 共 1,176 条。原子查询是分解输入，不追加至主评测查询。

## 3. 评测与对照

主查询包括 1,060 道图书题及 2,152 道影视题。保留 49,633 个正例及 186,769 个显式负例。只有 `score == 1` 进入相关集合，每题至少一条正例。172 题没有显式负例。未收录的题文对保持原名次，按零增益计分，不作为确定负例。

同一查询内，正例集合与显式负例集合的笛卡尔积给出 2,806,158 个文档对，覆盖 3,040 题。没有显式负例的 172 题中，Q6 占 115 题，Q3 占 57 题。PairAcc@50 与 Pair Coverage@50 只在适用查询上等权平均。文档对直接从 `qrels` 派生，无需新增发布表。具体计算见[同一查询的正负文档配对](ARCHITECTURE.md#同一查询的正负文档配对)。

跨查询对照使用 `contrast_pairs`。每条登记边独立计分，不保留对照组 ID 或组宏平均。甲乙顺序取自原包，不能用甲乙位置代替正负方向。按题对类别、两侧模板或是否涉及 Q1 筛选，只有两端都在预定查询集合中的边参与该子集评测。

评测层以 `pair_id` 关联发布表，在每个运行的 [`per_pair.csv`](ARCHITECTURE.md#逐对照关系明细) 中按排名路径保存题对两端、类别、见证数与单独指标。该文件由排名和现有四表生成，发布包无需变更。

| 类型 | 条件变化 | 题对 | 确定翻转记录 |
| --- | --- | ---: | ---: |
| logic | 同原子改逻辑 | 2,262 | 42,445 |
| replace | 替换一个原子 | 1,086 | 5,859 |
| add_remove | 增删一个原子 | 510 | 2,958 |
| 合计 | 覆盖 3,037 道查询 | 3,858 | 51,262 |

以 T、F 表示各查询的显式正例和负例。对每条登记边 A、B，从 T(A) 与 F(B) 的交集、T(B) 与 F(A) 的交集恢复 `(pair_id, corpus_id, true_query_id, false_query_id)`。3.4 的正例对称差比确定翻转多 10,917 条，不能代替上述交集。

按项目 [pMRR 函数](zhquest/evaluation/contrast.py)计算单条 `(rF - rT) / max(rT, rF)`。名次从 1 开始，未进 Top-K 取 K+1。两侧均未命中时得 0，仍计入分母。先在题对内平均，再让每个题对等权参与总平均。报告参与题对、见证数量与至少一侧命中比例。ABSeeker 从数据层获取已验证的题对和见证。

Positive Hit@50 和 Negative Hit@50 分别计算见证文档在明确正例侧和明确负例侧进入前 50 位的比例。两项均与 Coverage@50 共用全部适用见证作为分母。正负方向来自逐文档的 qrels 判断，可由现有四表和保存的运行结果离线复算。

主表按实际请求深度计算 nDCG@10/50、Recall@10/50 和 PairAcc@50，可附 MRR@10、MAP@100、Recall@100/1000 和 pMRR、Coverage@10/50/1000。未请求足够深度的指标标为不可用。按领域、模板、原子或组合、含否定与否和逻辑树深度做分组。3.4 未提供旧版推断 FALSE 的标注来源，不能由含否定推断。候选变化、执行失败与成本依赖[运行记录](ARCHITECTURE.md)，不属于发布表。

## 4. 构建、打包与验证

在仓库根目录执行。校验已提交的发布目录无需原始 ZIP。构建时提供上方指纹对应的完整原包，并以仓库内的数据卡为模板。使用新目录防止覆盖其他发布版本。

```bash
python zhquest_release.py
python zhquest_release.py --build data/raw/MTEB-3.4.zip --output dist/rebuilt/C-SCIR
python zhquest_release.py --zip dist/C-SCIR.zip
python -m unittest -v test_zhquest_release
```

构建时校验原包与包内全部 14 个文件。语料、qrels 直接逐字节复制。查询和题对投影后逐字段回读，去掉叶子新增的题面后与全部原始 AST 比较。用发布表重建的 51,262 条见证须与原始见证表逐条相等。重建相同二进制文件建议使用 PyArrow 26.0.0。

MTEB 集成检查独立于模型实验环境。以下为已验证的版本组合，可在单独的 Python 3.12 环境中运行。

```bash
python -m pip install mteb==2.28.18 datasets==3.6.0 pyarrow==26.0.0
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python zhquest_release.py --mteb
```

该检查使用 MTEB 的 `RetrievalDatasetLoader` 加载三表，核对每一行及所有 0/1 判断，另用 Hugging Face Datasets 读取题对配置。用人为构造的已知排序验证全部 3,212 题的 nDCG 和 Recall 在 10、50 的 12,848 个数值。这是格式及计分兼容性检查，不是检索模型的成绩。各实验入口均使用同一份四表数据，由[数据层](zhquest/data/dataset.py)分离文本、可选标注和评测标签。
