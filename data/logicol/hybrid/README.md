# LogiCoL 中文训练集

本目录随 Git 仓库和 `logicol-zh-train-v3.zip` 提供。使用 [LogiCoL 作者发布的 QUEST+Variants](https://github.com/yanzhen4/LogiCoL) 训练拆分中的 990 条动植物查询及其正例。C-SCIR 影视和图书数据只用于评测，训练时无需下载。

## 从现成数据复现实验

在仓库根目录或独立压缩包的解压根目录按[训练指南](../../../logicol/README.md)安装依赖。使用压缩包时先执行 `sha256sum -c SHA256SUMS`。两种方式都可直接运行以下命令。

```bash
python -m logicol.train --check-data
# 4B 双卡
CUDA_VISIBLE_DEVICES=0,1 bash logicol/launch.sh
# 0.6B 单卡，可单独运行
CUDA_VISIBLE_DEVICES=0 SIZE=0.6B bash logicol/launch.sh
```

自检只读取训练数据和配置，无需 GPU 或模型权重。默认 α=0.5、随机种子 42，预计有 227 组、82 个逻辑组、1,187 个采样位置，覆盖全部 990 条查询。每条查询采样一篇正例，按子集关系传播，完整正例纠正（Flip）默认关闭。训练输出位于 `outputs/logicol-v3/<size>/`。

## 文件和字段

三个 JSONL 文件均为 UTF-8，每行一个对象。保持文件内容、行顺序和文档列表顺序不变，以便复现随机采样。

| 文件 | 数量 | 字段与用途 |
|---|---:|---|
| `train_zh_natural.jsonl` | 990 | `query_id` 标识查询，`nl_query` 是模型输入，`queries` 和 `operators` 保存有序原子条件和运算符，`documents` 是可采样的正例 ID 列表。 |
| `corpus.jsonl` | 14,650 | `idx` 为文档 ID，`title`、换行与 `text` 拼接为模型输入，`source` 标记文档来源。 |
| `qrels.jsonl` | 55,945 | `query_id` 与 `doc_id` 连接前两表，`score` 均为 1。用于核对正例集合，不含显式负例。 |
| `stats.json` | 1 份 | 查询模板、文档来源、标注映射和翻译处理统计。 |

`source_line` 是英文训练文件从 1 开始的行号，`queries_en`、`nl_query_en` 和 `nl_query_template` 保留原文及中文模板，均不直接送入模型。`AND NOT` 表示 `(A AND B) NOT C`。保留条件的方向，例如 `A NOT B` 与 `B NOT A` 分开训练。

## 数据版本与标注

源查询文件为 `quest_train_withVarients.jsonl`，共 6,162 行，SHA256 为 `be28182dc2779bfeffedc122dd7f505b82eb7d3f4a6f77b6149282e31c19dff1`。排除影视、文学等领域后，将选中的动植物查询译为中文检索短语或问句，保留原有运算顺序和正例。中文维基文档沿用 QID，缺页机译文档沿用原 QUEST ID。原先选中的 55,956 条正例关系中有 11 条映射到重复的查询文档对，现有训练集包含 55,945 个唯一正例对。保留原有标注重叠，不依据逻辑关系补标或删例。

每个权重目录的 `run.json` 中，`signature.data_sha256` 按查询、语料、标注的顺序计算。以下命令可在根目录复核，macOS 可将 `sha256sum` 替换为 `shasum -a 256`。

```bash
(cd data/logicol/hybrid && cat train_zh_natural.jsonl corpus.jsonl qrels.jsonl | sha256sum)
# 052311be53627f57a3b0c132d3ef2d4f055719550c3d3e0438ccf16ebb4a3021
```

## 来源与已知限制

4,685 篇文档来自中文维基百科（`zhwiki`）。另有 9,965 篇译自 `quest_text_w_id_withVarients.jsonl` 中的英文正文（`quest_en_mt`），包括 9,961 篇中文快照缺页、2 篇英文消歧和 2 篇英文未解析文档。机译文档保留英文标题或拉丁学名。中文页面与英文原文可能存在内容差异。

英文正文清理引用标记、图片等后分句翻译。模型为 Argos Translate English–Chinese 1.9（OPUS-MT，https://argos-net.com/v1/translate-en_zh-1_9.argosmodel ），推理采用 CTranslate2 CPU int8、beam_size=1。针对生物地理学中特有分布的表达做二次翻译。对常见分类学句式和保护等级做规则校正，尽量保留原学名、数字和引文。机器翻译可能误译物种、地名、分类和分布，部分片段保留英文，未逐句人工校审。建议在比较实验中记录训练语料来源，分开报告原生页和机译页的表现。

模型说明署名 Jörg Tiedemann and Santhosh Thottingal (2020), OPUS-MT — Building open translation services for the World, EAMT. 原模型许可为 CC BY 4.0（https://creativecommons.org/licenses/by/4.0/ ）。原始数据和维基内容分别沿用其来源的许可和署名要求，未变更其授权。

本目录提供固定的中文训练输入。重新抓取维基、翻译或重建原始映射所需的快照、工具及中间文件留在数据制备环境中，复现模型训练无需执行这些步骤。
