# LogiCoL 中文全量微调

在解压后的根目录执行命令。训练包带有中文训练集和代码，模型权重单独加载。仅用于训练，无需提供验证集或测试集。默认导出第 5 和第 10 轮权重。正式评测预先固定第 10 轮，不使用测试集选模。

## 默认输入与输出

训练从 `experiment.json` 读取同规模 Qwen3-Embedding 的模型标识、池化方式和 8192 token 上限。模型和分词器共用 `models.lock.json` 中的版本。可用 `--revision` 覆盖 Hub 版本，或用 `--model` 指定本地目录。自定义模型不会套用其他模型的版本号。更换分词器或模型结构后，现有评测入口仍会检查与锁定基座的兼容性。

训练语料为动植物领域的维基百科文本。4B 和 0.6B 默认使用训练指令 C。

> Given a Chinese search query, retrieve Wikipedia articles about entities that satisfy all logical conditions expressed in the query.

查询模板为 `Instruct: {C}\nQuery:{query}`，`Query:` 后直接接查询。用 `--instruction "其他指令"` 替换训练指令，或传入 `--instruction ""` 关闭前缀。文档保留标题、换行与正文的首尾空白。两侧均添加分词器定义的特殊 token，使用左填充、最后有效 token 池化和 FP32 L2 归一化。

新训练写入 `outputs/logicol-v3/0.6B/` 或 `outputs/logicol-v3/4B/`，试跑目录增加 `-smoke` 后缀。已有目录不会被覆盖，重复运行请用 `--output` 指定新目录。历史模型仍可从原路径评测。

## 有效 batch

[LogiCoL 论文](https://aclanthology.org/2025.emnlp-main.608.pdf)第 4.3 节报告平均有效 batch 为 16，Limitations 一节写为 32。两处未说明如何换算。这里以约 16 对查询与采样文档为目标。当前数据有 1,187 个采样位置和 227 个组，每批取 3 个完整组，约 15.69 对，即约 31.38 条编码文本。

默认单卡处理 3 组，双卡轮流按 2+1 和 1+2 分配，三卡及以上每卡 1 组。指定 `--groups-per-device N` 后固定每卡 N 组。所有卡共享当前微批次的对比文档。默认 `--accumulation 1`，增加梯度累积只增加每次更新的样本量，不会扩大单次对比池。ZeRO-3 自动分组时每卡的一份变长输入按一个微批次计。`run.json` 的 `sampler` 记录全局组数和估算对数，`metrics.jsonl` 的 `pairs_in_update` 记录每次成功更新的实际对数，包含补齐位置。

## 安装与自检

建议 Linux、Python 3.11、A100、BF16、PyTorch 2.8.0。以下示例使用 CUDA 12.8 的 PyTorch wheel。GPU 驱动、镜像和可用的 CUDA 工具链须兼容。使用其他镜像时先确认 PyTorch 能看到所需 GPU。ZeRO-3 合并权重需要额外的主机内存和临时磁盘空间，建议至少 64 GB 主机内存。仅做单卡训练时可以跳过 DeepSpeed。

```bash
sha256sum -c SHA256SUMS  # 仅解压包
python -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
DS_BUILD_OPS=0 pip install -r logicol/requirements.txt
python -m logicol.train --check-data
```

仓库和独立训练包都包含[中文训练集及复现说明](../data/logicol/hybrid/README.md)。自检应显示 990 条查询、14,650 篇文档和 55,945 对正例。训练无需 C-SCIR 评测数据。首次运行需能下载锁定的基座模型和分词器，离线运行可用 `--model` 指定对应的本地快照。

## 4B 双卡

```bash
export CUDA_VISIBLE_DEVICES=0,1
bash logicol/launch.sh --smoke-steps 3
bash logicol/launch.sh
```

先查看 `outputs/logicol-v3/4B-smoke/metrics.jsonl`。试跑优先使用最大组，将全部序列填充到指定上限，默认 8192，执行 3 次优化器更新且不保存权重。预热首步学习率为 0。检查后两步学习率、梯度范数、损失和 peak_reserved_GiB。峰值是各进程中最大的 PyTorch 峰值，驱动和通信库额外开销还需结合 nvidia-smi。正式运行从基础模型重新开始，动态填充到批内最长序列。试跑无法覆盖导出峰值。

默认从 Qwen/Qwen3-Embedding-4B 加载。预下载后可为两条命令均添加 --model /models/Qwen3-Embedding-4B。默认使用 PyTorch SDPA，GPU 支持时会自动选择可用内核。已安装兼容 flash-attn 的环境可选 --attention flash_attention_2，建议只在 ZeRO-3 BF16 路径使用。

## 0.6B 和不同显存

```bash
CUDA_VISIBLE_DEVICES=0 SIZE=0.6B bash logicol/launch.sh --smoke-steps 3
CUDA_VISIBLE_DEVICES=0 SIZE=0.6B bash logicol/launch.sh
# 显存紧张时每次处理一组，累计三次梯度，对比池会缩小
CUDA_VISIBLE_DEVICES=0 SIZE=0.6B bash logicol/launch.sh --groups-per-device 1 --accumulation 3 --output outputs/logicol-v3/small-lowmem
# 也可以切换为双卡 ZeRO-3
CUDA_VISIBLE_DEVICES=0,1 SIZE=0.6B GPUS=2 bash logicol/launch.sh --output outputs/small-dual
```

启动脚本对 4B 默认双卡，对 0.6B 默认单卡。若调整 GPUS，同步设置可见 GPU。8192 token 训练的显存需求较高，超显存时可显式指定 `--max-length 4096` 或 `--max-length 2048`，并记录与推理上限的差异。两种规模默认均开启非重入式梯度检查点，均全量更新，无 LoRA 和量化。

### 混合精度

普通单卡训练保留 FP32 权重，在原生支持 BF16 的 CUDA 设备上使用 BF16 autocast。其他 CUDA 设备自动使用 FP16 autocast 和动态梯度缩放，`run.json` 中会记录 `amp_dtype=float16`。若梯度溢出，训练器降低缩放系数，重新采样同一批正例并重跑整个梯度累积窗口。只有更新成功后才推进学习率和记录步数。多卡训练使用 DeepSpeed ZeRO-3，所有 ZeRO-3 运行均要求原生 BF16 支持。

### 完整正例纠正（Flip）

默认关闭完整正例纠正，保留上游的子集正例传播。每条查询抽取一篇文档，查询与文档的正例掩码为 `I + subset.T`。例如，组内 A AND B 的采样正例也作为 A 的正例。

使用 `--flip-false-negative-full` 可额外开启 Flip，`--no-flip-false-negative-full` 显式关闭。开启后，若本卡当前微批次中其他位置的文档也属于该查询的 `documents`，这些位置会从负例改为正例。纠正范围可以跨组，但不跨卡或跨微批次。重复文档保留各自的位置。子集与互斥约束矩阵保持不变。

```bash
CUDA_VISIBLE_DEVICES=0 SIZE=0.6B bash logicol/launch.sh \
  --flip-false-negative-full \
  --output outputs/logicol-v3/0.6B-flip
```

## 训练与恢复

默认固定随机种子 42、10 轮、AdamW、学习率 5e-6、25 步线性预热后恒定。可通过 --lr 1e-5 使用上游脚本的学习率。单卡和双卡默认每轮 76 步，共 760 步。最后一个不完整分布式批次会用开头的组补齐。采样池固定，按轮打乱组顺序并为每条查询抽取一个正例。默认训练不额外保存优化器分片。

```bash
bash logicol/launch.sh --save-state --output outputs/run-a
bash logicol/launch.sh --resume outputs/run-a/state/epoch-5 --output outputs/run-b --save-state
```

恢复仅支持相同卡数、模型、分片策略、训练参数和数据，--epochs 表示总轮数。恢复时须保持 Flip 开关和混合精度一致。FP16 的 `--save-state` 会同时保存梯度缩放器状态。恢复旧版断点时需按原 `run.json` 还原指令、长度、每卡组数和 Flip 开关等设置。旧版 v2 默认训练需通过 `--instruction` 传入原指令 B，并显式添加 `--flip-false-negative-full`。旧断点若缺少 Hub 版本记录，会提示并沿用当前锁定版本，无法从断点核验旧版分词器。只加载可信的本地状态。保存优化器状态非常占空间，按 4B 模型每个保存点额外预留约 65 GB 或更多。正式评测使用 `epoch-10` 导出的模型权重。`retrieval.json` 记录训练时的查询前缀、截断长度和池化设置。导出目录是基础编码器格式，请勿交给自动回退到均值池化的加载器。

每次导出都将训练根目录的 `run.json` 原样复制到 `epoch-N/`，便于在另一台机器上核对基座版本、Flip、损失权重、采样设置与训练数据 SHA256。旧权重目录仍可直接评测。

## 在 C-SCIR（ZhQuest 3.4）上评测

将完整的 `epoch-N` 导出目录复制到统一实验仓库，准备好 C-SCIR 四表数据集并安装仓库根目录的 `requirements.txt`。本地缓存需包含同规模 Qwen3-Embedding 锁定版本的配置和分词器，准备方法见[复现指南](../REPRODUCE.md#logicol)。在仓库根目录运行以下命令。独立训练压缩包不含评测脚本。

```bash
python run_logicol_zhquest_v3.py --checkpoint outputs/logicol-v3/4B/epoch-10 --device cuda
```

添加 `--per-template 1` 可先验证每种模板的一条查询，仍使用全部文档。0.6B 权重同样通过 `--checkpoint` 指定。请使用导出目录，勿传入 `state/epoch-N`。结果默认保存在 `results/zhquest-3.4-logicol-v2/`，按权重指纹和查询范围分开。

## 适配说明与实验口径

- 上游 [yanzhen4/LogiCoL](https://github.com/yanzhen4/LogiCoL/tree/c14edb2f772a7bddbbf0d8de493c705ed2675d80)，论文 [Shen et al., EMNLP 2025](https://aclanthology.org/2025.emnlp-main.608/)。logic.py 来自 utils/logic_utils.py，losses.py 取自 model/losses.py 和 utils/tensor_utils.py，删除无关分支并保护无有效对比项的空均值。data.py 和 objective.py 适配上游分组、掩码、跨卡汇总。用 torchrun 和 DeepSpeed 替换 Lightning 训练入口，不依赖上游硬编码路径。上游代码与数据的权利归原作者，未附加再分发授权。
- 按原子条件集合分组，组内保留完整有序查询，包括 A NOT B 与 B NOT A。随机重组用列表，避免重复键覆盖。alpha=0.5，混合组不计算逻辑约束。原子查询可重复出现在多个组中。当前数据含 990 条查询、14,650 篇文档、55,945 对正例。227 组中有 82 个逻辑组，1,187 个采样位置。原论文数据已经筛选并中文化，未重新标注或按集合运算重算 Gold。
- 使用 data/logicol/hybrid/train_zh_natural.jsonl 的 nl_query 和 documents，按 corpus.jsonl 的 idx 取标题和正文。qrels.jsonl 仅用于一致性验证。每组对比使用原代码的子集正例传播，互斥使用 strict 模式。逻辑关系基于有序原子与算符，保留上游关系判断规则。温度 0.1 沿用上游实际函数默认值。损失为 SupCon + 0.2 × subset + 0.1 × exclusion，后两者内部 scale 为 0.5，margin 分别为 0.2、0.1。只在组内建立逻辑关系，跨卡共享对比文档。用 --subset-weight 0 --exclusion-weight 0 可做保留子集正例传播的消融。
- 按默认分组（α=0.5，seed=42）统计，82 个逻辑组有 690 条有向子集关系，其中 570 条的标注正例未完全体现包含关系。未标注的文档不能直接视为显式负例。295 对互斥查询中有 3 对共享正例，涉及 6 篇文档。回查原始 QUEST + Variants 可见相同重叠。保留所有标注与逻辑约束，不据此补标、删样本或屏蔽关系。
- 温度可通过 `--temperature` 覆盖。文档不加指令。评测时固定使用与同规模 Qwen3-Embedding 一致的指令 B 和 8192 token 上限。训练原值和推理参数分别记录在 `training_retrieval` 与 `retrieval`。
- 在仓库根目录执行 `python -m logicol.pack` 生成 `dist/logicol-zh-train-v3.zip`。包内包含训练代码、配置、版本锁、训练数据和 `SHA256SUMS`。请解压至空目录后从安装与自检步骤开始。
