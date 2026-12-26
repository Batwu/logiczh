# LogiCoL 中文全量微调

在解压后的根目录执行命令。训练包带有中文训练集和代码，模型权重单独加载。仅用于训练，无需提供验证集或测试集。默认导出第 5 和第 10 轮权重，不使用测试集选模。

## 安装与自检

建议 Linux、Python 3.11、A100、BF16、PyTorch 2.8.0。以下示例使用 CUDA 12.8 的 PyTorch wheel。GPU 驱动、镜像和可用的 CUDA 工具链须兼容。使用其他镜像时先确认 PyTorch 能看到所需 GPU。ZeRO-3 合并权重需要额外的主机内存和临时磁盘空间，建议至少 64 GB 主机内存。仅做单卡训练时可以跳过 DeepSpeed。

```bash
sha256sum -c SHA256SUMS  # 仅解压包
python -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
DS_BUILD_OPS=0 pip install -r logicol/requirements.txt
python -m logicol.train --check-data
python -m unittest -v logicol.test_train
```

测试使用小型随机初始化的 Qwen3 和合成 token ID，以及实际中文样本的分组和标签。双进程测试需要 Gloo 本机通信。不会下载模型。

## 4B 双卡

```bash
export CUDA_VISIBLE_DEVICES=0,1
bash logicol/launch.sh --smoke-steps 3
bash logicol/launch.sh
```

先查看 outputs/logicol-4B-smoke/metrics.jsonl。试跑优先使用最大组，序列填充到 512，执行 3 次优化器更新且不保存权重。预热首步学习率为 0。检查后两步学习率、梯度范数、损失和 peak_reserved_GiB。峰值是各进程中最大的 PyTorch 峰值，驱动和通信库额外开销还需结合 nvidia-smi。试跑无法覆盖所有真实文档组合或导出峰值。正式运行从基础模型重新开始，输出到 outputs/logicol-4B。已存在的输出目录不会被覆盖，重复运行请另设 --output。

默认从 Qwen/Qwen3-Embedding-4B 加载。预下载后可为两条命令均添加 --model /models/Qwen3-Embedding-4B。默认使用 PyTorch SDPA，GPU 支持时会自动选择可用内核。已安装兼容 flash-attn 的环境可选 --attention flash_attention_2，建议只在 ZeRO-3 BF16 路径使用。

## 0.6B 和不同显存

```bash
CUDA_VISIBLE_DEVICES=0 SIZE=0.6B bash logicol/launch.sh --smoke-steps 3
CUDA_VISIBLE_DEVICES=0 SIZE=0.6B bash logicol/launch.sh
# 显存紧张时每次处理一组，累计两次梯度
CUDA_VISIBLE_DEVICES=0 SIZE=0.6B bash logicol/launch.sh --groups-per-device 1 --accumulation 2 --output outputs/small-lowmem
# 也可以切换为双卡 ZeRO-3
CUDA_VISIBLE_DEVICES=0,1 SIZE=0.6B GPUS=2 bash logicol/launch.sh --output outputs/small-dual
```

启动脚本对 4B 默认两卡各一组，对 0.6B 默认单卡两组。单卡使用 FP32 权重和 BF16 autocast，多卡使用 DeepSpeed ZeRO-3。若调整 GPUS，同步设置可见 GPU。梯度累积保持每次更新处理的组数，但不扩大单次对比学习的负例池。仍然超显存时可把 --max-length 降为 384 或 256，并记录实验条件变化。两种规模默认均开启非重入式梯度检查点，均全量更新，无 LoRA 和量化。

## 训练与恢复

默认固定随机种子 42、10 轮、AdamW、学习率 5e-6、25 步线性预热后恒定。可通过 --lr 1e-5 使用上游脚本的学习率。两卡每卡一组时每轮 114 步，共 1140 步。最后一个不完整分布式批次会用开头的组补齐。采样池固定，按轮打乱组顺序并为每条查询抽取一个正例。默认训练不额外保存优化器分片。

```bash
bash logicol/launch.sh --save-state --output outputs/run-a
bash logicol/launch.sh --resume outputs/run-a/state/epoch-5 --output outputs/run-b --save-state
```

恢复仅支持相同卡数、模型、分片策略、训练参数和数据，--epochs 表示总轮数。只加载可信的本地状态。保存优化器状态非常占空间，按 4B 模型每个保存点额外预留约 65 GB 或更多。评测时使用 epoch-5 或 epoch-10 导出的模型权重。retrieval.json 记录训练时的查询前缀、截断长度和池化设置。导出目录是基础编码器格式，请勿交给自动回退到均值池化的加载器。

## 在 C-SCIR（ZhQuest 3.4）上评测

将完整的 `epoch-N` 导出目录复制到统一实验仓库，准备好 C-SCIR 四表数据集并安装仓库根目录的 `requirements.txt`。本地缓存需包含同规模 Qwen3-Embedding 锁定版本的配置和分词器，准备方法见[复现指南](../REPRODUCE.md#logicol)。在仓库根目录运行以下命令。独立训练压缩包不含评测脚本。

```bash
python run_logicol_zhquest_v3.py --checkpoint outputs/logicol-0.6B/epoch-10 --device cuda
```

添加 `--per-template 1` 可先验证每种模板的一条查询，仍使用全部文档。4B 权重同样通过 `--checkpoint` 指定。请使用导出目录，勿传入 `state/epoch-N`。结果默认保存在 `results/zhquest-3.4-logicol-v2/`，按权重指纹和查询范围分开。

## 适配说明与实验口径

- 上游 [yanzhen4/LogiCoL](https://github.com/yanzhen4/LogiCoL/tree/c14edb2f772a7bddbbf0d8de493c705ed2675d80)，论文 [Shen et al., EMNLP 2025](https://aclanthology.org/2025.emnlp-main.608/)。logic.py 来自 utils/logic_utils.py，losses.py 取自 model/losses.py 和 utils/tensor_utils.py，删除无关分支并保护无有效对比项的空均值。data.py 和 objective.py 适配上游分组、掩码、跨卡汇总。用 torchrun 和 DeepSpeed 替换 Lightning 训练入口，不依赖上游硬编码路径。上游代码与数据的权利归原作者，未附加再分发授权。
- 按原子条件集合分组，组内保留完整有序查询，包括 A NOT B 与 B NOT A。随机重组用列表，避免重复键覆盖。alpha=0.5，混合组不计算逻辑约束。原子查询可重复出现在多个组中。当前数据含 990 条查询、14,650 篇文档、55,945 对正例。227 组中有 82 个逻辑组，1,187 个采样位置。原论文数据已经筛选并中文化，未重新标注或按集合运算重算 Gold。
- 使用 data/logicol/hybrid/train_zh_natural.jsonl 的 nl_query 和 documents，按 corpus.jsonl 的 idx 取标题和正文。qrels.jsonl 仅用于一致性验证。每组对比使用原代码的子集正例传播，互斥使用 strict 模式。逻辑关系基于有序原子与算符，保留上游关系判断规则。温度 0.1 沿用上游实际函数默认值。损失为 SupCon + 0.2 × subset + 0.1 × exclusion，后两者内部 scale 为 0.5，margin 分别为 0.2、0.1。只在组内建立逻辑关系，跨卡共享对比文档。用 --subset-weight 0 --exclusion-weight 0 可做保留子集正例传播的消融。
- Qwen3-Embedding 使用左填充、最后有效 token、L2 归一化。训练查询指令默认为通用中文维基实体检索任务的英文指令，可用 --instruction 修改或传入空字符串关闭。文档不加指令。评测时固定使用与同规模 Qwen3-Embedding 一致的指令 B 和 8192 token 上限。训练原值和推理参数分别记录在 `training_retrieval` 与 `retrieval`。
- 用 python -m logicol.pack 重新生成 dist/logicol-zh-train.zip。包里只包含训练必需数据和概况，完整语料构建记录在原工程 data/logicol/ 下。
