# Search-R1 on ZhQuest v3

This repository contains the Search-R1 runner and the paired single-pass retrievers for the ZhQuest v3 ranking experiment.

## Setup

Use a Python environment with PyTorch CUDA support and an NVIDIA GPU that supports BF16. Install the PyTorch wheel for the server's CUDA environment, then install the project dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
```

Obtain the frozen `zhquest-v3-mteb-test-unreviewed-20261129.zip` dataset separately and place it in the repository root. Its SHA-256 is `ed2089f03d9aab7dc1764866cb7bb15958dd23b68900f923da95139c689b0aab`. The runner validates the archive manifest and uses all 21,514 documents and 3,222 main test queries.

Check out the official source at the pinned revision.

```bash
upstream=external/Search-R1-598e61bd1d36895726d28a8d06b3a15bed19f5d3
mkdir -p external
git clone https://github.com/PeterGriffinJin/Search-R1.git "$upstream"
git -C "$upstream" checkout --detach 598e61bd1d36895726d28a8d06b3a15bed19f5d3
python -m unittest test_search_r1 test_experiment
```

The runner checks the official `infer.py` digest and downloads the official `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo` checkpoint at revision `713cbe32f48a45a855da9cd09a0d980c2e3166e6`. Dense retriever revisions are pinned in [models.lock.json](models.lock.json). Model weights are stored in the Hugging Face cache. Use `--offline` after the required models are cached.

## CUDA runs

```bash
# Two queries per template. Uses BM25 to verify the complete inference pipeline.
python run_search_r1.py --device cuda --per-template 2 --systems bm25

# All 3,222 queries with each configured Base retriever.
python run_search_r1.py --device cuda
```

Choose individual backends with `--systems` (`bm25`, `bge-small`, `bge-large`, `qwen3-0.6b`, `qwen3-4b`, `qwen3-8b`). On a multi-GPU server, use `--device cuda:0 --retriever-device cuda:1` to put the generator and dense retriever on different GPUs.

The generator uses the full BF16 weights and greedy decoding. A search returns three documents and a rollout allows four actions, including invalid actions. After the fourth action, the runner scores the collected documents in first-seen order with duplicates removed. Each query is paired with one retrieval on its original text using the same backend. The report contains nDCG@10, Recall@10, MRR@10, ranking files and per-query traces. The dataset's candidate relevance labels are provisional.

Full results are written to `results/zhquest-v3-search-r1-v1/`. The two-query-per-template run uses its own output directory with the suffix `-smoke-2-per-template`.
