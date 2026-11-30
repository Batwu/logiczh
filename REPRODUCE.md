# Reproduction on ZhQuest v3

This repository contains Search-R1, DCI-Agent-Lite and the single-pass Base retrievers for the ZhQuest v3 ranking experiment.

## Search-R1 setup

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

## DCI-Agent-Lite

The host adapter requires Python, NumPy and PyArrow from `requirements.txt`. DCI inference uses the official OpenAI model over the API. On macOS the runner defaults to the native Seatbelt backend.

Place the same frozen ZhQuest v3 archive in the repository root. Pin the upstream sources.

```bash
dci_rev=271f37e71f053bf0c99c05ce6d2fb53b841d922e
pi_rev=a6be5eb4cce278de31ac05792af3dfc0883215dc
dci_dir="external/DCI-Agent-Lite-$dci_rev"
pi_dir="external/pi-mono-$pi_rev"
mkdir -p external
git clone https://github.com/DCI-Agent/DCI-Agent-Lite.git "$dci_dir"
git -C "$dci_dir" checkout --detach "$dci_rev"
git clone https://github.com/jdf-prog/pi-mono.git "$pi_dir"
git -C "$pi_dir" checkout --detach "$pi_rev"
```

### Native macOS

Install `uv`, Node.js 20 or later with npm, and ripgrep. Keep `uv`, `node` and `rg` on PATH when running the adapter.

```bash
brew install uv node ripgrep
UV_PROJECT_ENVIRONMENT="$PWD/.cache/dci/native-python" \
  uv sync --project "$dci_dir" --locked --no-dev --no-editable --python "$(command -v python)"
(
  cd "$pi_dir"
  HUSKY=0 npm ci
  npm run build --workspace packages/tui
  (cd packages/ai && ../../node_modules/.bin/tsgo -p tsconfig.build.json)
  npm run build --workspace packages/agent
  npm run build --workspace packages/coding-agent
)

# Select the shared 24 queries and verify real file access under Seatbelt.
python run_dci.py --backend macos --per-template 2 --verify-sandbox

# Set OPENAI_API_KEY in the environment before running model inference.
python run_dci.py --backend macos --per-template 2
python run_dci.py --backend macos
```

The Pi build uses the model catalog from the pinned revision. Each official DCI/Pi process tree can read the exported corpus, upstream runtime and system dependencies. It can write to its individual run directory. Offline verification checks corpus reads, rejection of corpus writes, and rejection of reads of the actual qrels and source archive, including through a symlink. The 90-minute timeout stops the native process group.

### Container backend

Docker with BuildKit can run the same official IR entry point with a read-only corpus mount. Use the source paths set above.

```bash
docker buildx build --load -t zhquest-dci:fixed -f Dockerfile.dci \
  --build-context "pi=$pi_dir" --build-arg "DCI_REVISION=$dci_rev" \
  --build-arg "PI_REVISION=$pi_rev" "$dci_dir"
```

Set `OPENAI_API_KEY` in the process environment before requesting model inference.

```bash
# Export the corpus and the shared 24-query selection. Runs offline.
python run_dci.py --backend docker --per-template 2 --prepare-only

# Run the same 24 queries as Search-R1.
python run_dci.py --backend docker --per-template 2

# Run all 3,222 canonical queries.
python run_dci.py --backend docker
```

[The DCI configuration](experiment_zhquest_v3_dci.json) uses the official BRIGHT IR entry point, `gpt-5.4-nano`, high reasoning, level3, `read,bash`, and 300 turns. The host runs four queries concurrently with a 90-minute limit per query. The corpus hint describes the Chinese UTF-8 files and asks the model to satisfy all applicable query constraints. Completed runs and runs ending at a budget limit are reused when the same command is rerun. Launcher and agent errors are retried in a new attempt directory.

The evaluator takes at most 20 distinct valid file paths from the final ranked list, maps them to QIDs and applies the shared nDCG@10, Recall@10 and MRR@10 functions. Queries with no valid final ranking contribute zero. Gold labels stay with the host evaluator. Native outputs use `results/zhquest-v3-dci-macos-v1/` and container outputs use `results/zhquest-v3-dci-v1/`. The 24-query run uses the suffix `-smoke-2-per-template`.

## Extended Chinese Base

`experiment_zhquest_v3_extended.json` extends the existing ZhQuest v3 configuration with six systems and uses its own result directory. Model revisions are recorded in `models.lock.json`. Install the optional dependencies in the experiment environment.

```bash
python -m pip install -r requirements-extended.txt
python run_experiment.py --config experiment_zhquest_v3_extended.json --device cuda \
  --systems bge-m3-sparse bge-m3-dense bge-m3-colbert bge-base m-e5-large-instruct gte-qwen2-1.5b
```

Add `--benchmark 8` for a short document-encoding check, or `--download-only` to populate the pinned model cache. FlagEmbedding supplies all three BGE-M3 heads with the same 8,192-token limit. Sparse uses lexical dot products, Dense uses normalized dot products, and ColBERT uses the official mean of per-query-token MaxSim scores. ColBERT scores the full collection in blocks and can take substantially longer than the other modes. BGE-base uses CLS pooling, multilingual E5 uses masked mean pooling, and GTE uses last-token pooling with the author's pinned non-causal model implementation.

### BGE-M3 full-corpus smoke run and resume

```bash
# Score the first 128 documents, then pause at the committed checkpoint.
python run_experiment.py --config experiment_zhquest_v3_extended.json --device mps \
  --systems bge-m3-sparse bge-m3-dense bge-m3-colbert \
  --m3-smoke-per-template 1 --m3-max-new-shards 1

# Same sampled queries over the full corpus, resumed from that checkpoint.
python run_experiment.py --config experiment_zhquest_v3_extended.json --device mps \
  --systems bge-m3-sparse bge-m3-dense bge-m3-colbert --m3-smoke-per-template 1
```

The smoke run uses the same 12 canonical queries for all three modes. It scores all 21,514 documents, compares sampled scores with BGE-M3 reference scoring, and checks the exported Top-1,000 ranks and scores. Timings are available per mode in the smoke metrics. Scoring uses float32 and model encoding uses float16 on GPU. The checkpoint commits each 128-document shard after its scores have been flushed. Resume with the same mode set, weights, device, encoding batch size and code. Run one writer per document-cache and checkpoint directory.

Start the full 3,222-query run manually after the smoke run exits. The full run reuses the model's document representations when the cache signature matches. If interrupted, rerun the same command to resume. The summary refresh runs after a successful exit.

```bash
.venv/bin/python run_experiment.py --config experiment_zhquest_v3_extended.json \
  --systems bge-m3-sparse bge-m3-dense bge-m3-colbert --device mps --offline && \
  .venv/bin/python summarize_zhquest_v3_base.py
```

## Unified Base results

Run `python summarize_zhquest_v3_base.py` after Base jobs finish. It reads completed runs from both ZhQuest v3 Base directories and writes `results/zhquest-v3-base-unified-v1/{RESULTS.md,comparison.csv,audit.json}`. It checks the frozen archive and manifest, complete canonical query coverage, Top-1,000 rankings, and the six metrics and all groups recomputed from the rankings. Pending and benchmark-only systems are listed separately. When both directories have validated results for a system, the extended directory takes precedence and both sources are recorded.
