# Reproduction on ZhQuest v3

See the [method index](README.md) for the entry points and experiment status. All runners use the same frozen ZhQuest v3 dataset. Place `zhquest-v3-mteb-test-unreviewed-20261129.zip` in the repository root. Its SHA-256 is `ed2089f03d9aab7dc1764866cb7bb15958dd23b68900f923da95139c689b0aab`. The runners validate the archive manifest and use all 21,514 documents and 3,222 canonical test queries for full runs. The dataset's candidate relevance labels are provisional.

## Original Base retrieval

Install `requirements.txt` in a Python virtual environment. The original configuration includes BM25, BGE-small, BGE-large and three Qwen3-Embedding sizes.

```bash
python run_experiment.py --config experiment_zhquest_v3.json --systems bm25 --device cpu
python run_experiment.py --config experiment_zhquest_v3.json --device cuda
```

Runs write metrics and Top-1,000 rankings to `results/zhquest-v3-base-bge512-qwen8192-v1/`. Install the PyTorch build for your CUDA environment before running dense models on CUDA. On Apple Silicon, choose `--device mps` for dense encoders that fit in memory.

## Search-R1 setup

Use a Python environment with PyTorch CUDA support. The default BF16 run requires a GPU with native BF16 support. The FP16 option below supports GPUs such as the V100 with a compatible PyTorch CUDA build.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
```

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

# V100 smoke test using the same full checkpoint in FP16.
python run_search_r1.py --device cuda --generator-dtype float16 --per-template 2 --systems bm25

# All 3,222 queries with each configured Base retriever.
python run_search_r1.py --device cuda
```

Choose individual backends with `--systems` (`bm25`, `bge-small`, `bge-large`, `qwen3-0.6b`, `qwen3-4b`, `qwen3-8b`). On a multi-GPU server, use `--device cuda:0 --retriever-device cuda:1` to put the generator and dense retriever on different GPUs.

The generator loads the full checkpoint at the selected precision and uses greedy decoding. A search returns three documents and a rollout allows four actions, including invalid actions. After the fourth action, the runner scores the collected documents in first-seen order with duplicates removed. Each query is paired with one retrieval on its original text using the same backend. The report contains nDCG@10, Recall@10, MRR@10, ranking files and per-query traces. The dataset's candidate relevance labels are provisional.

BF16 results use `results/zhquest-v3-search-r1-v1/`. FP16 results use `results/zhquest-v3-search-r1-v1-fp16/`. The smoke run adds `-smoke-2-per-template` to the corresponding directory name. Each backend's `config.json` records the generator `dtype` and checkpoint revision.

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

For an OpenAI-compatible gateway, set `OPENAI_BASE_URL` to its HTTPS API base, including any version path, and set `OPENAI_API_KEY` to the gateway key. The gateway needs to support the configured model and streaming Responses API tool calls. The adapter passes the base URL to Pi's provider override and records it in the experiment manifest. Use a separate output directory for each gateway.

```bash
# Example for the 302.AI mainland endpoint. Set OPENAI_API_KEY separately.
export OPENAI_BASE_URL='https://api.302ai.cn/v1'
python run_dci.py --backend macos --per-template 2 \
  --output-dir results/zhquest-v3-dci-macos-302-smoke
```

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

Run `python summarize_zhquest_v3_base.py` after Base jobs finish. It reads completed runs from the original and extended ZhQuest v3 Base directories and the imported `results/zhquest-v3-qwen-cuda-4b-b2-8b-b1/` run, when present. It writes `results/zhquest-v3-base-unified-v1/{RESULTS.md,comparison.csv,audit.json}`. It checks the frozen archive and manifest, complete canonical query coverage, Top-1,000 rankings, and the six metrics and all groups recomputed from the rankings. The audit records the source and execution settings, including batch size. Pending and benchmark-only systems are listed separately. For duplicate systems, source priority is extended, imported CUDA, then original.

Report scores in comparison tables and experiment analyses on a 100-point scale with two decimal places. Multiply the original metric by 100 and round half up. Omit the percent sign. Compute differences and comparisons from the original precision. The Base comparison Markdown and CSV use this display scale. The audit and per-run metrics retain the original precision for recomputation.

## ITLR with annotated ZhQuest v3 decomposition

The runner renders positive atomic query text from the metadata's property, value and domain. It preserves the exported AST and translates `DIFF(A,B)` into `AND(A,NOT(B))` with the entire excluded subtree intact. It computes exact full-corpus scores with the paper's default product, sum and complement operators. Query decomposition comes from the annotations. Relevance labels are used for evaluation. See [the ITLR paper](https://aclanthology.org/2025.acl-short.34/).

```bash
# One query per template, all documents, with an independent score and export check.
.venv/bin/python run_itlr_zhquest_v3.py \
  --systems bge-base bge-small bge-large qwen3-0.6b bge-m3-dense --per-template 1

# Reproduce the completed full runs.
.venv/bin/python run_itlr_zhquest_v3.py \
  --systems bge-large bge-m3-dense
```

Keep the completed Base results, offline model weights and document vector cache available. The runner uses the device, precision, pooling, query prefix and input budget recorded for the Base. BGE-M3 uses its official dense query head and reads the dense arrays from the joint document shards. Other dense models use the existing `documents.npy` and encode only the distinct atomic texts. Plans, metrics and Top-1,000 Parquet rankings are written under `results/zhquest-v3-itlr-annotated-v1/`, with separate directories for smoke and full evaluation. The six metric definitions match the v3 Base evaluator.

## BoolDecomposed with annotated ZhQuest v3 decomposition

This runner uses the completed ITLR `full/plans.json` and the same MPS document encodings. It also reuses the saved BGE-large atom vectors. BGE-M3 Dense encodes the same atom texts on MPS. For output depth `k=1000`, every atom retrieves `2k=2000` documents. AND intersects and adds scores, OR unions and keeps the maximum available score, and DIFF removes the right candidate set. For candidates surviving DIFF, the implementation subtracts the full-corpus score of the right expression. This follows the previous Chinese implementation's choice for right-side scores below the candidate cutoff. Intermediate sets retain their full length. Final rankings may contain fewer than `k` documents.

```bash
# Validate one query per template over the full corpus.
.venv/bin/python run_booldecomposed_zhquest_v3.py --systems bge-large bge-m3-dense --per-template 1

# Start the full evaluation manually when ready.
.venv/bin/python run_booldecomposed_zhquest_v3.py --systems bge-large bge-m3-dense
```

Outputs are written under `results/zhquest-v3-booldecomposed-annotated-v1/`. Candidate diagnostics record the number of surviving and returned documents, how many candidates and provisional positives a root DIFF removed, and whether subtraction changes the returned order compared with left-side scores on the same survivors. The smoke run checks the candidate sets and scores with a separate dictionary implementation, and ranking exports are read back in both scopes. See [BoolQuestions §6.3](https://aclanthology.org/2024.findings-emnlp.156.pdf#page=8).

## Shared candidate reranking

Use any completed Base system listed in the configured `systems`. The runner looks for rankings in the extended and original Base output directories. For exported runs on another machine, supply one or more `--base-dir` directories containing `dataset.json` and the per-system result folders.

```bash
# Freeze the same 24-query Top-20 pool for all methods, without loading weights.
python run_rerank.py --base-systems bm25 bge-large --top-k 20 --per-template 2 --prepare-only

# Rerank the same pools with both general-purpose models.
python run_rerank.py --base-systems bm25 bge-large --top-k 20 --per-template 2 --device cuda \
  --methods bge-reranker-v2-m3 qwen3-reranker-4b
```

Each Base and K combination freezes query IDs, corpus IDs, original order, source ranking hash, and dataset fingerprint in `candidates.json`. All selected methods rerank those exact candidates. Ties preserve Base order. `--methods base` scores the unmodified candidate order without inference. Omit `--per-template` for full evaluation and use the same `--top-k` across methods in each comparison. Each method writes per-query checkpoints, original candidate coverage, rankings, and nDCG@10, Recall@10 and MRR@10. The comparison CSV includes all completed methods sharing the frozen pool, including methods run in separate invocations. Use a separate `--output-dir` when changing a method's inference settings.

The general-purpose baselines use BGE's pair classifier and the Qwen3 reranker's yes/no scoring template with a Chinese task instruction. Both use an 8,192-token input limit per pair.

## ZhQuest agent search

The agent runner evaluates RRF over the documents shown to the agent, RRF over the
backend results, and the agent's submitted ranking. Each agent
episode is run once per retrieval and reading configuration. The shared backend
records up to 100 results per subquery and shows the agent up to five. The official agent controls search and reading through its own tool-call budget.
The runner supports full original text and a separately configured evidence summarizer.
The tool interface follows [BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus),
and the separate backend and visible retrieval depths follow the design in
[Reproducing Set-Compositional Complex Information Retrieval](https://arxiv.org/html/2605.03824v1#S4.SS1).

### Offline verification

Use the frozen data archive and the cached Qwen3-Embedding-0.6B tokenizer. Set
`--preview-tokenizer` to the local tokenizer JSON if your cache lives elsewhere.
Replay uses real retrieval, the official upstream loop, and fixed model and
summary responses. Place the official checkouts in `external/OpenSeeker` and
`external/ABSeeker`, or pass `--upstream` to select another checkout.

```bash
python -m unittest test_agent_search
python run_agent_search.py replay --agent openseeker-v1 --reading full --output results/agent-search-native-only-replay-v1
python run_agent_search.py replay --agent openseeker-v2 --reading full --output results/agent-search-native-only-replay-v2
python run_agent_search.py replay --agent abseeker --sample logic --output results/agent-search-native-only-replay-ab-logic
python run_agent_search.py evaluate --output results/agent-search-native-only-replay-ab-logic
python run_agent_search.py compare --runs results/agent-search-native-only-replay-v1 results/agent-search-native-only-replay-v2 --output results/agent-search-native-only-replay-comparison
```

The default sample contains 24 stratified queries. Use `--sample logic` for 12
evidence-supported operator pairs, or `--sample full` for all 3,222 queries.
The two RRF routes use the first response for an identical trimmed query, while
repeated executions still consume budget. Compare these outputs with rankings from
the separate Base experiment using the same dataset, query IDs, metric cutoffs and
retrieval backend. Use `--system qwen3-4b --device cuda` to use the
existing dense backend and its locked weights.

### Live inference

Use a self-managed OpenAI-compatible completion server serving the selected
official checkpoint. Pass the server's API base ending in `/v1`, the deployed
checkpoint revision, its tokenizer JSON, and the corresponding official checkout.
The checkout supplies the official Jinja template; its contents are hashed in the
run manifest. Use the [OpenSeeker checkout](https://github.com/PolarSeeker/OpenSeeker)
for v1/v2 and the [ABSeeker checkout](https://github.com/PolarSeeker/ABSeeker)
for ABSeeker.

On AutoDL, start one vLLM server for the selected checkpoint. Set the exact
model ID as served name. Here is a 32K, two-episode configuration for ABSeeker:

```bash
.venv-vllm/bin/vllm serve "$MODEL_DIR" \
  --served-model-name PolarSeeker/ABSeeker-4B-RL \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 --language-model-only \
  --max-model-len 32768 --max-num-seqs 2 --enable-prefix-caching
```

For OpenSeeker, use its model directory and served name and omit
`--language-model-only`. Check the installed vLLM version and its startup logs
for prefix-cache support on the chosen model. The server's `/metrics` exposes
`prefix_cache_hits`, `prefix_cache_queries`, preemptions and KV cache usage.

For BM25, set `--workers 2` in the runner command to start two independent
query episodes against the same server. The default is one worker. Try four
only after checking throughput, submissions and timeouts at two. Each episode
has its own tool state and deadline. Use a new output directory for each
worker count or server settings change. To measure caching and batching
separately, run the same smoke sample with one worker and caching off, one
worker and caching on, then two workers with caching on. Record the vLLM
version and launch command alongside the results. Add `--workers 2` to the runner command below for parallel inference.

```bash
python run_agent_search.py run --agent openseeker-v1 --reading full \
  --endpoint http://127.0.0.1:8000/v1 --upstream external/OpenSeeker \
  --model-revision YOUR_CHECKPOINT_REVISION --model-tokenizer /absolute/path/to/tokenizer.json \
  --context-window 32768 \
  --output results/agent-search-openseeker-v1-full
```

Set `--context-window` to the input-plus-output window actually configured on
your inference server. This option records the value and does not change the
server. If `/v1/models` reports `max_model_len` for the selected model, the runner
records that value and checks it against any supplied value. Otherwise the
manifest records the operator-supplied value, or an unknown window if omitted.
Use `--max-tokens` or `--tool-count-max` to override the respective upstream
defaults. The per-query wall deadline comes from `timeout` in the experiment
configuration. Set `"timeout": null` in a separate agent configuration to remove
the exploration deadline. This preserves the ABSeeker stream read and idle limits.
Use `--query-id film:directed_query:ca05e0d1d214d02f02f0` without a sample option
to repeat a single canonical query. The report merger requires matching windows
and budgets.

An authenticated inference server can use `AGENT_SEARCH_API_KEY`. For summary mode
supply `--summary-endpoint`, `--summary-model` and `--summary-revision`, with
`AGENT_SEARCH_SUMMARY_API_KEY` if needed. Use the same summarizer and configuration
for all agent comparisons. Compare full-text runs together and summary runs
together. The report merger checks the loop, reading mode, preview tokenizer,
summary model and revision, and settings for each retriever. Repeating an identical invocation resumes saved per-query
traces. Use a different directory for a new experiment configuration.

The output includes `manifest.json`, `traces/`, `ranking.parquet`,
`per_query.csv`, `comparison.csv`, `logic.csv` and `run_stats.json`. The run
statistics record elapsed wall time, new and resumed query counts, and queries
per hour for this invocation. Use this throughput to estimate full-run time.
Per-query diagnostics
record the exploration stop, context overflow count, peak prompt size, and
submission status separately. A valid empty ranking counts as a submission.
Earlier search results remain eligible for RRF after an unsuccessful stop.
Historical traces without context measurements leave those fields blank.
The logic table uses
witness-supported query contrasts and clipped p-MRR at 50. Missing ranks are 51.
The coverage column reports the proportion of document transitions whose document
appears in at least one of the two Top-50 lists. Historical Search-R1 and DCI scores
retain the configurations documented in the existing experiment results.

### ABSeeker structured ranking

Live ABSeeker can make one additional structured ranking request after an
invalid answer, exploration deadline, exhausted stream retries due to timeout,
context exhaustion, tool limit or termination without a final answer. A valid
submission (including an empty list), an unrelated inference error and offline
replay do not trigger this step. It uses the same model, temperature zero,
a 1,024-token generation limit and at most 50 IDs from visible results. No
additional tools are called. The request has independent connection and read
timeouts of 3 and 147 seconds. Total episode time includes this step.

The runner uses the full trajectory or the latest prompt if interrupted. When
the reported or configured window is too small, it retains the question and
visible IDs, prioritizing visit evidence and recent tool feedback. If the
minimum prompt still cannot fit, it records `prompt_too_long` without sending
a request. Supply the actual context window when the endpoint does not report it.

Check `exploration_stop`, `original_submission_status`, `structured_submission_trigger`,
`structured_submission_status` and `submission_status` in `per_query.csv`.
The trace also records the upstream stop, raw submissions, clipping flag and
structured prompt size. Report a recovered ranking separately from native success.

### Native loops

Both `run` and `replay` use the upstream
`solve_query_with_tools` and its original generation and stopping logic with
ZhQuest search and reading callbacks. The runner replaces the QA task with the
ranked-ID task. The agent submits its ranking at the upstream final-answer
position. The adapter uses the same ranked-ID instruction in upstream forced
completion prompts and retains the upstream retry and stopping branches. The
configured wall-clock deadline remains active. v2 registers search and visit
only, and requests for E2B tools are rejected in the dispatcher.

Historical controlled runs can still be re-evaluated from their saved traces.
Use a new output directory for new runs.

For an offline test of the **actual upstream loop**, supply its checkout to the
native replay mode. This uses a scripted SSE response at the transport boundary,
so parsing, dispatch and termination still run through the upstream code.

```bash
python run_agent_search.py replay --agent openseeker-v2 \
  --upstream external/OpenSeeker --output results/agent-search-native-replay-v2
```

Validated upstream revisions are
[OpenSeeker e3dec1f](https://github.com/PolarSeeker/OpenSeeker/tree/e3dec1f727d87c5eaa93506e4882c67237647098)
and [ABSeeker e953771](https://github.com/PolarSeeker/ABSeeker/tree/e9537715686b27617ec535ac8d6ea7bb25dd38cc).
The manifest records the source and template hashes, the server window and
its source, and the budgets used for the run.
