# Reproduction on ZhQuest 3.4

All [22 methods](README.md) use the checked-in [ZhQuest 3.4 release](data/releases/C-SCIR/README.md). Install `requirements.txt` and run `python run_experiment.py --prepare-only` to verify the pinned manifest, the four tables and the full query selection. See the [build and validation guide](DATASET_SCHEMA.md) for the optional raw ZIP and MTEB checks.

The collection has 21,514 documents and 3,212 queries. Only the 49,633 explicit positives count toward recall. The 186,769 explicit negatives are used with the positives to derive 51,262 confirmed transitions across 3,858 pairs. Unjudged documents receive zero gain and cannot establish a transition. Domain, template and presence of NOT are available for grouping.

Rerun all 22 methods in fresh result directories for the paper. Keep earlier outputs outside the directory scanned for this comparison. Rebuild the Base document representations, use those representations for composition and freeze reranking candidates from the new Base rankings. Run both agents again and retrieve with the selected LogiCoL export. The runners sort document and query IDs lexicographically. Each `sample.json` pins the dataset and corpus order fingerprints, seed, selected query IDs, templates, pair selection and annotation mode. Each template has its own deterministic random stream, so supported subsets match across methods.

## Shared method API

Use the [registry](zhquest/methods/registry.py) for a single method or the commands below for joint runs. From the repository root, this example runs BM25 and reranks a frozen Top-50 sample using an already downloaded model.

```python
from zhquest.methods import create_method

with create_method("bm25", offline=True, device="cpu") as retriever:
    base = retriever.run()

with create_method("bge-reranker-v2-m3", backbone="bm25", base_dir=base,
                   top_k=50, per_template=1, offline=True) as reranker:
    output = reranker.run()
```

Use `create_method("setcomp-lsr", per_template=1)` for recursive LAO after building the full sparse document cache. For a local LogiCoL export use `create_method("logicol", checkpoint="path/to/epoch-1", device="cpu")`. Call `.run()` on the returned method. Agent runs require an explicit mode. The execution hosts retain the same output layouts and input fingerprints. Choose a fresh directory after changing the scoring algorithm. Unrelated model code no longer invalidates a run.

## Offline evaluation

Run from the repository root with Python and PyArrow. No model weights, inference service, external checkouts or prior metric values are needed for new exports.

```bash
# Discover completed runs recursively. Choose a new report directory each time.
python -m zhquest.evaluation results --output reports/cscir-all

# Recompute a single ranking or restrict multiple runs to common templates.
python -m zhquest.evaluation results/zhquest-3.4-base-v3/bm25/ranking.parquet --output reports/bm25
python -m zhquest.evaluation "$BASE_RUN" results/zhquest-3.4-recursive-lao-v3/full --templates Q7 Q10 Q11 --output reports/recursive-lao
```

Keep `evaluation.json`, `queries.parquet` and `ranking.parquet` together. Rerankers also need the parent directory's `candidates.json`. A root scan discovers only runs with an evaluation manifest. Each manifest must use format version 1 and match the current C-SCIR release fingerprint. If a ranking lacks its manifest or query states, rerun that method.

Open `RESULTS.md` for the main retrieval, logical understanding and diagnostic tables. Rows are grouped by execution mode, query IDs, contrast pair IDs and, for reranking, candidate pool. The `base` row is the original ranking of the same candidates. Scores use a 100-point scale with two decimals. Unavailable cells show an em dash. Use `comparison.csv` for full precision.

Inspect `comparison.csv` and each run's `report.json`, `per_query.csv`, `per_pair.csv`, `summary.csv`, `contrast.csv` and `diagnostics.csv`. Compare identical query sets, pair selections and, for rerankers, candidate fingerprints. Separate replay from live runs. The primary scores are nDCG and Recall at 10 and 50, plus PairAcc@50. Supplementary metrics include MRR@10, MAP@100, Recall@100/1000, pMRR and witness coverage at 10/50/1000. An unrequested depth is blank. A valid short list has zero gain for missing positions. A failed query contributes zero and remains in the denominator. See [the protocol](ARCHITECTURE.md) for grouping and costs.

In report version 4, inspect `status`, `result_reason`, `result_type` and `effective_count` in `per_query.csv`. Failed queries can retain raw ranks for inspection but have zero effective documents. The four rates `full_rate`, `valid_short_rate`, `valid_empty_rate` and `failure_rate` sum to one per route. The diagnostic table uses `valid_short_at_50_rate` for successful lists with 1–49 documents. The original `under_50_rate` counts all raw lists shorter than 50. Both require a requested depth of at least 50. Offline scoring preserves recorded statuses and marks ambiguous historical reasons as `unknown`.

Use a fresh output folder for ABSeeker submission protocol v2. The last streaming call and optional structured retry have separate finish reasons. A successful retry can recover the submitted ranking. The two RRF routes keep their original exploration status. A final answer cut off by the token limit fails even if the array can be parsed. An explicit empty array is valid.

For within-query document pairs, `summary.csv` reports PairAcc@50 (`pair_acc_at_50`) and `diagnostics.csv` reports Pair Coverage@50 (`pair_coverage_at_50`). Both appear in `per_query.csv` and the offline `comparison.csv`. Compare each explicit positive against every explicit negative, preserving the original ranks of unjudged documents. Assign rank 51 to documents outside the first 50. A positive ahead earns 1, a negative ahead earns 0, and a tie earns 0.5. Coverage is the fraction of pairs with at least one document in the first 50.

Average per query, then weight eligible queries equally. The full release has 3,040 eligible queries (`pair_query_count`) and 2,806,158 document pairs (`document_pair_count`). The 172 queries without explicit negatives remain in ordinary retrieval metrics. A valid empty list scores 0.5 for accuracy and 0 for coverage. A failed query scores 0 for both. Both fields are blank when the requested depth is below 50 or no queries qualify. Cross-query witness coverage uses the separate `coverage_at_50` column.

For each route, `comparison.csv` includes `positive_hit_at_50` (higher is better) and `negative_hit_at_50` (lower is better). The K=50 rows of `contrast.csv` and the `contrast` section in `report.json` break these down by contrast type as `positive_hit` and `negative_hit`. Both use all eligible witnesses as the denominator. A document found on both sides counts in both rates and once in Coverage. Read the rates alongside coverage, returned lengths and failure rates.

Each new run and each offline `run-*/per_pair.csv` contains one row per route and selected contrast pair with both endpoints in scope. Use `pair_id` to join the release table and `route` with either query ID to join `per_query.csv`. Full runs have 3,858 rows per route. A selection without pairs produces a header only. Unrequested cutoffs are blank. To reconstruct `contrast.csv`, average per-pair pMRR equally and weight Coverage and both directional hit rates by `transition_count`. The offline command regenerates this file from completed runs without changing their original outputs.

## Full-corpus retrieval contracts

[The retrieval package](zhquest/methods/retrieval/) implements all 12 Base systems and local LogiCoL inference. Use the [C-SCIR query templates](ARCHITECTURE.md#查询指令与输入模板) for both queries and atomic texts. Base, LogiCoL, general reranking and the Base audit use fresh `v2` output directories. When switching from older instructions, regenerate the affected rankings and keep prior results separate. Offline evaluation alone cannot change a model's inputs.

## Base retrieval

### Vector reuse and resume

Encoded vectors live under `.cache/embeddings/<model>/<signature>/`. Dense documents, queries and atom texts use separate signatures and files (`documents.npy`, `queries.npy`, `atoms.npy`). LogiCoL includes the export fingerprint. BGE-M3 stores document shards under `bge-m3/<signature>/shards/` and shares them across runs with the same set of heads. Recursive LAO stores `documents.csc.npz` beside `shards/`.

Repeat an interrupted command in the same output directory to resume. Finished Base systems are skipped. For a new scoring experiment, set a fresh `output_dir` in `experiment.json`. The run recomputes rankings and reuses matching vectors even if Top-K or ColBERT scoring blocks changed. Keep the model revision, device, precision and encoding settings fixed for reuse. Changing the query list or prefix leaves document vectors available.

Use a fresh results directory on the first run with this layout. Old caches are ignored. Increment `encoding_version` when an implementation or dependency change affects encoding or the file format without changing the other signature fields.

### Running Base systems

[experiment.json](experiment.json) contains the shared dataset settings, all 12 Base systems and the two agent sections. Install `requirements.txt` for BM25 or `requirements-extended.txt` for the full run. Without `--systems`, the Base command runs all 12 systems. Use a fresh `output_dir` when changing the Base configuration. Agent settings are excluded from the Base run snapshot.

```bash
python run_experiment.py --config experiment.json --systems bm25 --device cpu
python run_experiment.py --config experiment.json --device cuda
```

Runs write metrics and Top-1,000 rankings to `results/zhquest-3.4-base-v3/`. Install the PyTorch build for your CUDA environment before running dense models on CUDA. On Apple Silicon, choose `--device mps` for dense encoders that fit in memory.

## Agent retrieval

The [agent hosts](zhquest/methods/agents/) share the verified C-SCIR inputs, query selection, checkpoint handling and ranking export.

For a matched sample of two queries per template, use the public method interface. DCI preparation exports the corpus and freezes the sample. ABSeeker replay uses fixed replies, the upstream loop and the real local BM25 tool. Neither example requests live inference.

```python
from pathlib import Path
from zhquest.methods import create_method

with create_method("dci-agent-lite", mode="prepare", per_template=2,
                   output=Path("results/agents/dci-smoke"), offline=True) as method:
    print(method.run())
with create_method("abseeker", mode="replay", sample="smoke",
                   output=Path("results/agents/abseeker-smoke"), offline=True) as method:
    print(method.run())
```

Use a fresh directory when changing the agent or inference settings. For an interrupted run with the same settings, repeat the original command. DCI keeps completed, timed-out, turn-limited and rejected queries under `runs/<digest>/result.json` and retries launcher or agent errors. ABSeeker reuses all saved query traces under `traces/<digest>.json`. Its `evaluate` command reconstructs all three routes from these traces, including compatible older runs. It rewrites the ranking and reports in that directory. Copy an archived run first if those files must remain unchanged.

For either agent, use `python -m zhquest.evaluation RUN_DIR --output NEW_REPORT_DIR` to recompute metrics from previously exported rankings and states without invoking the model or rebuilding rankings. Treat all three ABSeeker routes as one exploration when reporting total inference cost.

## ABSeeker

Install `requirements.txt`. Place the Qwen3-Embedding-0.6B tokenizer JSON at
the path in [`agents.abseeker`](experiment.json) or
supply `--preview-tokenizer`. Check out the upstream loop and template once.

```bash
git clone https://github.com/PolarSeeker/ABSeeker.git external/ABSeeker
git -C external/ABSeeker checkout e9537715686b27617ec535ac8d6ea7bb25dd38cc
python run_agent_search.py replay --agent abseeker --system bm25 --output results/zhquest-3.4-abseeker-replay
python run_agent_search.py evaluate --output results/zhquest-3.4-abseeker-replay
```

Replay uses the real BM25 backend and fixed responses for 24 stratified queries.
It checks the pipeline only. The runner evaluates RRF over visible documents,
RRF over backend results and the agent's submitted ranking. Use `--sample logic`
for 12 pairs of type `logic` or `--sample full` for all 3,212 queries. Full evaluation
uses all three contrast types. The evaluator averages pMRR@50 within each
pair, then weights pairs equally. A missing document receives rank 51.

For live inference, serve `PolarSeeker/ABSeeker-4B-RL` at an OpenAI-compatible
completion endpoint. Set `MODEL_REVISION` to the deployed checkpoint revision,
`MODEL_TOKENIZER` to its tokenizer JSON path and `AGENT_SEARCH_API_KEY` if required.
Use the server's actual context window and a separate output directory for each run.

```bash
python run_agent_search.py run --agent abseeker --system bm25 --reading full \
  --upstream external/ABSeeker --endpoint http://127.0.0.1:8000/v1 \
  --model-revision "$MODEL_REVISION" --model-tokenizer "$MODEL_TOKENIZER" \
  --context-window 32768 --output results/zhquest-3.4-abseeker-live
python run_agent_search.py evaluate --output results/zhquest-3.4-abseeker-live
```

## DCI-Agent-Lite

Install `requirements.txt` on the host and use Docker Engine with Linux containers. The [DCI adapter](zhquest/methods/agents/dci/) includes the IR prompt, parser, Python RPC client and DCI-specific Pi logic. The image builds directly from the [locked Pi dependencies](zhquest/methods/agents/dci/pi/package-lock.json). See [upstream versions and changes](zhquest/methods/agents/dci/upstream/README.md).

### Build and verify

```bash
docker build -t zhquest-dci:rpc-v3 zhquest/methods/agents/dci
python run_dci.py --per-template 2 --prepare-only
python run_dci.py --per-template 2 --verify-sandbox
```

Preparation works without Docker. Verification runs the actual Pi tools with networking disabled and needs no API key. If using a VM, share the host directory `.cache/dci/corpus` with Docker. Each run mounts only the selected dataset export at `/corpus` read-only. Keep the export unchanged until the run finishes.

### Run and resume

Set `OPENAI_API_KEY` in the host environment. Inference sends the prompt and selected tool results to the configured service and may incur charges. The model and tools share one container. The model can call only `read` and `grep` on the corpus. The host keeps the qrels, AST, pairs, other queries and evaluation files outside the mount.

```bash
export OPENAI_BASE_URL=https://api.deepseek.com
python run_dci.py --per-template 2
python run_dci.py
```

The [experiment settings](experiment.json) select DeepSeek-V4-Flash, up to 300 turns and 1800 seconds per query, and up to 50 documents. One container runs at most 10 independent Pi processes at once. Each process has an 8192 MiB Node heap setting. Docker uses its default resource limits.

The [Pi session](zhquest/methods/agents/dci/pi/src/agent-session.ts) fixes the DeepSeek provider, thinking off, read/grep and L3. The startup check records the active profile, Pi version and limits under `config.json` → `runtime`. Each completed assistant message in `conversation.json` has `request_settings` with the model, thinking mode and actual request budget. With the pinned SDK the default request uses 32,000 output tokens as its limit, below the model declaration of 65,536. The model streams to Pi. The host receives complete messages and tool events. Interrupted streams leave no partial text on the host.

Rebuild the image for RPC v3 and choose a new output directory if an earlier image has already written a run there. Existing completed runs remain available for offline evaluation.

Repeat the same command to resume. Keep the model, endpoint, image ID, settings and sample fixed. The default output is `results/zhquest-3.4-dci-read-grep-off-v3/` with suffix `-smoke-2-per-template` for the 24-query sample. Use a fresh directory for other configurations. Existing Open Bash and double-container outputs remain available for offline scoring.

Each query saves `runs/<digest>/result.json` for resume and `conversation.json` for analysis. The transcript includes the prompts, assistant messages, tool calls, tool results and usage. Failed queries also save `error.log`. The next retry replaces the previous failed trace. An interrupted host may lose the current in-memory conversation. Submission protocol v3 applies the official path parser to the final assistant response. Put `[]` alone under the Relevant Documents heading for an explicit empty result. Missing output, malformed rankings, lists with no valid path and a final `length` stop are recorded as failures. Resume retries launcher and agent errors only. The host validates QIDs, preserves the first occurrence, truncates at the requested depth and scores through the shared evaluator.

Report this as **DCI-Agent-Lite (read + grep, L3, thinking off)**. The tool selection follows the restricted condition in [Table 5 and RQ6](https://arxiv.org/pdf/2605.05242#page=10), which used L4 on a BrowseComp-Plus subset. The BRIGHT scripts use Open Bash. Keep the earlier Open Bash results separate and disclose both the tool profile and the thinking setting when comparing runs.

## Selecting Base systems and tuning ColBERT

Select any subset of `systems` from [experiment.json](experiment.json). Model revisions are recorded in `models.lock.json`.

Under `models.bge-m3-colbert`, `colbert_query_batch_size` (64) and `colbert_document_batch_size` (32) cap the number of items in each scoring block. The corresponding `colbert_query_token_budget` (1536) and `colbert_document_token_budget` (65536) apply to the item count times the longest vector sequence in the block. A single longer item is scored alone without additional truncation. All devices use these settings. Encoding uses its own `batch_size` and `max_length`.

```bash
python -m pip install -r requirements-extended.txt
python run_experiment.py --config experiment.json --device cuda \
  --systems bge-m3-sparse bge-m3-dense bge-m3-colbert bge-base m-e5-large-instruct gte-qwen2-1.5b
```

Add `--benchmark 8` for a short document-encoding check, or `--download-only` to populate the pinned model cache. FlagEmbedding supplies all three BGE-M3 heads with the same 8,192-token limit. Sparse uses lexical dot products, Dense uses normalized dot products, and ColBERT uses the official mean of per-query-token MaxSim scores. ColBERT scores the full collection in blocks and can take substantially longer than the other modes. BGE-base uses CLS pooling, multilingual E5 uses masked mean pooling, and GTE uses last-token pooling with the author's pinned non-causal model implementation.

### BGE-M3 full-corpus smoke run and resume

```bash
# Score the first 128 documents, then pause at the committed checkpoint.
python run_experiment.py --config experiment.json --device mps \
  --systems bge-m3-sparse bge-m3-dense bge-m3-colbert \
  --m3-smoke-per-template 1 --m3-max-new-shards 1

# Same sampled queries over the full corpus, resumed from that checkpoint.
python run_experiment.py --config experiment.json --device mps \
  --systems bge-m3-sparse bge-m3-dense bge-m3-colbert --m3-smoke-per-template 1
```

The smoke run uses the same 12 canonical queries for all three modes. It scores all 21,514 documents, compares sampled scores with BGE-M3 reference scoring, and checks the exported Top-1,000 ranks and scores. Timings are available per mode in the smoke metrics. Scoring uses float32 and model encoding uses float16 on GPU. The checkpoint commits each 128-document shard after its scores have been flushed. Resume with the same mode set, weights, device and query sample. Keep one writer per result checkpoint directory.

Start the full 3,212-query run manually after the smoke run exits. The full run reuses the model's document representations when the cache signature matches. If interrupted, rerun the same command to resume. The summary refresh runs after a successful exit.

```bash
.venv/bin/python run_experiment.py --config experiment.json \
  --systems bge-m3-sparse bge-m3-dense bge-m3-colbert --device mps --offline && \
  .venv/bin/python summarize_zhquest_v3_base.py
```

## Unified Base results

Run `python summarize_zhquest_v3_base.py` after Base jobs finish. It reads completed runs from the configured Base output directory and reads Qwen3 results from the imported `results/zhquest-3.4-qwen-cuda-4b-b2-8b-b1-v2/` run, when present. It writes `results/zhquest-3.4-base-unified-v2/{RESULTS.md,comparison.csv,audit.json}`. It checks the release fingerprint and manifest, complete canonical query coverage, Top-1,000 rankings, and the recorded metrics and all groups against the nine recomputed metrics. Older summaries without PairAcc are checked on their original eight metrics. The audit records the source and execution settings, including batch size. Pending and benchmark-only systems are listed separately. For duplicate Qwen3 systems, the configured Base directory takes priority.

Report scores in comparison tables and experiment analyses on a 100-point scale with two decimal places. Multiply the original metric by 100 and round half up. Omit the percent sign. Compute differences and comparisons from the original precision. The Base comparison Markdown and CSV use this display scale. The audit and per-run metrics retain the original precision for recomputation.

## Annotated composition

The three subcommands of [run_composition.py](run_composition.py) call the [composition package](zhquest/methods/composition/). The same methods are available through `create_method`. The dense paths reuse a completed Base run for the chosen backbone. The sparse path needs the full BGE-M3 Sparse document shards. Neither path can reconstruct its inputs from the Base ranking alone. Use the current C-SCIR release and the same locked model cache as the Base run.

```python
from zhquest.methods import create_method

for name in ("booldecomposed", "itlr", "setcomp-lsr"):
    with create_method(name, per_template=1) as method:
        print(method.run())
```

BoolDecomposed and ITLR both default to Qwen3-Embedding-4B (`qwen3-4b`) for the main comparison. Complete the corresponding Base run first. Both methods accept the same nine dense backbones via `--systems` on the CLI or `backbone` in Python. Use the same backbone for both to compare their composition rules on matching atom and document vectors.

The sample manifest fixes the ordered query IDs. To recompute metrics, pass a completed run directory to `python -m zhquest.evaluation` with a fresh `--output` directory. Keep the original ranking, state and evaluation files together.

Use `--per-template` to sample queries against the full corpus. All three methods save their input trees in `query_inputs.json` under `queries`, keyed by query ID. Follow the order in `sample.json`. The shared exporter saves the rankings and the evaluator reads them for scoring.

Each run records `dataset_sha256`, `document_cache_signature`, document and query counts, retrieval depth and the metric summary in `metrics.json`. For dense methods, read the Base configuration from `<source_base>/<system>/metrics.json`. Earlier dense runs called the signature `document_encoding_signature`. Existing saved rankings remain usable for offline evaluation.

## ITLR with annotated ZhQuest 3.4 decomposition

The runner uses the exact positive `text` of each ATOM in `queries.ast_json`. It preserves the original ordering, nesting and scope of AND, OR and NOT. It computes exact full-corpus scores with the paper's default product, sum and complement operators. Query decomposition comes from the annotations. Relevance labels are used for evaluation. See [the ITLR paper](https://aclanthology.org/2025.acl-short.34/).

```bash
# Evaluate one query per template over all documents.
.venv/bin/python run_composition.py itlr --per-template 1

# Run all queries.
.venv/bin/python run_composition.py itlr
```

Keep the matching Base `metrics.json`, offline model weights and document vector cache available. The runner uses the device, precision, pooling, query prefix and input budget recorded for the Base. BGE-M3 uses its official dense query head and reads the dense arrays from the joint document shards. Other dense models use the existing `documents.npy` and encode only the distinct atomic texts. ITLR saves the original AST for each sampled or full-run query in `query_inputs.json`. Input trees, metrics and Top-1,000 Parquet rankings are written under `results/zhquest-3.4-itlr-annotated-v1/`, with separate directories for smoke and full evaluation. Metrics use the shared C-SCIR evaluator.

## BoolDecomposed with annotated ZhQuest 3.4 decomposition

This runner reads `queries.ast_json` directly. ITLR and BoolDecomposed share matching Base document vectors and a cache of encoded atom texts in `.cache/embeddings/<model>/<signature>/atoms.npy`. Either method can run first.

BoolDecomposed and Set-Comp LSR use the [set view](zhquest/data/annotations.py). Q7 first intersects the positive operands. Q9 excludes a union and Q10 excludes an intersection. All leaves retain their full original `text`. Only ITLR uses the original numerical NOT structure.

For BoolDecomposed, at output depth `k=1000`, every atom retrieves `2k=2000` documents. AND intersects and adds scores, OR unions and keeps the maximum available score, and DIFF removes the right candidate set. For candidates surviving DIFF, the implementation subtracts the full-corpus score of the right expression. This follows the previous Chinese implementation's choice for right-side scores below the candidate cutoff. Intermediate sets retain their full length. Final rankings may contain fewer than `k` documents.

```bash
# Validate one query per template over the full corpus.
.venv/bin/python run_composition.py booldecomposed --per-template 1

# Start the full evaluation manually when ready.
.venv/bin/python run_composition.py booldecomposed
```

Outputs are written under `results/zhquest-3.4-booldecomposed-annotated-v1/`. Candidate diagnostics record the number of surviving and returned documents, how many candidates and provisional positives a root DIFF removed, and whether subtraction changes the returned order compared with left-side scores on the same survivors. The scorer reuses the left branch for diagnostics and computes unmasked right-branch scores in the same traversal. See [BoolQuestions §6.3](https://aclanthology.org/2024.findings-emnlp.156.pdf#page=8).

## Set-Comp LSR (Recursive LAO)

Run `setcomp-lsr` after building the full BGE-M3 Sparse document cache. The [Recursive LAO implementation](zhquest/methods/composition/recursive_lao.py) adapts the [authors' method](https://github.com/littlewine/compositional-LSR) to C-SCIR with BGE-M3 Sparse in place of SPLADE. There is no domain fine-tuning. The run records the selected trees and atom texts in `query_inputs.json` and identifies the implementation as `recursive-lao` in `evaluation.json`.

This recursive adaptation covers Q1–Q12 using the frozen annotated trees and the same natural-language atom texts. OR takes the maximum per feature. DIFF preserves nonzero left coefficients and subtracts right coefficients on absent left features with weight 1. Both operations keep their full output.

For AND, flatten consecutive intersections and keep up to 15 terms per operand, by descending weight and then ascending feature ID. This follows the [code CPT selection rule](https://github.com/littlewine/compositional-LSR/blob/f4c7befdfd56fd7216ff409a3ecd20b82b99dd22/batch_retrieval.py#L81-L90) with `CPT_topkterms=5`. Use the [paper's Eq. 6–8](https://arxiv.org/pdf/2501.07679#page=4) for binary CPT weights. Compute `sqrt(a_i * b_j)` before summing coefficients with identical sorted token tuples, retaining repeated tokens. Q5 extends this to `sqrt(a_i * b_j * c_k)` over all selected triples. Q12 computes the union first and selects its top 15 terms when it enters AND.

Q7, Q10 and Q11 lift the full first-order operand onto the diagonal of the pair space. Map `(i,)` to `(i,i)` with unchanged weight. This preserves singleton scores because `sqrt(d_i * d_i) = d_i` for nonnegative document weights. Q7 lifts the excluded atom and Q10 lifts the positive atom before conditional subtraction. Q11 lifts the atom before elementwise maximum. Off-diagonal pairs remain distinct even when they share a token with the atom. The ternary product and diagonal lift are C-SCIR extensions. Check `cpt_terms_per_operand=15`, `cpt_query_weight=sqrt_product` and `mixed_degree_alignment=diagonal` in `metrics.json`.

The runner builds a persistent first-order CSC index from the existing BGE-M3 Sparse document shards. It loads document weights directly from that index on later runs. It computes higher-order document features on demand over the whole corpus, taking the square root once after multiplying all document weights in a feature. Singleton features use their original weights. Results are written to `results/zhquest-3.4-recursive-lao-v3/`, including Top-1,000 rankings, per-query and per-template metrics, input trees, feature counts and timings. Regenerate rankings for this version because earlier runs used different scoring rules.

```bash
# Score one query per template and export the Top-1,000 rankings.
.venv/bin/python run_composition.py setcomp-lsr --per-template 1

# Start the full evaluation manually.
.venv/bin/python run_composition.py setcomp-lsr
```

## LogiCoL

Follow the [training and export guide](logicol/README.md) to prepare the environment.
The repository includes the [Chinese training split](data/logicol/hybrid/README.md).
To move training to another machine, run `python -m logicol.pack` and transfer
`dist/logicol-zh-train-v3.zip`. Extract it into an empty directory and verify
the files there with `sha256sum -c SHA256SUMS`. The model weights are separate.
For the default 4B run on two GPUs, use the following commands.

```bash
python -m logicol.train --check-data
CUDA_VISIBLE_DEVICES=0,1 bash logicol/launch.sh
```

Both sizes use the original positive labels from the selected QUEST+Variants
queries with Chinese Wikipedia articles and translated English articles.
The training query template is `Instruct: {C}\nQuery:{query}`.
Instruction C reads as follows.

> Given a Chinese search query, retrieve Wikipedia articles about entities that satisfy all logical conditions expressed in the query.

The default positive mask includes the sampled documents and subset propagation
(`I + subset.T`). Full Flip is off. Use `--flip-false-negative-full` to include
other labeled positives in the same rank's microbatch for an ablation.
Training exports epochs 5 and 10 under `outputs/logicol-v3/<size>/`.
Use epoch 10 for the main comparison, fixed before evaluating on C-SCIR.
For 0.6B, train with `CUDA_VISIBLE_DEVICES=0 SIZE=0.6B bash logicol/launch.sh`
and substitute `0.6B` in the checkpoint paths below.

Transfer the entire `epoch-10` directory, including the tokenizer, `config.json`,
`retrieval.json` and all safetensors files. Each new export also includes a
copy of the training run's `run.json` with arguments, sampler settings and the
data fingerprint. A sharded export also needs its index. Optimizer checkpoints under
`state/` cannot be used for inference.

Run from the experiment repository with `requirements.txt`, the checked-in ZhQuest
release and the exported directory. Inference also needs the pinned Qwen3-Embedding
configuration and tokenizer for the matching size in the local Hugging Face cache.
A previous Base run supplies them. To prepare the complete baseline snapshot,
run `python run_experiment.py --systems qwen3-4b --download-only` or substitute
`qwen3-0.6b`. LogiCoL inference reads only local files and takes all encoder weights
from the export.
DeepSpeed and the training corpus are unnecessary for evaluation.

```bash
# One query from each template, all 21,514 documents.
python run_logicol_zhquest_v3.py --checkpoint outputs/logicol-v3/4B/epoch-10 \
  --device cuda --per-template 1

# All 3,212 queries against the same corpus.
python run_logicol_zhquest_v3.py --checkpoint outputs/logicol-v3/4B/epoch-10 \
  --device cuda
```

LogiCoL uses the same inference path as Qwen3-Embedding of the matching size.
Both apply instruction B with `Instruct: {B}\nQuery:{query}`, an 8,192-token
limit, left padding, last-token pooling, FP32 L2 normalization and exact dot
products. Documents keep the full `{title}\n{text}` including outer whitespace.
Ties follow corpus order. The initial batch sizes are 2 for 0.6B and 1 for 4B.
Use `--batch-size` to override this at runtime. Compare `training_retrieval`
with `retrieval` in `config.json` to see the exported training settings and
the actual inference settings. Historical exports remain usable at their original
paths. Their training instructions do not override instruction B at inference.

Results go to `results/zhquest-3.4-logicol-v2/<epoch>-<digest>/<scope>/` by
default. Use `--output-dir` for a specific run directory. Restart with the same
settings to resume interrupted encoding. A changed checkpoint or query sample
requires a separate directory. The evaluator verifies `ranking.parquet` after
writing it. See `per_query.csv`, `summary.csv` and `metrics.json` for the nine shared
retrieval metrics. Scores are fractions in [0, 1].

## Shared candidate reranking

The [reranking package](zhquest/methods/rerank/) runs all four methods through the same [pool preparation](zhquest/methods/rerank/batch.py) and [per-query scoring and recovery](zhquest/methods/rerank/core.py) code. The Python example above accepts any of `bge-reranker-v2-m3`, `qwen3-reranker-4b`, `nsir` or `orlog`. With multiple Base systems in one CLI invocation, each method loads its weights once and processes the pools separately.

Install `requirements-extended.txt` to use the logical rerankers. The CLI defaults to the two general rerankers and Top-50. The comparisons below explicitly use BM25 Top-50. Use any completed Base system listed in the configured `systems`. The runner looks for rankings in the Base `output_dir` specified in `experiment.json`. For exported runs on another machine, supply one or more `--base-dir` directories containing `dataset.json` and the per-system result folders.

```bash
# Freeze the same 24-query Top-50 pool for all methods, without loading weights.
python run_rerank.py --base-systems bm25 --top-k 50 --output-dir results/zhquest-3.4-unified-rerank --per-template 2 --prepare-only

# Rerank the same pools with both general-purpose models.
python run_rerank.py --base-systems bm25 --top-k 50 --output-dir results/zhquest-3.4-unified-rerank --per-template 2 --device cuda \
  --methods bge-reranker-v2-m3 qwen3-reranker-4b

# NS-IR sends uncached texts to DeepSeek. Set DEEPSEEK_API_KEY in your environment first.
python run_rerank.py --base-systems bm25 --top-k 50 --output-dir results/zhquest-3.4-nsir-bge-zh --per-template 2 \
  --device cuda:0 --methods nsir

# OrLog uses one device for two successive BF16 models.
python run_rerank.py --base-systems bm25 --top-k 50 --output-dir results/zhquest-3.4-unified-rerank --per-template 2 \
  --device cuda:0 --methods orlog
```

For BGE and Qwen3, `--batch-size` sets the initial number of query–document pairs per forward pass (default 2). Within each Base pool, the runner tokenizes pending pairs, sorts them by decreasing input length after truncation, and pads each batch to its longest sequence. A batch can span queries. On an out-of-memory error the runner halves the batch size and retries the same pairs, stopping if a single pair still fails. The runner restores scores to their original candidate slots before sorting each query. Batch composition can slightly affect floating-point scores. NS-IR and OrLog keep their per-query scheduling.

To resume an interrupted run, repeat the same command. A complete `per_query/NNNNNN.json` checkpoint contains the query ID, candidate order, scores in that order, elapsed time and method trace. Each query is saved once all its scores are available. Incomplete queries are recomputed. For cross-query batches, `trace.timing=amortized_per_pair` identifies elapsed time allocated to each query by its share of preparation and batch inference. The runner verifies the configuration, candidate order and scores before reuse. Choose a fresh output directory when changing the scoring algorithm or model inputs. For completed runs, retain the parent `candidates.json` alongside the method directories and recompute reports without any weights.

```bash
python -m zhquest.evaluation results/zhquest-3.4-unified-rerank --output reports/rerank
```

Each Base and K combination freezes query IDs, corpus IDs, original order, source ranking hash, and dataset fingerprint in `candidates.json`. All selected methods rerank those exact candidates. Ties preserve Base order. `--methods base` scores the unmodified candidate order without inference. Omit `--per-template` for full evaluation and use the same `--top-k` across methods in each comparison. Each method writes per-query checkpoints, original candidate coverage, rankings, and all applicable metrics. On successful queries, recall at the pool depth must equal candidate recall. The comparison CSV includes all completed methods sharing the frozen pool, including methods run in separate invocations. Use a separate `--output-dir` when changing a method's inference settings. For OrLog, use a fresh output directory when migrating from earlier parser or position ID settings. Valid query parse caches can still be reused.

The general-purpose baselines use BGE's unprefixed query-document classifier and the Qwen3 reranker's yes/no scoring template with English instruction B. Both use an 8,192-token input limit per pair. The logical adapters keep the respective core scoring procedures and use pinned Chinese models and local Chinese prompts. [NS-IR](https://github.com/xgl-git/NS-IR-main) uses DeepSeek V4 Flash for FOL generation and BGE-large-zh-v1.5 for both text and FOL. The scorer adds the two rescaled cosine similarities for LA and CC.

NS-IR and OrLog use the original Base order and scores for the entire query on fallback, even if only one candidate caused it. Each fallback counts as `status=completed` with `fallback=true` and contributes to `fallback_rate` in `diagnostics.csv`. Tied scores alone do not trigger fallback. Resume reuses completed checkpoints. Use a fresh `--output-dir` to retry fallbacks or switch from the earlier NS-IR failure policy. Offline evaluation keeps the saved rankings and statuses.

### OrLog on one device

The [Chinese OrLog adaptation](zhquest/methods/rerank/orlog.py) follows [Parametric+](https://github.com/informagi/OrLog/tree/f8c29aa). Plan for a BF16-capable high-memory GPU. The parser's estimated requirement is 80 GB. Both snapshots require about 77 GiB of disk for weights. The models run sequentially. Set `--parser-device cuda:1` only to move parsing to a different device.

1. The runner gathers pending queries across Base pools. [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) uses the four [translated examples](zhquest/methods/rerank/orlog_prompts.py), non-thinking chat formatting and greedy decoding with up to 500 new tokens. Valid `atoms` and `logical query` results are cached in `.cache/orlog/qwen3-32b/parses/` by model revision, prompt and generation settings. Missing files, invalid encodings, malformed JSON and unparseable cached expressions trigger a fresh parse. Only successful results replace cached files. Complete cache coverage skips loading the parser. On a cache miss, offline runs require its local weights.
2. After releasing the parser, [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) scores raw document–statement inputs in batches of `--batch-size`. Only the document body is shortened to fit 32,768 tokens. Position IDs count non-padding tokens from zero for each input. The last-position logits of `" False"` and `" True"` (including the leading spaces) determine each probability. ProbLog receives six decimal places. Each occurrence in the original `atoms` list contributes a fact, including identical declarations. Repeated references in the expression reuse the same predicate. Each query checkpoint stores the parse and unrounded predicate probabilities in candidate order. Per-query scoring time excludes the parsing stage.
3. OrLog falls back on invalid parses, query-level ProbLog errors or a statement and truth question that exceed the context even after removing the document body (`statement_too_long`). Inspect `trace.fallback`, `trace.error` and the reported fallback rate. The [author's parsing rules](https://github.com/informagi/OrLog/blob/f8c29aa/src/reasoner/prolog_parser.py) strip a final period, balance parentheses at the ends and skip unmatched text during tokenization. An invalid parse is never saved to the reusable parse cache.

### NS-IR encoding and translation reuse

Use a **new output directory** for this version. Earlier Qwen3-based NS-IR rankings and checkpoints use different representations and scoring formulas. Keep the original `results/nsir-fol/` directory. For a controlled comparison, keep the same Base system, candidate depth and query selection.

NS-IR loads the pinned `models.bge-large` encoder (`BAAI/bge-large-zh-v1.5`) from [experiment.json](experiment.json) regardless of `--base-systems`. The original text and FOL are separate inputs without retrieval instructions. Each input has a 512-token limit including CLS and SEP. The encoder pads on the right. LA uses the original text's L2-normalized 1,024-dimensional CLS vector. OT and CC retain all non-padding final-layer token vectors, including CLS and SEP.

Only the encoder converts `∧ ∨ ⊕ ¬ → ↔ ∀ ∃` in FOL to space-delimited `且 或 异或 非 蕴含 当且仅当 任意 存在`, respectively. Token offsets mark the final token of each complete replacement. Negation has weight −1 and the other five connectives have weight +1. Quantifiers, ordinary words, partial replacements and special tokens have weight zero.

The [scorer](zhquest/methods/rerank/nsir.py) follows [equations (3)–(10)](https://aclanthology.org/2025.findings-acl.92.pdf#page=5). Exact EMD uses uniform masses and a cost of `1 − cosine`. For text and FOL token matrices H and Z, transport plan P and text CLS vector s, LA computes the full product `Hᵀ P Z s`. CC masks connective weights independently wherever the transport plan is positive. It divides attention logits by √1024 before softmax over text positions and averages the resulting vectors over FOL positions. Each branch uses L2 normalization with `eps=1e-6` and contributes `(cosine + 1) / 2` to the final score.

The scorer caches up to 2,048 recent representations by role and text in memory. It groups uncached pairs by their longer length, then sorts sequences within each group for dynamic padding. `--batch-size` sets the maximum number of sequences per forward pass (default 4). On memory exhaustion it reduces the batch size and retries. It restores each text and formula pair before OT and returns scores in candidate order.

Use `DEEPSEEK_API_KEY` in the process environment. The existing DCI key `OPENAI_API_KEY` also works when `OPENAI_BASE_URL=https://api.deepseek.com`. The endpoint is fixed. Each cache miss sends the full query or candidate title and text to DeepSeek and may incur a charge. The only generator is `deepseek-v4-flash` with thinking disabled, temperature 0.5 and `max_tokens=32768`. The [two Chinese prompts](zhquest/methods/rerank/nsir_fol.py) follow Appendix B with adapted examples, standard quantifiers and the document heading expected by the public parser.

The parser requires `Predicates:` followed by `Conclusion:` for queries or `Premises:` for documents. Following the authors' code, it trims the entire formula section once, takes each line up to the first literal ` ::: ` (one space on either side) and joins the pieces with a single space. It keeps lines without that delimiter and preserves internal blank lines. There is no FOL syntax check.

The scorer finishes all pending translations for a query before applying the first failure in query and candidate order. `--nsir-concurrency` limits concurrent online requests (default 10). Successful records store the source text, request settings, response metadata, raw output and full `fol`. Checkpoints reference records via `trace.query_fol` and `trace.document_fol`. Cache hits reuse `fol` directly. Only the encoder truncates long text and FOL.

Empty or unextractable translations get one fresh generation attempt. A second failure, truncated generation or content filtering produces a separate `*.failed.json` entry. Both online and offline runs reuse it for Base fallback. A fresh output directory alone will still reuse these failures. To request a new translation, move the corresponding failure entry aside and run online in a fresh output directory. Missing or corrupt entries are regenerated online and stop the run offline.

For timeouts, dropped connections, HTTP 408, 429 or 5xx, malformed responses and other abnormal termination, NS-IR retries the affected request up to three times after delays of 1, 2 and 4 seconds. Exhausted retries trigger fallback. Authentication, balance and request configuration errors stop the run.

Check `trace.fallback` and `trace.error` in `per_query/NNNNNN.json`, or filter `per_query.csv` or `queries.parquet` by `fallback=true`. The rows include `fallback_reason`, `query_id`, `document_id` (empty for a query translation), `execution_status`, `failure_reason`, HTTP `api_status`, `api_error_code` and `finish_reason` when available. See `metrics.json` for fallback and translation status counts. Valid FOL records remain reusable across runs.

To rescore from saved translations and local BGE-large-zh-v1.5 weights, use a fresh output directory with `--offline`. Missing translations stop the run before any API call.

```bash
python run_rerank.py --base-systems bm25 --methods nsir --per-template 2 --top-k 50 \
  --output-dir results/nsir-bge-zh-replay --offline
```
