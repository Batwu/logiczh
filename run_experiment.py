#!/usr/bin/env python3
"""Three frozen, text-only retrieval baselines; resumable encoding and exact search."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import re
import sys
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = "experiment_zhquest_v3.json"
# Keep all caches inside this project; never modify the source project's environment.
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

LOG = logging.getLogger("experiment")
METRICS = ("ndcg_at_10", "recall_at_10", "recall_at_100", "recall_at_1000", "mrr_at_10", "map_at_100")


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    os.close(fd)
    temp = Path(name)
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    temp = path.with_name(path.name + ".partial")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def prepare_dataset(config):
    archive = ROOT / config["dataset_zip"]
    target = ROOT / config["data_dir"]
    with zipfile.ZipFile(archive) as z:
        manifests = [name for name in z.namelist() if re.fullmatch(r"[^/]+/manifest\.json", name)]
        if len(manifests) != 1:
            raise ValueError("Expected one dataset manifest under the archive root directory")
        manifest_path = manifests[0]
        prefix = manifest_path.removesuffix("manifest.json")
        manifest = json.loads(z.read(manifest_path))
        if manifest.get("archive_prefix", prefix) != prefix:
            raise ValueError("Dataset manifest archive prefix mismatch")
        validation = json.loads(z.read(prefix + "validation.json"))
        if not validation.get("passed"):
            raise ValueError("Dataset's export validation did not pass")
        # Extract only declared files, after checking their content fingerprints.
        for relative, expected_sha in manifest["files_sha256"].items():
            path = target / relative
            if not path.resolve().is_relative_to(target.resolve()):
                raise ValueError("Unsafe archive path")
            if path.is_file() and file_sha(path) == expected_sha:
                continue
            content = z.read(prefix + relative)
            if hashlib.sha256(content).hexdigest() != expected_sha:
                raise ValueError(f"Archive fingerprint mismatch: {relative}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        atomic_json(target / "manifest.json", manifest)
        atomic_json(target / "validation.json", validation)

    corpus = sorted(pq.read_table(target / "corpus/test.parquet").to_pylist(), key=lambda r: r["id"])
    queries = sorted(pq.read_table(target / "queries/test.parquet").to_pylist(), key=lambda r: r["id"])
    qrels = pq.read_table(target / "qrels/test.parquet").to_pylist()
    metadata = {r["query_id"]: r for r in map(json.loads, (target / "metadata/query_metadata.jsonl").read_text().splitlines())}
    doc_ids = [r["id"] for r in corpus]
    query_ids = [r["id"] for r in queries]
    if len(set(doc_ids)) != len(doc_ids) or len(set(query_ids)) != len(query_ids):
        raise ValueError("Duplicate document or query IDs")
    if set(query_ids) != set(metadata):
        raise ValueError("Query metadata coverage mismatch")
    gold = defaultdict(set)
    doc_set = set(doc_ids)
    for r in qrels:
        if r["query-id"] not in metadata or r["corpus-id"] not in doc_set or r["score"] != 1:
            raise ValueError("Invalid qrel")
        gold[r["query-id"]].add(r["corpus-id"])
    if sum(map(len, gold.values())) != len(qrels):
        raise ValueError("Duplicate qrels")
    for q in queries:
        m = metadata[q["id"]]
        if q["text"] != m["canonical_query"] or gold[q["id"]] != set(m["gold_qids"]):
            raise ValueError(f"Metadata/Parquet mismatch: {q['id']}")
    counts = manifest["counts"]
    if (len(corpus), len(queries), len(qrels)) != (counts["corpus"], counts["queries"], counts["qrels"]):
        raise ValueError("Manifest counts mismatch")
    summary = {
        "archive_sha256": file_sha(archive), "manifest": manifest,
        "corpus_count": len(corpus), "query_count": len(queries), "qrel_count": len(qrels),
        "inferred_false_queries": sum(m["gold_depends_on_inferred_false"] for m in metadata.values()),
        "zero_gold_without_inferred_false": sum(m["gold_count_without_inferred_false"] == 0 for m in metadata.values()),
        "input_validation": "All declared SHA-256 hashes and query/Gold metadata matches verified",
    }
    LOG.info("Dataset verified: %s documents, %s queries, %s positive qrels", len(corpus), len(queries), len(qrels))
    return corpus, queries, gold, metadata, summary


def top_indices(scores, k):
    """Scores descending, then corpus index ascending; corpus is sorted by QID."""
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite retrieval score")
    return np.lexsort((np.arange(len(scores)), -scores))[:k]


def tokenize(text, tokenizer, hmm):
    return [t for t in tokenizer.cut(text, HMM=hmm) if re.search(r"[^\W_]", t)]


def bm25_rank(documents, query_texts, config, output):
    # Only text enters this function; labels/AST/Wikidata never enter the index.
    import jieba
    from scipy import sparse

    started = time.perf_counter()
    tokenizer = jieba.Tokenizer()
    tokenizer.tmp_dir = str(ROOT / ".cache")
    tokenizer.initialize()
    vocab, row_index, col_index, tf_values, lengths = {}, [], [], [], []
    for i, text in enumerate(documents):
        counts = Counter(tokenize(text, tokenizer, config["bm25"]["hmm"]))
        lengths.append(sum(counts.values()))
        for term, tf in counts.items():
            if term not in vocab:
                vocab[term] = len(vocab)
            row_index.append(i)
            col_index.append(vocab[term])
            tf_values.append(tf)
        if (i + 1) % 2000 == 0:
            LOG.info("BM25 indexed %s/%s documents", i + 1, len(documents))
    lengths = np.asarray(lengths, dtype=np.float64)
    average_length = float(lengths.mean())
    n = len(documents)
    tf = sparse.csr_matrix((np.asarray(tf_values, dtype=np.float64), (row_index, col_index)), shape=(n, len(vocab)))
    del row_index, col_index, tf_values
    df = np.bincount(tf.indices, minlength=len(vocab))
    idf = np.log1p((n - df + 0.5) / (df + 0.5))
    k1, b = config["bm25"]["k1"], config["bm25"]["b"]
    normalization = k1 * (1 - b + b * lengths / max(average_length, 1.0))
    denominators = tf.data + np.repeat(normalization, np.diff(tf.indptr))
    tf.data = idf[tf.indices] * tf.data * (k1 + 1) / denominators
    tf = tf.astype(np.float32)
    index_seconds = time.perf_counter() - started
    query_started = time.perf_counter()
    k = min(config["top_k"], n)
    ranks = np.empty((len(query_texts), k), dtype=np.int32)
    scores = np.empty(ranks.shape, dtype=np.float32)
    for i, text in enumerate(query_texts):
        counts = Counter(tokenize(text, tokenizer, config["bm25"]["hmm"]))
        terms = [(vocab[t], count) for t, count in counts.items() if t in vocab]
        if terms:
            q = sparse.csc_matrix(([c for _, c in terms], ([j for j, _ in terms], [0] * len(terms))), shape=(len(vocab), 1), dtype=np.float32)
            values = (tf @ q).toarray().ravel()
        else:
            values = np.zeros(n, dtype=np.float32)
        ranks[i] = top_indices(values, k)
        scores[i] = values[ranks[i]]
    details = {
        "index_seconds": index_seconds, "search_seconds": time.perf_counter() - query_started,
        "vocabulary_size": len(vocab), "average_document_tokens": average_length,
        "tokenizer": "jieba default dictionary; HMM=True; no stopword list or task dictionary",
        "idf": "log(1 + (N-df+0.5)/(df+0.5))", "query_tf": "linear",
        "document_input": "complete title + newline + text", "device": "cpu", "dtype": "float32",
    }
    return ranks, scores, details


def resolve_model(system, spec, offline=False):
    from huggingface_hub import HfApi, snapshot_download

    system = spec.get("lock_key", system)
    lock_path = ROOT / "models.lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.is_file() else {}
    if system not in lock:
        if offline:
            raise RuntimeError(f"No frozen revision for {system}; run download first")
        revision = HfApi().model_info(spec["model_id"], timeout=30).sha
        lock[system] = {"model_id": spec["model_id"], "revision": revision, "resolved_at_utc": now()}
        atomic_json(lock_path, lock)
    entry = lock[system]
    if entry["model_id"] != spec["model_id"] or not re.fullmatch(r"[0-9a-f]{40}", entry["revision"]):
        raise ValueError("Invalid model revision lock")
    path = snapshot_download(
        spec["model_id"], revision=entry["revision"], local_files_only=offline,
        allow_patterns=["*.json", "*.safetensors", "tokenizer*", "vocab.txt", "merges.txt", "*.model",
                        *spec.get("extra_files", [])],
        max_workers=2,
    )
    return path, entry


def choose_device(requested):
    import torch
    if requested == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    if requested in ("auto", "npu"):
        if hasattr(torch, "npu") and torch.npu.is_available():
            return "npu"
        if requested == "npu":
            raise RuntimeError("NPU requested but unavailable. Check torch_npu and Ascend device access.")
        return "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available in this process")
    return requested


def pool_embeddings(hidden, attention_mask, pooling):
    import torch
    if pooling == "cls":
        return hidden[:, 0]
    if pooling == "mean":
        mask = attention_mask.bool().unsqueeze(-1)
        return hidden.float().masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    # Correct for both left and right padding, including mixed sequence lengths.
    positions = torch.arange(attention_mask.shape[1], device=hidden.device).expand_as(attention_mask)
    last = positions.masked_fill(attention_mask == 0, -1).max(dim=1).values
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]


def model_max_length(config, spec):
    return spec.get("max_length", config["max_length"])


def tokenize_texts(texts, tokenizer, max_length):
    # Obtain exact pre-truncation lengths, preserving full query syntax in this corpus.
    all_ids, lengths = [], []
    for start in range(0, len(texts), 256):
        batch_texts = texts[start:start + 256]
        # The fast tokenizer's backend may add specials (Qwen EOS) that its Python
        # build_inputs_with_special_tokens method does not add. Use the canonical
        # tokenizer entry point for both length accounting and actual model input.
        full = tokenizer(batch_texts, add_special_tokens=True, truncation=False)["input_ids"]
        lengths.extend(map(len, full))
        if any(len(ids) > max_length for ids in full):
            encoded = tokenizer(batch_texts, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
        else:
            encoded = full
        all_ids.extend(encoded)
    return all_ids, {
        "count": len(texts), "truncated_count": sum(x > max_length for x in lengths),
        "truncated_fraction": sum(x > max_length for x in lengths) / max(1, len(lengths)),
        "original_token_length_median": float(np.median(lengths)),
        "original_token_length_p95": float(np.percentile(lengths, 95)),
        "original_token_length_max": max(lengths, default=0),
        "kept_token_count": sum(map(len, all_ids)),
    }


def encode_texts(texts, tokenizer, model, spec, config, device, folder, kind, signature, benchmark_size=0):
    import torch
    import torch.nn.functional as F

    started = time.perf_counter()
    ids, stats = tokenize_texts(texts, tokenizer, model_max_length(config, spec))
    tokenization_seconds = time.perf_counter() - started
    dimension = spec["dimension"]
    batch_size = spec["batch_size"]
    stats["initial_batch_size"] = batch_size
    # Sorting by length reduces padding; stable global order also supports resuming.
    order = sorted(range(len(ids)), key=lambda i: (len(ids[i]), i))
    path = folder / f"{kind}.npy"
    state_path = folder / f"{kind}.state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    if state and state.get("signature") != signature:
        raise ValueError(f"Encoding cache signature mismatch: {state_path}; use a new output directory")
    if benchmark_size:
        # Evenly sample the length-sorted distribution, rather than just the shortest docs.
        order = [order[i] for i in np.linspace(0, len(order) - 1, min(benchmark_size, len(order)), dtype=int)]
        vectors = np.empty((len(texts), dimension), dtype=np.float32)
        completed, previous_seconds = 0, 0
    else:
        if state and not path.is_file():
            raise ValueError("Encoding state exists without vector file")
        if not state:
            vectors = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(texts), dimension))
            state = {"signature": signature, "completed": 0, "encoding_seconds": 0.0}
            atomic_json(state_path, state)
        else:
            vectors = np.lib.format.open_memmap(path, mode="r+")
            if vectors.shape != (len(texts), dimension):
                raise ValueError("Encoding vector shape mismatch")
        completed = state["completed"]
        previous_seconds = state.get("encoding_seconds", 0.0)
    done_start = completed
    encode_started = time.perf_counter()
    last_log = encode_started
    LOG.info("%s encoding: resume at %s/%s, batch=%s, device=%s", kind, completed, len(order), batch_size, device)
    while completed < len(order):
        indices = order[completed:completed + batch_size]
        batch = tokenizer.pad({"input_ids": [ids[i] for i in indices]}, padding=True, return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items()}
        try:
            with torch.inference_mode():
                result = model(**batch, return_dict=True).last_hidden_state
                pooled = pool_embeddings(result, batch["attention_mask"], spec["pooling"])
                encoded = F.normalize(pooled.float(), p=2, dim=1).cpu().numpy()
            norms = np.linalg.norm(encoded, axis=1)
            if not np.isfinite(encoded).all() or not np.allclose(norms, 1.0, atol=1e-4):
                raise ValueError("Invalid or non-unit embeddings")
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            if device == "mps":
                torch.mps.empty_cache()
            elif device == "npu":
                torch.npu.empty_cache()
            LOG.warning("Memory pressure: reducing encoding batch size to %s", batch_size)
            continue
        vectors[indices] = encoded
        completed += len(indices)
        del result, pooled, batch, encoded
        if not benchmark_size:
            vectors.flush()
            state.update(completed=completed, encoding_seconds=previous_seconds + time.perf_counter() - encode_started)
            atomic_json(state_path, state)
        current = time.perf_counter()
        if current - last_log > 20 or completed == len(order):
            rate = (completed - done_start) / max(current - encode_started, 1e-6)
            LOG.info("%s %s/%s (%.2f docs/s, ETA %.1f min)", kind, completed, len(order), rate, (len(order) - completed) / max(rate, 1e-9) / 60)
            last_log = current
    stats.update(tokenization_seconds=tokenization_seconds, encoding_seconds=previous_seconds + time.perf_counter() - encode_started, final_batch_size=batch_size)
    if benchmark_size:
        stats.update(benchmark_documents=len(order), benchmark_seconds=time.perf_counter() - encode_started)
    else:
        atomic_json(folder / f"{kind}.encoding.json", stats)
    return vectors, stats


def dense_rank(documents, query_texts, system, config, output, device_arg, offline=False, benchmark_size=0,
               *, runtime_batch_size=None):
    import torch
    from transformers import AutoModel, AutoTokenizer

    spec = config["models"][system]
    model_path, lock = resolve_model(system, spec, offline=offline)
    device = choose_device(device_arg)
    # Both models use the same numerical precision on the selected accelerator.
    dtype = torch.float32 if device == "cpu" else torch.float16
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["torch_threads"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=spec.get("trust_remote_code", False),
        padding_side="left" if spec["pooling"] == "last_token" else "right",
    )
    attention = "eager" if device == "npu" else "sdpa"
    model = AutoModel.from_pretrained(
        model_path, local_files_only=True, torch_dtype=dtype,
        trust_remote_code=spec.get("trust_remote_code", False),
        **({} if spec.get("trust_remote_code") else {"attn_implementation": attention}),
    ).to(device).eval()
    model.config.use_cache = False
    folder = output / system / "embeddings"
    folder.mkdir(parents=True, exist_ok=True)
    signature = digest({"config": config, "revision": lock["revision"], "device": device, "dtype": str(dtype), "documents": digest(documents), "queries": digest(query_texts)})
    # Batch boundaries can change without changing the length-sorted resume order.
    encoding_spec = spec if runtime_batch_size is None else {**spec, "batch_size": runtime_batch_size}
    if benchmark_size:
        _, stats = encode_texts(documents, tokenizer, model, encoding_spec, config, device, folder, "benchmark", signature, benchmark_size)
        return None, None, {"model": lock, "device": device, "dtype": str(dtype), "benchmark": stats}
    docs, doc_stats = encode_texts(documents, tokenizer, model, encoding_spec, config, device, folder, "documents", signature)
    prompted = [spec["query_prefix"] + text for text in query_texts]
    qvecs, query_stats = encode_texts(prompted, tokenizer, model, encoding_spec, config, device, folder, "queries", signature)
    # No approximate index: score against every corpus document in small blocks.
    started = time.perf_counter()
    ranks, values = exact_dense_search(docs, qvecs, config["top_k"], config["query_block_size"])
    details = {"model": lock, "device": device, "dtype": str(dtype), "pooling": spec["pooling"], "dimension": spec["dimension"],
               "query_prefix": spec["query_prefix"], "max_length": model_max_length(config, spec), "document_encoding": doc_stats,
               "query_encoding": query_stats, "search_seconds": time.perf_counter() - started, "search": "exact normalized float32 dot product; no ANN"}
    if device == "npu":
        details.update(device_name=torch.npu.get_device_name(), device_index=torch.npu.current_device(),
                       attention=model.config._attn_implementation)
    del model
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "npu":
        torch.npu.empty_cache()
    return ranks, values, details


def exact_dense_search(documents, queries, top_k, block_size=64):
    k = min(top_k, len(documents))
    ranks = np.empty((len(queries), k), dtype=np.int32)
    scores = np.empty(ranks.shape, dtype=np.float32)
    for start in range(0, len(queries), block_size):
        matrix = np.asarray(queries[start:start + block_size], dtype=np.float32) @ documents.T
        for j, row in enumerate(matrix):
            indices = top_indices(row, k)
            ranks[start + j] = indices
            scores[start + j] = row[indices]
    return ranks, scores


def metrics_for_ranking(ranking, gold):
    if not gold:
        raise ValueError("Empty Gold: cannot define these query-level metrics")
    gains = [int(doc in gold) for doc in ranking]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(gold))))
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:10]))
    first = next((i for i, g in enumerate(gains[:10], 1) if g), None)
    hits, ap = 0, 0.0
    for i, g in enumerate(gains[:100], 1):
        if g:
            hits += 1
            ap += hits / i
    return {"ndcg_at_10": dcg / ideal, "recall_at_10": sum(gains[:10]) / len(gold),
            "recall_at_100": sum(gains[:100]) / len(gold), "recall_at_1000": sum(gains[:1000]) / len(gold),
            "mrr_at_10": 1 / first if first else 0.0, "map_at_100": ap / min(len(gold), 100)}


def evaluate(ranks, doc_ids, queries, gold, metadata):
    rows = []
    for i, q in enumerate(queries):
        qid, m = q["id"], metadata[q["id"]]
        row = {"query_id": qid, "template_id": m["template_id"], "gold_count": len(gold[qid]),
               "gold_depends_on_inferred_false": m["gold_depends_on_inferred_false"]}
        row.update(metrics_for_ranking([doc_ids[j] for j in ranks[i]], gold[qid]))
        rows.append(row)
    summary = []
    groups = {"overall": rows, "atomic_Q1": [r for r in rows if r["template_id"] == "Q1"],
              "compositional_Q2_Q12": [r for r in rows if r["template_id"] != "Q1"],
              "depends_on_inferred_false": [r for r in rows if r["gold_depends_on_inferred_false"]],
              "without_inferred_false_dependency": [r for r in rows if not r["gold_depends_on_inferred_false"]]}
    for template in [f"Q{i}" for i in range(1, 13)]:
        groups[template] = [r for r in rows if r["template_id"] == template]
    for group, subset in groups.items():
        if subset:
            summary.append({"group": group, "query_count": len(subset), **{m: float(np.mean([r[m] for r in subset])) for m in METRICS}})
    templates = [r for r in summary if re.fullmatch(r"Q\d+", r["group"])]
    summary.append({"group": "template_macro_Q1_Q12", "query_count": len(rows), **{m: float(np.mean([r[m] for r in templates])) for m in METRICS}})
    return rows, summary


def export_ranking(path, ranks, scores, doc_ids, query_ids):
    temp = path.with_name(path.name + ".partial")
    schema = pa.schema([("query_id", pa.string()), ("corpus_id", pa.string()), ("rank", pa.int32()), ("score", pa.float32())])
    with pq.ParquetWriter(temp, schema, compression="zstd") as writer:
        for start in range(0, len(query_ids), 32):
            n = min(32, len(query_ids) - start)
            k = ranks.shape[1]
            table = pa.Table.from_arrays([
                pa.array(np.repeat(query_ids[start:start + n], k)), pa.array(np.asarray(doc_ids)[ranks[start:start + n].ravel()]),
                pa.array(np.tile(np.arange(1, k + 1, dtype=np.int32), n)), pa.array(scores[start:start + n].ravel()),
            ], schema=schema)
            writer.write_table(table)
    temp.replace(path)


def write_comparison(output, config):
    summaries = []
    by_system = {}
    for system in config["systems"]:
        path = output / system / "metrics.json"
        if path.is_file():
            result = json.loads(path.read_text())
            by_system[system] = result
            summaries.extend({"system": system, **r} for r in result["summary"])
    if summaries:
        write_csv(output / "comparison.csv", summaries)
        lines = ["# 基础检索方法：当前 Gold 下的评测结果", "", "数值为 0–1。未标注项在指标计算中按 0 计分。", "",
                 "| 方法 | 输入上限 | 查询数 | nDCG@10 | Recall@100 | Recall@1000 |", "|---|---|---:|---:|---:|---:|"]
        for system, result in by_system.items():
            r = next(r for r in result["summary"] if r["group"] == "overall")
            limit = result["details"].get("max_length")
            input_limit = f"{limit:,} tokens" if limit is not None else "全文"
            lines.append(f"| {system} | {input_limit} | {r['query_count']} | {r['ndcg_at_10']:.4f} | {r['recall_at_100']:.4f} | {r['recall_at_1000']:.4f} |")
        lines += ["", "稠密模型按各自 tokenizer 截断，输入上限包含特殊符号及查询指令。", "", "分模板及标签依赖分组结果见 comparison.csv。运行配置、模型版本、耗时及截断统计见各方法 metrics.json。", ""]
        (output / "RESULTS.md").write_text("\n".join(lines))


def environment():
    packages = {}
    for name in ["numpy", "scipy", "pyarrow", "jieba", "torch", "torch_npu", "transformers", "huggingface_hub", "safetensors"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(), "packages": packages}
    if packages["torch"]:
        import torch
        result.update(mps_built=torch.backends.mps.is_built(), mps_available=torch.backends.mps.is_available(), cuda_available=torch.cuda.is_available())
    return result


def load_config(path):
    config = json.loads((ROOT / path).read_text())
    parent = config.pop("extends", None)
    if parent is None:
        return config
    base = load_config(parent)
    return {**base, **config, "systems": base["systems"] + config["systems"],
            "models": {**base["models"], **config["models"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--systems", nargs="+", help="Run only these systems from the selected configuration")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda", "npu"], default="auto")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--benchmark", type=int, default=0, help="Sample this many document lengths; do not produce evaluation results")
    parser.add_argument("--m3-smoke-per-template", type=int, help="Score the full corpus for a shared BGE-M3 query sample")
    parser.add_argument("--m3-max-new-shards", type=int, help="Pause after this many newly scored document shards")
    parser.add_argument("--runtime-batch-size", type=int,
                        help="Override the initial dense encoding batch size without changing the config or checkpoint signature")
    args = parser.parse_args()
    dense_options = {}
    if args.runtime_batch_size is not None:
        if args.runtime_batch_size < 1:
            parser.error("--runtime-batch-size must be at least 1")
        dense_options["runtime_batch_size"] = args.runtime_batch_size
    config = load_config(args.config)
    systems = args.systems or config["systems"]
    unknown = set(systems) - set(config["systems"])
    if unknown:
        parser.error(f"Systems absent from {args.config}: {', '.join(sorted(unknown))}")
    m3_systems = [s for s in systems if config["models"].get(s, {}).get("m3_mode")]
    if args.m3_smoke_per_template is not None or args.m3_max_new_shards is not None:
        if (not m3_systems or len(m3_systems) != len(systems) or args.benchmark or args.prepare_only
                or args.download_only or any(n is not None and n < 1
                                            for n in (args.m3_smoke_per_template, args.m3_max_new_shards))):
            parser.error("M3 retrieval sampling and shard limits require positive values and only BGE-M3 systems")
    full_output = ROOT / config["output_dir"]
    output = (full_output / f"m3-smoke-{args.m3_smoke_per_template}-per-template"
              if args.m3_smoke_per_template else full_output)
    output.mkdir(parents=True, exist_ok=True)
    (ROOT / ".cache").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[logging.StreamHandler(), logging.FileHandler(output / "experiment.log")])
    signature_path = output / "config.json"
    if signature_path.exists() and json.loads(signature_path.read_text()) != config:
        raise ValueError("Output directory belongs to a different configuration")
    atomic_json(signature_path, config)
    if args.download_only:
        for system in systems:
            if system in config["models"]:
                path, lock = resolve_model(system, config["models"][system], args.offline)
                LOG.info("Model downloaded: %s %s %s", system, lock["revision"], path)
        return
    corpus, queries, gold, metadata, dataset = prepare_dataset(config)
    dataset_path = output / "dataset.json"
    if dataset_path.is_file() and json.loads(dataset_path.read_text())["archive_sha256"] != dataset["archive_sha256"]:
        raise ValueError("Dataset changed; use a new output directory")
    atomic_json(dataset_path, dataset)
    atomic_json(output / "environment.json", environment())
    if args.prepare_only:
        return
    if args.m3_smoke_per_template:
        from zhquest_common import select_queries
        queries = select_queries(queries, metadata, args.m3_smoke_per_template, config["seed"])
    doc_ids = [r["id"] for r in corpus]
    query_ids = [r["id"] for r in queries]
    # These are the only payloads passed to retrieval code.
    documents = [r["title"] + "\n" + r["text"] for r in corpus]
    query_texts = [r["text"] for r in queries]
    source_hash = file_sha(Path(__file__))
    m3_hash = digest([source_hash, file_sha(ROOT / "m3_retrieval.py")]) if m3_systems else None
    m3_results = None
    for system in systems:
        folder = output / system
        folder.mkdir(exist_ok=True)
        metrics_path = folder / "metrics.json"
        implementation_hash = m3_hash if system in m3_systems else source_hash
        if metrics_path.is_file() and not args.benchmark:
            completed = json.loads(metrics_path.read_text())
            if completed["source_sha256"] != implementation_hash:
                raise ValueError(f"Source changed since completed run: {system}; use a new experiment output directory")
            LOG.info("Skipping completed system: %s", system)
            continue
        started = time.perf_counter()
        LOG.info("Starting %s", system)
        if system == "bm25":
            if args.benchmark:
                continue
            ranks, scores, details = bm25_rank(documents, query_texts, config, output)
        elif config["models"][system].get("m3_mode"):
            from m3_retrieval import m3_rank_many
            if args.benchmark:
                result = m3_rank_many(documents, query_texts, [system], config, args.device,
                                      args.offline, args.benchmark, **dense_options)
                ranks, scores, details = result[system]
            else:
                if m3_results is None:
                    modes = sorted(config["models"][name]["m3_mode"] for name in m3_systems)
                    m3_results = m3_rank_many(
                        documents, query_texts, m3_systems, config, args.device, args.offline,
                        checkpoint=output / "m3-checkpoints" / "-".join(modes),
                        document_cache=full_output / "m3-document-vectors",
                        stop_after_shards=args.m3_max_new_shards, check_reference=True, **dense_options,
                    )
                    if not m3_results:
                        LOG.info("BGE-M3 paused at the saved document checkpoint")
                        return
                ranks, scores, details = m3_results[system]
        else:
            ranks, scores, details = dense_rank(documents, query_texts, system, config, output, args.device,
                                                args.offline, args.benchmark, **dense_options)
        if args.benchmark:
            atomic_json(folder / "benchmark.json", {"system": system, "details": details, "created_at_utc": now()})
            continue
        if ranks.shape != (len(queries), min(config["top_k"], len(corpus))) or scores.shape != ranks.shape:
            raise ValueError("Invalid result dimensions")
        if not np.isfinite(scores).all() or any(len(set(r)) != len(r) for r in ranks):
            raise ValueError("Invalid result scores or duplicate document IDs")
        per_query, summary = evaluate(ranks, doc_ids, queries, gold, metadata)
        write_csv(folder / "per_query.csv", per_query)
        write_csv(folder / "summary.csv", summary)
        export_ranking(folder / "ranking.parquet", ranks, scores, doc_ids, query_ids)
        if args.m3_smoke_per_template:
            from summarize_zhquest_v3_base import checked_ranks
            exported = folder / "ranking.parquet"
            np.testing.assert_array_equal(checked_ranks(exported, query_ids, doc_ids, config["top_k"]), ranks)
            saved_scores = pq.read_table(exported, columns=["score"])["score"].to_numpy()
            np.testing.assert_array_equal(saved_scores.reshape(scores.shape), scores)
            LOG.info("%s: verified exported Top-%d ranks and scores", system, config["top_k"])
        result = {"system": system, "completed_at_utc": now(), "source_sha256": implementation_hash,
                  "elapsed_seconds": time.perf_counter() - started, "details": details, "summary": summary,
                  "limitations": ["Model-generated, incomplete, unaudited Gold", "Unjudged treated as zero for metric computation only", "Queries dependent on inferred FALSE reported separately", "Dense prefix truncation and full-text BM25 differ in input coverage"]}
        atomic_json(metrics_path, result)
        write_comparison(output, config)
        LOG.info("Completed %s: %s", system, next(r for r in summary if r["group"] == "overall"))
    write_comparison(output, config)


if __name__ == "__main__":
    main()
