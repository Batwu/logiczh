#!/usr/bin/env python3
"""Evaluate a local LogiCoL training export against the entire ZhQuest 3.4 corpus."""
import argparse
from collections import defaultdict
import json
import logging
import math
from pathlib import Path
import time

import numpy as np

from zhquest.data.dataset import load_dataset
import run_experiment as base
from summarize_zhquest_v3_base import checked_ranks
from zhquest.data.sampling import freeze_sample, select_queries


OUTPUT = base.ROOT / "results/zhquest-3.4-logicol-v1"


def read_export(folder):
    """Validate the inference contract written by logicol.train.export."""
    for name in ("retrieval.json", "config.json", "tokenizer_config.json", "tokenizer.json"):
        if not (folder / name).is_file():
            raise ValueError(f"Missing {name} in {folder}. Use an exported epoch directory, not state/epoch-N.")
    retrieval = json.loads((folder / "retrieval.json").read_text())
    instruction = retrieval.get("instruction")
    expected = f"Instruct: {instruction}\nQuery:" if instruction else ""
    length = retrieval.get("max_length")
    if (not isinstance(instruction, str) or retrieval.get("query_prefix") != expected
            or retrieval.get("pooling") != "last_token" or retrieval.get("normalize") is not True
            or retrieval.get("document_format") != "title\ntext"
            or type(length) is not int or length < 1):
        raise ValueError("Invalid or unsupported LogiCoL retrieval.json")
    config = json.loads((folder / "config.json").read_text())
    if config.get("model_type") != "qwen3":
        raise ValueError("Expected a Qwen3 encoder")
    weights = folder / "model.safetensors"
    index = folder / "model.safetensors.index.json"
    if weights.is_file() == index.is_file():
        raise ValueError("Expected exactly one single-file or sharded safetensors export")
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards or any(Path(name).name != name or not name.endswith(".safetensors")
                             or not (folder / name).is_file() for name in shards):
            raise ValueError("Invalid or incomplete safetensors shards")
    # Include tokenizer assets and every weight shard, even when an epoch is replaced in place.
    files = {p.name: base.file_sha(p) for p in sorted(folder.iterdir())
             if p.is_file() and p.suffix in {".json", ".safetensors", ".txt", ".model"}}
    return retrieval, files


def load_encoder(folder, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("Exported tokenizer has no padding or EOS token")
    dtype = torch.float32 if device == "cpu" else torch.float16
    if device.startswith("cuda") and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    model, info = AutoModel.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, output_loading_info=True,
        torch_dtype=dtype, attn_implementation="eager" if device.startswith("npu") else "sdpa",
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"Incompatible LogiCoL weights ({key}): {info[key]}")
    model.config.use_cache = False
    return tokenizer, model.to(device).eval()


def evaluate(ranks, doc_ids, queries, gold, metadata):
    """Keep the Base metrics and add the comparison table's two @50 columns."""
    rows, summary = base.evaluate(ranks, doc_ids, queries, gold, metadata)
    groups = defaultdict(list)
    discounts = [1 / math.log2(i + 2) for i in range(50)]
    for row, ranking in zip(rows, ranks):
        relevant = gold[row["query_id"]]
        gains = [doc_ids[i] in relevant for i in ranking[:50]]
        dcg = sum(w for w, hit in zip(discounts, gains) if hit)
        row["ndcg_at_50"] = dcg / sum(discounts[:len(relevant)])
        row["recall_at_50"] = sum(gains) / len(relevant)
        template = row["template_id"]
        groups["overall"].append(row)
        groups[template].append(row)
        groups[row["domain"]].append(row)
        groups["atomic_Q1" if template == "Q1" else "compositional_Q2_Q12"].append(row)
        groups["with_negation" if row["has_not"]
               else "without_negation"].append(row)
    # Average template means, so large templates do not dominate the macro score.
    templates = {row["template_id"] for row in rows}
    groups["template_macro_Q1_Q12"] = [item for item in summary if item["group"] in templates]
    for item in sorted(summary, key=lambda r: r["group"] == "template_macro_Q1_Q12"):
        subset = groups[item["group"]]
        for key in ("ndcg_at_50", "recall_at_50"):
            item[key] = float(np.mean([r[key] for r in subset]))
    return rows, summary


def run(checkpoint, output_dir=None, device="auto", batch_size=4, per_template=None):
    import torch

    if batch_size < 1 or (per_template is not None and per_template < 1):
        raise ValueError("batch_size and per_template must be positive")
    started = time.perf_counter()
    checkpoint = Path(checkpoint).resolve()
    logging.info("Checking local LogiCoL export at %s", checkpoint)
    retrieval, files = read_export(checkpoint)
    revision = base.digest(files)
    scope = "full" if per_template is None else f"smoke-{per_template}-per-template"
    output = (Path(output_dir) if output_dir else
              OUTPUT / f"{checkpoint.name}-{revision[:12]}" / scope)
    config = base.load_config(base.DEFAULT_CONFIG)
    torch.set_num_threads(config["torch_threads"])
    device = base.choose_device(device)
    data = load_dataset(config)
    corpus, dataset = data.corpus, data.summary
    queries = select_queries(data.queries, data.metadata, per_template, config["seed"])
    doc_ids = [row["id"] for row in corpus]
    query_ids = [row["id"] for row in queries]
    tokenizer, model = load_encoder(checkpoint, device)
    spec = {**retrieval, "dimension": model.config.hidden_size, "batch_size": batch_size}
    sources = {name: base.file_sha(base.ROOT / name) for name in
               (Path(__file__).name, "run_experiment.py", "zhquest/data/sampling.py")}
    settings = {"checkpoint_sha256": revision, "files_sha256": files, "retrieval": retrieval,
                "dataset_sha256": dataset["dataset_sha256"], "scope": scope, "top_k": config["top_k"],
                "query_ids_sha256": base.digest(query_ids), "device": device, "dtype": str(model.dtype),
                "dimension": spec["dimension"], "source_sha256": sources}
    manifest = output / "config.json"
    if output.exists() and any(output.iterdir()):
        if not manifest.is_file() or json.loads(manifest.read_text()) != settings:
            raise ValueError(f"Different model, dataset or settings. Use a new --output-dir: {output}")
    freeze_sample(output, data, queries, config["seed"], per_template)
    base.atomic_json(manifest, settings)
    base.atomic_json(output / "dataset.json", dataset)
    logging.info("Retrieving for %d queries against %d documents on %s", len(queries), len(corpus), device)
    cache = output / "embeddings"
    cache.mkdir(exist_ok=True)
    signature = base.digest(settings)
    documents = [(row["title"] + "\n" + row["text"]).strip() for row in corpus]
    prompted = [retrieval["query_prefix"] + row["text"] for row in queries]
    docs, doc_stats = base.encode_texts(documents, tokenizer, model, spec, config, device,
                                        cache, "documents", signature)
    vectors, query_stats = base.encode_texts(prompted, tokenizer, model, spec, config, device,
                                            cache, "queries", signature)
    ranks, scores = base.exact_dense_search(docs, vectors, config["top_k"], config["query_block_size"])
    rows, summary = evaluate(ranks, doc_ids, queries, data.labels.positive, data.metadata)
    ranking = output / "ranking.parquet"
    base.export_ranking(ranking, ranks, scores, doc_ids, query_ids)
    np.testing.assert_array_equal(checked_ranks(ranking, query_ids, doc_ids, ranks.shape[1]), ranks)
    base.write_csv(output / "per_query.csv", rows)
    base.write_csv(output / "summary.csv", summary)
    base.atomic_json(output / "metrics.json", {
        "system": "logicol", "checkpoint": str(checkpoint), **settings,
        "completed_at_utc": base.now(), "elapsed_seconds": time.perf_counter() - started,
        "document_count": len(doc_ids), "query_count": len(query_ids),
        "document_encoding": doc_stats, "query_encoding": query_stats, "summary": summary,
    })
    logging.info("LogiCoL results in %s: %s", output, summary[0])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local exported epoch-N directory")
    parser.add_argument("--output-dir", type=Path, help="Exact result directory for this checkpoint and sample")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps", "npu"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--per-template", type=int, help="Sample N queries per template over the entire corpus")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(**vars(args))


if __name__ == "__main__":
    main()
