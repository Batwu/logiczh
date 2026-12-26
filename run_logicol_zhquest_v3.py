#!/usr/bin/env python3
"""Evaluate a local LogiCoL training export against the entire ZhQuest 3.4 corpus."""
import argparse
import json
import logging
from pathlib import Path
import time

import numpy as np

from zhquest.data.dataset import load_dataset
from zhquest.methods.base import MethodInput, export_ranking
from zhquest.io import atomic_json, digest, file_sha, now
from zhquest.methods.config import DEFAULT_CONFIG, ROOT, device_name, load_config
from zhquest.methods.resources import choose_device, read_export, load_encoder
from zhquest.methods.encoding import encode_texts, exact_dense_search
from zhquest.evaluation.evaluator import finish_run
from zhquest.evaluation.grouping import evaluate  # Public compatibility import.
from zhquest.methods.cache import methods_hash
from summarize_zhquest_v3_base import checked_ranks
from zhquest.data.sampling import freeze_sample, select_queries


OUTPUT = ROOT / "results/zhquest-3.4-logicol-v1"


def run(checkpoint, output_dir=None, device="auto", batch_size=4, per_template=None):
    import torch

    if batch_size < 1 or (per_template is not None and per_template < 1):
        raise ValueError("batch_size and per_template must be positive")
    started = time.perf_counter()
    checkpoint = Path(checkpoint).resolve()
    logging.info("Checking local LogiCoL export at %s", checkpoint)
    retrieval, files = read_export(checkpoint)
    revision = digest(files)
    scope = "full" if per_template is None else f"smoke-{per_template}-per-template"
    output = (Path(output_dir) if output_dir else
              OUTPUT / f"{checkpoint.name}-{revision[:12]}" / scope)
    config = load_config(DEFAULT_CONFIG)
    torch.set_num_threads(config["torch_threads"])
    device = choose_device(device)
    data = load_dataset(config)
    inputs = MethodInput.from_dataset(data, "logicol")
    corpus, dataset = inputs.corpus, data.summary
    queries = select_queries(inputs.queries, data.metadata, per_template, config["seed"])
    doc_ids = [row["id"] for row in corpus]
    query_ids = [row["id"] for row in queries]
    tokenizer, model = load_encoder(checkpoint, device)
    spec = {**retrieval, "dimension": model.config.hidden_size, "batch_size": batch_size}
    sources = {name: file_sha(ROOT / name) for name in
               (Path(__file__).name, "run_experiment.py", "zhquest/data/sampling.py")}
    sources["zhquest/methods"] = methods_hash()
    settings = {"checkpoint_sha256": revision, "files_sha256": files, "retrieval": retrieval,
                "dataset_sha256": dataset["dataset_sha256"], "scope": scope, "top_k": config["top_k"],
                "query_ids_sha256": digest(query_ids), "device": device, "dtype": str(model.dtype),
                "dimension": spec["dimension"], "source_sha256": sources}
    manifest = output / "config.json"
    if output.exists() and any(output.iterdir()):
        if not manifest.is_file() or json.loads(manifest.read_text()) != settings:
            raise ValueError(f"Different model, dataset or settings. Use a new --output-dir: {output}")
    freeze_sample(output, data, queries, config["seed"], per_template)
    atomic_json(manifest, settings)
    atomic_json(output / "dataset.json", dataset)
    logging.info("Retrieving for %d queries against %d documents on %s", len(queries), len(corpus), device)
    cache = output / "embeddings"
    cache.mkdir(exist_ok=True)
    signature = digest(settings)
    documents = [(row["title"] + "\n" + row["text"]).strip() for row in corpus]
    prompted = [retrieval["query_prefix"] + row["text"] for row in queries]
    docs, doc_stats = encode_texts(documents, tokenizer, model, spec, config, device,
                                        cache, "documents", signature)
    vectors, query_stats = encode_texts(prompted, tokenizer, model, spec, config, device,
                                            cache, "queries", signature)
    ranks, scores = exact_dense_search(docs, vectors, config["top_k"], config["query_block_size"])
    ranking = output / "ranking.parquet"
    export_ranking(ranking, ranks, scores, doc_ids, query_ids)
    np.testing.assert_array_equal(checked_ranks(ranking, query_ids, doc_ids, ranks.shape[1]), ranks)
    summary = finish_run(output, data, "logicol", query_ids, config["top_k"], variant=revision,
                              elapsed_seconds=time.perf_counter() - started)["summary"]
    atomic_json(output / "metrics.json", {
        "system": "logicol", "checkpoint": str(checkpoint), **settings,
        "completed_at_utc": now(), "elapsed_seconds": time.perf_counter() - started,
        "document_count": len(doc_ids), "query_count": len(query_ids),
        "document_encoding": doc_stats, "query_encoding": query_stats, "summary": summary,
    })
    logging.info("LogiCoL results in %s: %s", output, summary[0])
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local exported epoch-N directory")
    parser.add_argument("--output-dir", type=Path, help="Exact result directory for this checkpoint and sample")
    parser.add_argument("--device", default="auto", type=device_name)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--per-template", type=int, help="Sample N queries per template over the entire corpus")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return run(**vars(args))


if __name__ == "__main__":
    main()
