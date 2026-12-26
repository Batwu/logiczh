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
from zhquest.methods.retrieval import document_text, retrieve
from zhquest.methods.retrieval.logicol import Export, load_logicol, read_export
from zhquest.evaluation.evaluator import finish_run
from zhquest.evaluation.grouping import evaluate  # Public compatibility import.
from zhquest.methods.cache import methods_hash
from summarize_zhquest_v3_base import checked_ranks
from zhquest.data.sampling import freeze_sample, select_queries


OUTPUT = ROOT / "results/zhquest-3.4-logicol-v2"


def run(checkpoint, output_dir=None, device="auto", batch_size=None, per_template=None):
    if (batch_size is not None and batch_size < 1) or (per_template is not None and per_template < 1):
        raise ValueError("batch_size and per_template must be positive")
    started = time.perf_counter()
    checkpoint = Path(checkpoint).resolve()
    logging.info("Checking local LogiCoL export at %s", checkpoint)
    export = Export.inspect(checkpoint)
    revision = export.revision
    scope = "full" if per_template is None else f"smoke-{per_template}-per-template"
    output = (Path(output_dir) if output_dir else
              OUTPUT / f"{checkpoint.name}-{revision[:12]}" / scope)
    config = load_config(DEFAULT_CONFIG)
    data = load_dataset(config)
    inputs = MethodInput.from_dataset(data, "logicol")
    corpus, dataset = inputs.corpus, data.summary
    queries = select_queries(inputs.queries, data.metadata, per_template, config["seed"])
    doc_ids = [row["id"] for row in corpus]
    query_ids = [row["id"] for row in queries]
    sources = {name: file_sha(ROOT / name) for name in
               (Path(__file__).name, "run_experiment.py", "zhquest/data/sampling.py")}
    sources["zhquest/methods"] = methods_hash()
    documents = [document_text(row) for row in corpus]
    texts = [row["text"] for row in queries]
    backend, settings = load_logicol(export, config, documents, texts, output, device, batch_size)
    settings.update(dataset_sha256=dataset["dataset_sha256"], scope=scope,
                    query_ids_sha256=digest(query_ids), source_sha256=sources)
    manifest = output / "config.json"
    if output.exists() and any(output.iterdir()):
        if not manifest.is_file() or json.loads(manifest.read_text()) != settings:
            raise ValueError(f"Different model, dataset or settings. Use a new --output-dir: {output}")
    freeze_sample(output, data, queries, config["seed"], per_template)
    atomic_json(manifest, settings)
    atomic_json(output / "dataset.json", dataset)
    logging.info("Retrieving for %d queries against %d documents on %s", len(queries), len(corpus), backend.device)
    ranks, scores, details = retrieve(backend, documents, texts, config["top_k"])["logicol"]
    ranking = output / "ranking.parquet"
    export_ranking(ranking, ranks, scores, doc_ids, query_ids)
    np.testing.assert_array_equal(checked_ranks(ranking, query_ids, doc_ids, ranks.shape[1]), ranks)
    summary = finish_run(output, data, "logicol", query_ids, config["top_k"], variant=revision,
                              elapsed_seconds=time.perf_counter() - started)["summary"]
    atomic_json(output / "metrics.json", {
        "system": "logicol", "checkpoint": str(checkpoint), **settings,
        "batch_size": backend.spec["batch_size"],
        "completed_at_utc": now(), "elapsed_seconds": time.perf_counter() - started,
        "document_count": len(doc_ids), "query_count": len(query_ids),
        "document_encoding": details["document_encoding"], "query_encoding": details["query_encoding"], "summary": summary,
    })
    logging.info("LogiCoL results in %s: %s", output, summary[0])
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local exported epoch-N directory")
    parser.add_argument("--output-dir", type=Path, help="Exact result directory for this checkpoint and sample")
    parser.add_argument("--device", default="auto", type=device_name)
    parser.add_argument("--batch-size", type=int, help="Override the matching Qwen3 batch size")
    parser.add_argument("--per-template", type=int, help="Sample N queries per template over the entire corpus")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return run(**vars(args))


if __name__ == "__main__":
    main()
