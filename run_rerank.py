#!/usr/bin/env python3
"""Rerank a single frozen Top-K pool per Base retriever on ZhQuest 3.4."""
import argparse
import gc
import json
import logging
import math
import time
from pathlib import Path

import numpy as np

from rerank_models import LENGTHS, PointwiseReranker
from run_experiment import (
    DEFAULT_CONFIG, ROOT, atomic_json, choose_device, digest, export_ranking,
    file_sha, load_config, write_csv,
)
from zhquest.data.candidates import load_candidates, ranking_source
from zhquest.data.dataset import load_dataset
from zhquest.data.sampling import freeze_sample, select_queries
from zhquest.io import freeze_json
from zhquest.evaluation.evaluator import finish_run
from zhquest.evaluation.rankings import query_state


METHODS = (*LENGTHS, "nsir", "orlog")


def run_method(method, scorer, output, pool, queries, corpus, data, config):
    output.mkdir(parents=True, exist_ok=True)
    freeze_json(output / "config.json", {**config, "method": method, "model_settings": scorer.info if scorer else {}})
    partial = output / "per_query"
    partial.mkdir(exist_ok=True)
    doc_ids = list(corpus)
    doc_indices = {doc: idx for idx, doc in enumerate(doc_ids)}
    rankings, values, states = [], [], []
    fallbacks = 0
    for idx, row in enumerate(queries):
        qid = row["id"]
        base_docs, base_scores = map(list, zip(*pool[qid]))
        path = partial / f"{idx:06d}.json"
        if path.is_file():
            saved = json.loads(path.read_text())
            if saved["query_id"] != qid or saved["base_order"] != base_docs:
                raise ValueError(f"Candidate mismatch in checkpoint {path}")
        else:
            start = time.monotonic()
            scores, trace = scorer.score(row["text"], [corpus[doc] for doc in base_docs]) if scorer else (base_scores, {})
            if scores is None:
                scores = base_scores
                trace = {**trace, "fallback": trace.get("fallback") or "no_scores"}
            if len(scores) != len(base_docs) or not all(math.isfinite(score) for score in scores):
                raise ValueError(f"{method} returned invalid scores for {qid}")
            saved = {"query_id": qid, "elapsed_seconds": time.monotonic() - start if scorer else None,
                     "base_order": base_docs, "scores_in_base_order": scores, "trace": trace}
            atomic_json(path, saved)
        scores = saved["scores_in_base_order"]
        fallback = bool(saved["trace"].get("fallback"))
        fallbacks += fallback
        order = list(range(len(base_docs))) if scorer is None or fallback else sorted(
            range(len(base_docs)), key=lambda i: -scores[i]
        )
        rankings.append([doc_indices[base_docs[i]] for i in order])
        values.append([scores[i] for i in order])
        states.append(query_state(qid, len(order), fallback=fallback, elapsed_seconds=saved.get("elapsed_seconds"),
                                  fallback_reason=str(saved["trace"]["fallback"]) if fallback else None))
        if (idx + 1) % 25 == 0:
            logging.info("%s: %d/%d queries", method, idx + 1, len(queries))
    ranks = np.asarray(rankings, dtype=np.int32)
    export_ranking(output / "ranking.parquet", ranks, np.asarray(values, dtype=np.float32),
                   doc_ids, [q["id"] for q in queries])
    report = finish_run(output, data, method, config["query_ids"], config["top_k"], states=states,
                        candidate_sha256=config["candidate_sha256"], variant=config["base_system"])
    atomic_json(output / "metrics.json", {"summary": report["summary"], "fallbacks": fallbacks,
                                          "candidate_recall": report["diagnostics"][0]["candidate_recall"], **config})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiment_zhquest_v3_extended.json")
    parser.add_argument("--base-systems", nargs="+", required=True, help="Any systems in the Base configuration")
    parser.add_argument("--base-dir", action="append", type=Path, help="Repeat to search multiple Base result directories")
    parser.add_argument("--methods", nargs="+", choices=("base", *METHODS), default=list(LENGTHS))
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--per-template", type=int)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--parser-device", help="Optional separate device for the Qwen 32B FOL/query parser")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Freeze candidates without model inference")
    parser.add_argument("--output-dir", type=Path, default=Path("results/zhquest-3.4-rerank-v1"))
    args = parser.parse_args()
    if args.top_k < 10 or args.batch_size < 1 or (args.per_template is not None and args.per_template < 1):
        parser.error("Require top-k >= 10, batch-size >= 1 and positive per-template")
    config = load_config(args.config)
    if set(args.base_systems) - set(config["systems"]):
        parser.error("All base-system IDs must appear in the selected Base configuration")
    directories = args.base_dir or [ROOT / config["output_dir"], ROOT / load_config(DEFAULT_CONFIG)["output_dir"]]
    data = load_dataset(config)
    dataset = data.summary
    corpus = {row["id"]: row for row in data.corpus}
    queries = select_queries(data.queries, data.metadata, args.per_template, config["seed"])
    ids = [row["id"] for row in queries]
    outputs = {}
    device = choose_device(args.device)
    parser_device = choose_device(args.parser_device) if args.parser_device else device
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for system in dict.fromkeys(args.base_systems):
        source = ranking_source(system, directories, dataset["dataset_sha256"])
        pool = load_candidates(source, ids, corpus, args.top_k)
        folder = ROOT / args.output_dir / system / f"top-{args.top_k}"
        if args.per_template:
            folder = folder / f"smoke-{args.per_template}-per-template"
        folder.mkdir(parents=True, exist_ok=True)
        freeze_sample(folder, data, queries, config["seed"], args.per_template)
        settings = {"base_system": system, "top_k": args.top_k, "dataset_sha256": dataset["dataset_sha256"],
                    "source_ranking_sha256": file_sha(source), "candidate_sha256": digest(pool), "query_ids": ids}
        freeze_json(folder / "candidates.json", {"settings": settings, "candidates": pool})
        outputs[system] = (folder, pool, settings)
        logging.info("%s: froze %d Top-%d candidate lists in %s", system, len(ids), args.top_k, folder)
    if args.prepare_only:
        return
    score_cache = ROOT / ".cache" / "zhquest-rerank-generation" / parser_device.replace(":", "-")
    score_cache.mkdir(parents=True, exist_ok=True)
    code = {name: file_sha(ROOT / name) for name in ("run_rerank.py", "rerank_models.py", "logic_rerankers.py")}
    for method in dict.fromkeys(("base", *args.methods)):
        if method == "nsir":
            from logic_rerankers import NSIR
            scorer = NSIR(device, args.offline, score_cache, parser_device)
        elif method == "orlog":
            from logic_rerankers import OrLog
            scorer = OrLog(device, args.offline, args.batch_size, score_cache, parser_device)
        else:
            scorer = None if method == "base" else PointwiseReranker(method, device, args.offline, args.batch_size)
        runtime = {"device": device, "batch_size": args.batch_size} if scorer is not None else {}
        for folder, pool, settings in outputs.values():
            run_method(method, scorer, folder / method, pool, queries, corpus, data,
                       {**settings, "source_sha256": code, **runtime})
        del scorer
        gc.collect()
    for folder, _, settings in outputs.values():
        comparison = []
        for method in ("base", *METHODS):
            path = folder / method / "metrics.json"
            if not path.is_file():
                continue
            metrics = json.loads(path.read_text())
            if any(metrics.get(key) != value for key, value in settings.items()):
                raise ValueError(f"Candidate mismatch in completed metrics: {path}")
            comparison.extend({"method": method, **row} for row in metrics["summary"])
        write_csv(folder / "comparison.csv", comparison)


if __name__ == "__main__":
    main()
