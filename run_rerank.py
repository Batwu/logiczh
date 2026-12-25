#!/usr/bin/env python3
"""Rerank a single frozen Top-K pool per Base retriever on ZhQuest v3."""
import argparse
import gc
import json
import logging
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from rerank_models import LENGTHS, PointwiseReranker
from run_experiment import (
    DEFAULT_CONFIG, ROOT, atomic_json, choose_device, digest, evaluate, export_ranking,
    file_sha, load_config, prepare_dataset, write_csv,
)
from zhquest_common import select_queries


METHODS = (*LENGTHS, "nsir", "orlog")


def freeze_json(path, content):
    if path.is_file() and json.loads(path.read_text()) != content:
        raise ValueError(f"Settings or inputs changed: {path}. Choose a new output directory.")
    atomic_json(path, content)


def ranking_source(system, directories, dataset_sha):
    for directory in directories:
        path = directory / system / "ranking.parquet"
        if not path.is_file() or not (path.parent / "metrics.json").is_file():
            continue
        dataset = json.loads((directory / "dataset.json").read_text())
        if dataset["archive_sha256"] != dataset_sha:
            raise ValueError(f"Ranking uses a different dataset archive: {path}")
        return path
    raise FileNotFoundError(f"No completed Base ranking for {system} in {', '.join(map(str, directories))}")


def load_candidates(path, query_ids, document_ids, top_k):
    selected = pq.read_table(path, columns=["query_id", "corpus_id", "rank", "score"],
                             filters=[("query_id", "in", list(query_ids)), ("rank", "<=", top_k)])
    pools = {qid: [] for qid in query_ids}
    for row in selected.to_pylist():
        pools[row["query_id"]].append((row["rank"], row["corpus_id"], row["score"]))
    for qid, rows in pools.items():
        rows.sort(key=lambda row: row[0])
        if ([row[0] for row in rows] != list(range(1, top_k + 1))
                or len({row[1] for row in rows}) != top_k
                or any(row[1] not in document_ids or not math.isfinite(row[2]) for row in rows)):
            raise ValueError(f"Invalid Top-{top_k} pool for {qid} in {path}")
    return {qid: [[doc, score] for _, doc, score in rows] for qid, rows in pools.items()}


def run_method(method, scorer, output, pool, queries, corpus, gold, metadata, config):
    output.mkdir(parents=True, exist_ok=True)
    freeze_json(output / "config.json", {**config, "method": method, "model_settings": scorer.info if scorer else {}})
    partial = output / "per_query"
    partial.mkdir(exist_ok=True)
    doc_ids = list(corpus)
    doc_indices = {doc: idx for idx, doc in enumerate(doc_ids)}
    rankings, values, coverage = [], [], []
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
            scores, trace = scorer.score(row["text"], [corpus[doc] for doc in base_docs]) if scorer else (base_scores, {})
            if scores is None:
                scores = base_scores
            if len(scores) != len(base_docs) or not all(math.isfinite(score) for score in scores):
                raise ValueError(f"{method} returned invalid scores for {qid}")
            saved = {"query_id": qid, "base_order": base_docs, "scores_in_base_order": scores, "trace": trace}
            atomic_json(path, saved)
        scores = saved["scores_in_base_order"]
        fallback = bool(saved["trace"].get("fallback"))
        fallbacks += fallback
        order = list(range(len(base_docs))) if scorer is None or fallback else sorted(
            range(len(base_docs)), key=lambda i: -scores[i]
        )
        rankings.append([doc_indices[base_docs[i]] for i in order])
        values.append([scores[i] for i in order])
        coverage.append(len(set(base_docs) & gold[qid]) / len(gold[qid]))
        if (idx + 1) % 25 == 0:
            logging.info("%s: %d/%d queries", method, idx + 1, len(queries))
    ranks = np.asarray(rankings, dtype=np.int32)
    per_query, summary = evaluate(ranks, doc_ids, queries, gold, metadata)
    omitted = {"recall_at_100", "recall_at_1000", "map_at_100"}
    for row in [*per_query, *summary]:
        for field in omitted:
            row.pop(field, None)
    for row, recall in zip(per_query, coverage):
        row["candidate_recall"] = recall
    write_csv(output / "per_query.csv", per_query)
    write_csv(output / "summary.csv", summary)
    export_ranking(output / "ranking.parquet", ranks, np.asarray(values, dtype=np.float32),
                   doc_ids, [q["id"] for q in queries])
    atomic_json(output / "metrics.json", {"summary": summary, "fallbacks": fallbacks,
                                          "candidate_recall": float(np.mean(coverage)), **config})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiment_zhquest_v3_extended.json")
    parser.add_argument("--base-systems", nargs="+", required=True, help="Any systems in the Base configuration")
    parser.add_argument("--base-dir", action="append", type=Path, help="Repeat to search multiple Base result directories")
    parser.add_argument("--methods", nargs="+", choices=("base", *METHODS), default=list(LENGTHS))
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--per-template", type=int)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--parser-device", help="Optional separate device for the Qwen 32B FOL/query parser")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Freeze candidates without model inference")
    parser.add_argument("--output-dir", type=Path, default=Path("results/zhquest-v3-rerank-v1"))
    args = parser.parse_args()
    if args.top_k < 10 or args.batch_size < 1 or (args.per_template is not None and args.per_template < 1):
        parser.error("Require top-k >= 10, batch-size >= 1 and positive per-template")
    config = load_config(args.config)
    if set(args.base_systems) - set(config["systems"]):
        parser.error("All base-system IDs must appear in the selected Base configuration")
    directories = args.base_dir or [ROOT / config["output_dir"], ROOT / load_config(DEFAULT_CONFIG)["output_dir"]]
    corpus_rows, queries, gold, metadata, dataset = prepare_dataset(config)
    corpus = {row["id"]: row for row in corpus_rows}
    queries = select_queries(queries, metadata, args.per_template, config["seed"])
    ids = [row["id"] for row in queries]
    outputs = {}
    device = choose_device(args.device)
    parser_device = choose_device(args.parser_device) if args.parser_device else device
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for system in dict.fromkeys(args.base_systems):
        source = ranking_source(system, directories, dataset["archive_sha256"])
        pool = load_candidates(source, ids, corpus, args.top_k)
        folder = ROOT / args.output_dir / system / f"top-{args.top_k}"
        if args.per_template:
            folder = folder / f"smoke-{args.per_template}-per-template"
        folder.mkdir(parents=True, exist_ok=True)
        settings = {"base_system": system, "top_k": args.top_k, "archive_sha256": dataset["archive_sha256"],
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
            run_method(method, scorer, folder / method, pool, queries, corpus, gold, metadata,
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
