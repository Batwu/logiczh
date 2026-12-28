"""Prepare shared Base pools and run one scorer at a time across all of them."""
import gc
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from zhquest.data.candidates import load_candidates, ranking_source
from zhquest.data.dataset import load_dataset
from zhquest.data.sampling import freeze_sample, select_queries
from zhquest.evaluation.reports import write_csv
from zhquest.io import digest, file_sha, freeze_json
from ..base import MethodInput
from ..cache import cache_dir
from ..config import ROOT
from ..registry import RERANKERS
from ..resources import choose_device, empty_device_cache
from .core import checkpoint_path, reusable_checkpoint, run_pool
from .pointwise import PointwiseReranker


@dataclass(frozen=True)
class CandidatePool:
    folder: Path
    inputs: MethodInput
    settings: dict


def prepare_pools(args, config, data):
    directories = args.base_dir or [ROOT / config["output_dir"]]
    dataset = data.summary
    corpus = {row["id"] for row in data.corpus}
    queries = select_queries(data.queries, data.metadata, args.per_template, config["seed"])
    ids = [row["id"] for row in queries]
    pools = []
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
        inputs = MethodInput.for_candidates(queries, data.corpus, pool)
        pools.append(CandidatePool(folder, inputs, settings))
        logging.info("%s: froze %d Top-%d candidate lists in %s", system, len(ids), args.top_k, folder)
    return pools


def load_scorer(method, device, parser_device, offline, batch_size, config, nsir_concurrency=10):
    if method == "nsir":
        from .nsir import NSIR
        return NSIR(device, offline, config, batch_size, concurrency=nsir_concurrency)
    if method == "orlog":
        cache = cache_dir("orlog", "qwen3-32b", "parses")
        from .orlog import OrLog
        return OrLog(device, offline, batch_size, cache, parser_device)
    return PointwiseReranker(method, device, offline, batch_size)


def pending_orlog_queries(pools):
    for pool in pools:
        partial = pool.folder / "orlog" / "per_query"
        for idx, query in enumerate(pool.inputs.queries):
            qid = query["id"]
            docs = [doc for doc, _ in pool.inputs.candidates[qid]]
            if reusable_checkpoint(checkpoint_path(partial, idx), qid, docs) is None:
                yield query["text"]


def write_comparison(pool):
    comparison = []
    for method in ("base", *RERANKERS):
        path = pool.folder / method / "metrics.json"
        if not path.is_file():
            continue
        metrics = json.loads(path.read_text())
        if any(metrics.get(key) != value for key, value in pool.settings.items()):
            raise ValueError(f"Candidate mismatch in completed metrics: {path}")
        comparison.extend({"method": method, **row} for row in metrics["summary"])
    write_csv(pool.folder / "comparison.csv", comparison)


def run(args, config):
    data = load_dataset(config)
    pools = prepare_pools(args, config, data)
    if args.prepare_only:
        return
    device = choose_device(args.device)
    parser_device = choose_device(args.parser_device) if args.parser_device else device
    for method in dict.fromkeys(("base", *args.methods)):
        scorer = None
        try:
            runtime = {}
            if method != "base":
                batch_size = args.batch_size or (4 if method == "nsir" else 2)
                scorer = load_scorer(method, device, parser_device, args.offline, batch_size, config,
                                     nsir_concurrency=args.nsir_concurrency)
                runtime = {"device": device, "batch_size": batch_size}
                if method == "orlog":
                    scorer.prepare(pending_orlog_queries(pools))
            for pool in pools:
                run_pool(method, scorer, pool.folder / method, pool.inputs, data,
                         {**pool.settings, **runtime})
        finally:
            if hasattr(scorer, "close"):
                scorer.close()
            del scorer
            gc.collect()
            for target in {device, parser_device}:
                empty_device_cache(target)
    for pool in pools:
        write_comparison(pool)
    return ROOT / args.output_dir
