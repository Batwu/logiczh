#!/usr/bin/env python3
"""Frozen text-only retrieval baselines; resumable encoding and exact search."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import platform
import sys
import time
from pathlib import Path

from zhquest.methods.config import DEFAULT_CONFIG, ROOT, configure_environment, device_name, load_config
from zhquest.methods.cache import cache_dir, methods_hash
from zhquest.methods.resources import choose_device, resolve_model
from zhquest.methods.base import MethodInput, export_ranking

configure_environment()

import numpy as np
import pyarrow.parquet as pq
from zhquest.methods.encoding import (
    encode_texts, model_max_length, pool_embeddings, tokenize, tokenize_texts, top_indices,
)

from zhquest.methods.retrieval.batch import BaseSearch
from zhquest.methods.retrieval.bm25 import bm25_rank
from zhquest.methods.retrieval.dense import dense_rank as _dense_rank, exact_dense_search
from zhquest.data.dataset import load_dataset
from zhquest.data.sampling import freeze_sample, select_queries
from zhquest.io import atomic_json, digest, file_sha, now

from zhquest.evaluation.evaluator import finish_run
from zhquest.evaluation.grouping import evaluate
from zhquest.evaluation.metrics import METRICS, PRIMARY_METRICS, metrics_for_ranking
from zhquest.evaluation.rankings import RANKING_SCHEMA
from zhquest.evaluation.reports import write_csv

LOG = logging.getLogger("experiment")


def dense_rank(documents, query_texts, system, config, output, device_arg, offline=False, benchmark_size=0,
               *, runtime_batch_size=None):
    """Compatibility API for direct callers that provide a local model resolver."""
    return _dense_rank(documents, query_texts, system, config, output, device_arg, offline, benchmark_size,
                       runtime_batch_size=runtime_batch_size, resolver=resolve_model)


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
        lines = ["# 基础检索方法评测结果", "", "数值为 0–1。PairAcc 仅对有显式正负例的查询等权平均，未标注文档不参与配对。", "",
                 "| 方法 | 输入上限 | 查询数 | 配对查询数 | nDCG@10 | nDCG@50 | Recall@10 | Recall@50 | PairAcc@50 |",
                 "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for system, result in by_system.items():
            r = next(r for r in result["summary"] if r["group"] == "overall")
            limit = result["details"].get("max_length")
            input_limit = f"{limit:,} tokens" if limit is not None else "全文"
            scores = " | ".join(f"{r[m]:.4f}" if r.get(m) is not None else "—" for m in PRIMARY_METRICS)
            lines.append(f"| {system} | {input_limit} | {r['query_count']} | {r.get('pair_query_count', '—')} | {scores} |")
        lines += ["", "稠密模型按各自 tokenizer 截断，输入上限包含特殊符号及查询指令。", "", "分模板及是否含否定分组结果见 comparison.csv。运行配置、模型版本、耗时及截断统计见各方法 metrics.json。", ""]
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--systems", nargs="+", help="Run only these systems from the selected configuration")
    parser.add_argument("--device", type=device_name, default="auto")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--benchmark", type=int, default=0, help="Sample this many document lengths; do not produce evaluation results")
    parser.add_argument("--m3-smoke-per-template", type=int, help="Score the full corpus for a shared BGE-M3 query sample")
    parser.add_argument("--m3-max-new-shards", type=int, help="Pause after this many newly scored document shards")
    parser.add_argument("--runtime-batch-size", type=int,
                        help="Override the initial dense encoding batch size without changing the config or checkpoint signature")
    args = parser.parse_args(argv)
    if args.runtime_batch_size is not None and args.runtime_batch_size < 1:
        parser.error("--runtime-batch-size must be at least 1")
    config = load_config(args.config)
    systems = args.systems or config["systems"]
    if len(systems) != len(set(systems)):
        parser.error("Duplicate systems")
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
    cache_dir()
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.StreamHandler(), logging.FileHandler(output / "experiment.log")])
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
    data = load_dataset(config)
    corpus, metadata, dataset = data.corpus, data.metadata, data.summary
    queries = select_queries(data.queries, metadata, args.m3_smoke_per_template, config["seed"])
    freeze_sample(output, data, queries, config["seed"], args.m3_smoke_per_template)
    dataset_path = output / "dataset.json"
    if dataset_path.is_file() and json.loads(dataset_path.read_text()) != dataset:
        raise ValueError("Dataset changed; use a new output directory")
    atomic_json(dataset_path, dataset)
    atomic_json(output / "environment.json", environment())
    if args.prepare_only:
        return
    inputs = MethodInput.from_dataset(data, systems[0], queries=queries)
    corpus, queries = inputs.corpus, inputs.queries
    doc_ids = [r["id"] for r in corpus]
    query_ids = [r["id"] for r in queries]
    search = BaseSearch(inputs, systems, config, output, full_output, device=args.device, offline=args.offline,
                        batch_size=args.runtime_batch_size, benchmark_size=args.benchmark,
                        stop_after_shards=args.m3_max_new_shards)
    implementation_hash = digest([methods_hash(), file_sha(Path(__file__)), file_sha(ROOT / "zhquest/data/sampling.py")])
    for system in systems:
        folder = output / system
        folder.mkdir(exist_ok=True)
        metrics_path = folder / "metrics.json"
        if metrics_path.is_file() and not args.benchmark:
            completed = json.loads(metrics_path.read_text())
            if completed["source_sha256"] != implementation_hash:
                raise ValueError(f"Source changed since completed run: {system}; use a new experiment output directory")
            LOG.info("Skipping completed system: %s", system)
            continue
        started = time.perf_counter()
        LOG.info("Starting %s", system)
        if system == "bm25" and args.benchmark:
            continue
        result = search.rank(system)
        if result is None:
            LOG.info("BGE-M3 paused at the saved document checkpoint")
            return
        ranks, scores, details = result
        if args.benchmark:
            atomic_json(folder / "benchmark.json", {"system": system, "details": details, "created_at_utc": now()})
            continue
        export_ranking(folder / "ranking.parquet", ranks, scores, doc_ids, query_ids)
        if args.m3_smoke_per_template:
            from summarize_zhquest_v3_base import checked_ranks
            exported = folder / "ranking.parquet"
            np.testing.assert_array_equal(checked_ranks(exported, query_ids, doc_ids, config["top_k"]), ranks)
            saved_scores = pq.read_table(exported, columns=["score"])["score"].to_numpy()
            np.testing.assert_array_equal(saved_scores.reshape(scores.shape), scores)
            LOG.info("%s: verified exported Top-%d ranks and scores", system, config["top_k"])
        elapsed = time.perf_counter() - started
        summary = finish_run(folder, data, system, query_ids, config["top_k"], elapsed_seconds=elapsed)["summary"]
        result = {"system": system, "completed_at_utc": now(), "source_sha256": implementation_hash,
                  "elapsed_seconds": elapsed, "details": details, "summary": summary,
                  "limitations": ["Mixed annotations with incomplete relevance judgments", "Unjudged treated as zero for metric computation only", "Dense prefix truncation and full-text BM25 differ in input coverage"]}
        atomic_json(metrics_path, result)
        write_comparison(output, config)
        LOG.info("Completed %s: %s", system, next(r for r in summary if r["group"] == "overall"))
    write_comparison(output, config)
    return output


if __name__ == "__main__":
    main()
