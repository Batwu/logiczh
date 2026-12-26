#!/usr/bin/env python3
"""Rerank a single frozen Top-K pool per Base retriever on ZhQuest 3.4."""
import argparse
import logging
from pathlib import Path

from zhquest.data.candidates import load_candidates, ranking_source
from zhquest.methods.config import EXTENDED_CONFIG, device_name, load_config
from zhquest.methods.registry import RERANKERS as METHODS, RERANK_DEPTH
from zhquest.methods.rerank.batch import run
from zhquest.methods.rerank.core import run_method, run_pool as _run_method
from zhquest.methods.rerank.pointwise import LENGTHS, PointwiseReranker


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=EXTENDED_CONFIG)
    parser.add_argument("--base-systems", nargs="+", required=True, help="Any systems in the Base configuration")
    parser.add_argument("--base-dir", action="append", type=Path, help="Repeat to search multiple Base result directories")
    parser.add_argument("--methods", nargs="+", choices=("base", *METHODS), default=list(LENGTHS))
    parser.add_argument("--top-k", type=int, default=RERANK_DEPTH)
    parser.add_argument("--per-template", type=int)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", type=device_name, default="auto")
    parser.add_argument("--parser-device", type=device_name, help="Optional separate device for the Qwen 32B FOL/query parser")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Freeze candidates without model inference")
    parser.add_argument("--output-dir", type=Path, default=Path("results/zhquest-3.4-rerank-v2"))
    args = parser.parse_args(argv)
    if args.top_k < 10 or args.batch_size < 1 or (args.per_template is not None and args.per_template < 1):
        parser.error("Require top-k >= 10, batch-size >= 1 and positive per-template")
    config = load_config(args.config)
    if set(args.base_systems) - set(config["systems"]):
        parser.error("All base-system IDs must appear in the selected Base configuration")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return run(args, config)


if __name__ == "__main__":
    main()
