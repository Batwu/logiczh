"""Run or replay ZhQuest agent retrieval, then score the saved common trajectory."""
import argparse
from pathlib import Path

import requests

from zhquest.methods.config import AGENT_CONFIGS
from zhquest.methods.agents import protocol
from zhquest.methods.agents.abseeker import init_worker, parallel_records, run, run_query, run_worker_query
from zhquest.methods.agents.abseeker_results import VALID_SUBMISSIONS, compare, evaluate, metrics
from zhquest.methods.agents.episode import Episode, Replay, Runtime, hits, request_model
from zhquest.methods.agents.retrieval import BM25, ZhQuestRetriever

DEFAULT = AGENT_CONFIGS["abseeker"]


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["replay", "run", "evaluate", "compare"])
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--agent", choices=protocol.AGENTS, default="abseeker")
    parser.add_argument("--system", default="bm25")
    parser.add_argument("--reading", choices=["full", "summary"], default="full")
    parser.add_argument("--query-id", help="Run a single canonical query")
    parser.add_argument("--sample", choices=["smoke", "logic", "full"], default="smoke")
    parser.add_argument("--workers", type=positive_int, default=1,
                        help="Concurrent query episodes (multiple workers support BM25)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--preview-tokenizer", type=Path)
    parser.add_argument("--model-tokenizer", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--endpoint")
    parser.add_argument("--model-revision")
    parser.add_argument("--context-window", type=positive_int,
                        help="Actual input + output window configured on the inference server")
    parser.add_argument("--max-tokens", type=positive_int, help="Override the native per-generation output budget")
    parser.add_argument("--tool-count-max", type=positive_int, help="Override the native tool counter budget")
    parser.add_argument("--summary-endpoint")
    parser.add_argument("--summary-model")
    parser.add_argument("--summary-revision")
    args = parser.parse_args(argv)
    if args.workers > 1 and (args.mode not in {"run", "replay"} or args.system != "bm25"):
        parser.error("--workers above 1 requires run or replay with --system bm25")
    if args.context_window is not None and args.mode != "run":
        parser.error("--context-window applies only to live inference")
    if args.mode == "compare":
        if not args.runs or any(p.resolve() == args.output.resolve() for p in args.runs):
            parser.error("compare requires --runs and a separate --output")
        compare(args.runs, args.output)
        return
    return run(args, parser)


if __name__ == "__main__":
    main()
