"""ABSeeker native-loop host with isolated process workers and trace replay."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import multiprocessing
from pathlib import Path
import time

from tokenizers import Tokenizer

import agent_search_native as native_protocol
from zhquest.io import atomic_json, file_sha, freeze_json
from ..cache import cache_dir, directory_lock, methods_hash
from ..config import ROOT, load_agent_config
from . import protocol
from .abseeker_results import evaluate
from .core import AgentRun, TraceStore
from .episode import Episode, Replay, Runtime
from .retrieval import BM25, ZhQuestRetriever


_worker_state = None


def run_query(query, args, cfg, lookup, retriever, preview, native, runtime):
    engine = runtime or Replay(args.agent, preview)
    episode = Episode(engine, preview, retriever, lookup, cfg, args.reading)
    scripted_sse = None if runtime else native_protocol.ReplayStream(query["text"], engine)
    record = native.run(episode, query["text"], args.endpoint or "http://127.0.0.1:8000/v1",
                        key=runtime.key if runtime else None, replay_post=scripted_sse)
    if runtime is not None and args.workers > 1 and record["exploration_stop"] == "inference_error":
        runtime.check_endpoint_after_error()
    return {**record, "query_id": query["id"]}


def init_worker(args, cfg, base, corpus, canonical, preview_path):
    global _worker_state
    preview = Tokenizer.from_file(str(preview_path))
    runtime = Runtime(args) if args.mode == "run" else None
    native = native_protocol.NativeLoop(args.agent, args.upstream, args.reading,
                                        max_tokens=args.max_tokens, tool_count_max=args.tool_count_max)
    retriever = ZhQuestRetriever(corpus, canonical, args.system, base, args.device,
                                 cache_dir("agent-search"), offline=True)
    lookup = {row["id"]: row for row in corpus}
    _worker_state = (args, cfg, lookup, retriever, preview, native, runtime)


def run_worker_query(query):
    return run_query(query, *_worker_state)


def parallel_records(queries, workers, initargs):
    if not queries:
        return
    worker_count = min(workers, len(queries))
    # Spawn isolates the upstream monkey patches and avoids inheriting any native
    # tokenizer or CUDA state from the runner. Keep at most one task per worker.
    with ProcessPoolExecutor(max_workers=worker_count,
                             mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker, initargs=initargs) as pool:
        pending = {pool.submit(run_worker_query, q): q["id"]
                   for q in queries[:workers]}
        tasks = iter(queries[workers:])
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            # Write every completed result before pulling the next wave of tasks.
            for future in done:
                qid = pending.pop(future)
                record = future.result()
                if record["query_id"] != qid:
                    raise ValueError(f"Worker returned a different query ID: {qid}")
                yield record
            for _ in done:
                query = next(tasks, None)
                if query is not None:
                    pending[pool.submit(run_worker_query, query)] = query["id"]


def run(args, parser):
    cfg = load_agent_config(args.agent, args.config)
    implementation = [methods_hash(), file_sha(ROOT / "run_agent_search.py"),
                      file_sha(Path(native_protocol.__file__)), file_sha(ROOT / "agent_search.py"),
                      file_sha(ROOT / "zhquest/data/sampling.py")]
    native = None
    if args.mode in {"run", "replay"}:
        if not args.upstream:
            args.upstream = ROOT / "external" / "ABSeeker"
        native = native_protocol.NativeLoop(args.agent, args.upstream, args.reading,
                                            max_tokens=args.max_tokens, tool_count_max=args.tool_count_max)
    if args.mode == "run":
        if not all([args.endpoint, args.model_revision, args.model_tokenizer, args.upstream]):
            parser.error("run requires --endpoint, --model-revision, --model-tokenizer and --upstream")
        if args.reading == "summary" and not all([args.summary_model, args.summary_revision, args.summary_endpoint]):
            parser.error("summary run requires --summary-model, --summary-revision and --summary-endpoint")
    host = AgentRun.load(args.agent, cfg)
    base, data, queries = host.base, host.data, host.queries
    dataset = data.summary
    pair_sha = dataset["manifest"]["files"]["contrast_pairs/test.parquet"]["sha256"]
    with directory_lock(args.output):
        manifest_path = args.output / "manifest.json"
        if args.mode == "evaluate":
            manifest = json.loads(manifest_path.read_text())
            if manifest["dataset"] != dataset or manifest["pair_sha256"] != pair_sha:
                raise ValueError("Evaluation dataset differs from the recorded manifest")
            evaluate(args.output, manifest, data)
            return args.output
        if args.system not in cfg["systems"]:
            parser.error(f"unknown retriever: {args.system}")
        started = time.monotonic()
        if args.query_id and args.sample != "smoke":
            parser.error("--query-id cannot be combined with --sample logic/full")
        try:
            selected, chosen_pairs = host.select(
                args.output, query_id=args.query_id or None,
                per_template=2 if args.sample == "smoke" and not args.query_id else None,
                pair_count=12 if args.sample == "logic" else None)
        except ValueError as exc:
            parser.error(str(exc))
        corpus = host.corpus
        preview_path = args.preview_tokenizer or ROOT / cfg["preview_tokenizer"]
        preview = Tokenizer.from_file(str(preview_path))
        runtime = Runtime(args) if args.mode == "run" else None
        model, template = protocol.AGENTS[args.agent]
        try:
            context = runtime.context_window(model) if runtime else {"tokens": None, "source": "replay"}
        except ValueError as exc:
            parser.error(str(exc))
        args.context_window = context["tokens"]
        canonical = [q["text"] for q in queries]
        if args.workers == 1:
            lookup = {row["id"]: row for row in corpus}
            retriever = ZhQuestRetriever(corpus, canonical, args.system, base, args.device,
                                         cache_dir("agent-search"), offline=True)
            retriever_info = retriever.info
        else:
            retriever_info = BM25.metadata(base["bm25"])
        manifest = {"config": cfg, "dataset": dataset, "queries": [q["id"] for q in selected],
                    "pairs": chosen_pairs, "pair_sha256": pair_sha,
                    "agent": args.agent, "model": model, "revision": args.model_revision,
                    "system": args.system, "workers": args.workers,
                    "mode": args.mode, "loop": "native", "retriever": retriever_info, "reading": args.reading,
                    "preview_tokenizer_sha256": file_sha(preview_path),
                    "implementation": implementation,
                    "endpoint": args.endpoint, "summary_endpoint": args.summary_endpoint,
                    "summary_model": args.summary_model, "summary_revision": args.summary_revision,
                    "native_source_sha256": file_sha(native.source) if native else None,
                    "inference_context": context,
                    "native_limits": {**native.budgets, "wall_seconds": cfg["timeout"]},
                    "stream_timeouts": native.stream_timeouts,
                    "template_sha256": file_sha(args.upstream / template) if runtime or native else None,
                    "model_tokenizer_sha256": file_sha(args.model_tokenizer) if runtime else None}
        freeze_json(manifest_path, manifest)

        def dispatch(todo):
            if args.workers == 1:
                for query in todo:
                    yield run_query(query, args, cfg, lookup, retriever, preview, native, runtime)
            else:
                yield from parallel_records(todo, args.workers, (args, cfg, base, corpus, canonical, preview_path))

        completed = TraceStore(args.output / "traces").execute(selected, dispatch)
        elapsed = time.monotonic() - started
        atomic_json(args.output / "run_stats.json", {
            "workers": args.workers,
            "completed_this_invocation": completed,
            "resumed_from_traces": len(selected) - completed,
            "wall_seconds": elapsed,
            "queries_per_hour": 3600 * completed / elapsed if completed and elapsed else None,
        })
        evaluate(args.output, manifest, data)
    return args.output
