"""Run or replay ZhQuest agent retrieval, then score the saved common trajectory."""
import argparse
import csv
import fcntl
import json
from math import log2
import multiprocessing
import random
import re
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer

import agent_search as protocol
import agent_search_native as native_protocol
from reevaluate import logic_evidence
from run_experiment import ROOT, atomic_json, digest, file_sha, load_config, prepare_dataset, write_csv
from run_search_r1 import select_queries
from search_r1_retrieval import BM25, ZhQuestRetriever

DEFAULT = ROOT / "experiment_zhquest_v3_agent_search.json"
VALID_SUBMISSIONS = {"completed", "empty_submission"}


def request_model(base_url, suffix, payload, timeout, key):
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(
            protocol.compatible_url(base_url, suffix), json=payload, timeout=timeout,
            headers={"Authorization": f"Bearer {key}"} if key else {}, allow_redirects=False,
        )
        if response.is_redirect:
            raise requests.RequestException("Inference endpoint redirected the request")
        response.raise_for_status()
        return response.json()


class Runtime:
    def __init__(self, args):
        import os

        self.tokenizer = Tokenizer.from_file(str(args.model_tokenizer))
        self.args = args
        self.key = os.environ.get("AGENT_SEARCH_API_KEY")
        self.summary_key = os.environ.get("AGENT_SEARCH_SUMMARY_API_KEY")

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def context_window(self, model):
        declared = self.args.context_window
        reported = None
        url = protocol.compatible_url(self.args.endpoint, "/models")
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.get(url, timeout=(3, 5), allow_redirects=False,
                                       headers={"Authorization": f"Bearer {self.key}"} if self.key else {})
                if response.ok and not response.is_redirect:
                    for entry in response.json().get("data", []):
                        if entry.get("id") == model:
                            length = entry.get("max_model_len")
                            if type(length) is int and length > 0:
                                reported = length
                            break
        except (AttributeError, TypeError, ValueError, requests.RequestException):
            pass
        if reported is not None:
            if declared is not None and declared != reported:
                raise ValueError(f"--context-window {declared} disagrees with endpoint max_model_len {reported}")
            return {"tokens": reported, "source": "endpoint"}
        return {"tokens": declared, "source": "operator" if declared is not None else "unknown"}

    def summarize(self, prompt, limit, seconds):
        result = request_model(self.args.summary_endpoint, "/chat/completions", {
            "model": self.args.summary_model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": limit, "temperature": 0, "stream": False,
        }, 150 if seconds == float("inf") else seconds, self.summary_key)
        return result["choices"][0]["message"]["content"], result.get("usage")

    def check_endpoint_after_error(self):
        url = protocol.compatible_url(self.args.endpoint, "/models")
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.get(url, timeout=(3, 5), allow_redirects=False,
                                       headers={"Authorization": f"Bearer {self.key}"} if self.key else {})
                if response.status_code >= 500:
                    response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError("Inference service unavailable. Resume this run after restoring it.") from exc


class Replay:
    """Fixed native-format responses exercise the real tool and scoring paths."""
    def __init__(self, agent, tokenizer):
        self.agent, self.tokenizer = agent, tokenizer

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def tool(self, name, args):
        if self.agent == "abseeker":
            fields = "".join(f"<parameter={k}>{json.dumps(v, ensure_ascii=False)}</parameter>"
                             for k, v in args.items())
            return f"<tool_call><function={name}>{fields}</function></tool_call>"
        return "<tool_call>" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "</tool_call>"

    def summarize(self, prompt, limit, seconds):
        return '{"evidence":"固定示例证据","summary":"固定示例摘要"}', None


def hits(retriever, query, depth):
    return [{"id": row["document"]["id"], "score": row["score"]}
            for row in retriever.retrieve([query], topk=depth)["result"][0]]


class Episode:
    def __init__(self, engine, preview, retriever, corpus, cfg, reading):
        self.engine, self.preview, self.retriever, self.corpus = engine, preview, retriever, corpus
        self.cfg, self.reading = cfg, reading
        self.started = time.monotonic()
        self.searches, self.reads, self.actions = [], [], []
        self.visible = {}
        self.tokens = 0
        self.input_tokens = 0

    def remaining(self):
        if self.cfg["timeout"] is None:
            return float("inf")
        return self.cfg["timeout"] - (time.monotonic() - self.started)

    def search(self, queries):
        responses = []
        for query in queries:
            if self.remaining() <= 0:
                break
            query = query.strip()
            if not query:
                continue
            event = {"query": query, "backend": [], "visible": []}
            self.searches.append(event)
            backend = hits(self.retriever, query, self.cfg["backend_depth"])
            event["backend"] = backend
            previews = []
            for hit in backend[:self.cfg["visible_depth"]]:
                doc = self.corpus[hit["id"]]
                ids = self.preview.encode(doc["text"], add_special_tokens=False).ids
                preview = {"id": hit["id"], "title": doc["title"], "url": protocol.URI + hit["id"],
                           "snippet": self.preview.decode(ids[:self.cfg["snippet_tokens"]])}
                previews.append(preview)
                self.visible[hit["id"]] = doc["title"]
            shown = {p["id"] for p in previews}
            event["visible"] = [h for h in backend if h["id"] in shown]
            responses.append(previews)
        return json.dumps(responses, ensure_ascii=False)

    def visit(self, urls, goal):
        responses = []
        for url in urls:
            if self.remaining() <= 0:
                break
            doc_id = url.removeprefix(protocol.URI) if url.startswith(protocol.URI) else None
            if doc_id not in self.visible:
                doc_id = next((candidate for candidate in re.findall(r"Q[0-9]+", url)
                               if candidate in self.visible), doc_id)
            event = {"id": doc_id, "goal": goal, "status": "invalid_reference"}
            self.reads.append(event)
            if doc_id not in self.visible:
                responses.append({"error": "Use a document ID returned by search."})
                continue
            doc = self.corpus[doc_id]
            body = doc["title"] + "\n" + doc["text"]
            event["document_tokens"] = len(self.engine.encode(body))
            value = {"id": doc_id, "text": body}
            if self.reading == "summary":
                prompt = (
                    "根据阅读目标从原文提取证据。保留原句、否定和不确定性；信息不足时注明。"
                    '只返回 JSON 对象，字段为 evidence 和 summary。\n'
                    f"阅读目标：{goal}\n原文：{body}"
                )
                event["summary_attempted"] = True
                try:
                    raw, usage = self.engine.summarize(prompt, self.cfg["summary_tokens"], self.remaining())
                    event["summary_usage"] = usage
                    payload = json.loads(raw)
                    fields = {k: payload[k] for k in ("evidence", "summary")}
                    if not all(isinstance(v, str) for v in fields.values()):
                        raise ValueError("Invalid summary fields")
                    value = {"id": doc_id, **fields}
                except (ValueError, KeyError, TypeError, requests.RequestException):
                    event["status"] = "summary_error"
                    responses.append({"id": doc_id, "error": "Summary failed."})
                    continue
            event["status"] = "completed"
            event["returned_tokens"] = len(self.engine.encode(json.dumps(value, ensure_ascii=False)))
            if self.reading == "summary":
                event["summary_response"] = value
            responses.append(value)
        return json.dumps(responses, ensure_ascii=False)



def metrics(ranking, gold):
    out = {}
    for k in (10, 50):
        gain = [doc in gold for doc in ranking[:k]]
        ideal = sum(1 / log2(i + 2) for i in range(min(k, len(gold))))
        out[f"ndcg_at_{k}"] = sum(v / log2(i + 2) for i, v in enumerate(gain)) / ideal
        out[f"recall_at_{k}"] = sum(gain) / len(gold)
    return out


def index_rank(ranking):
    return {doc: i for i, doc in enumerate(ranking, 1)}


def compare(folders, output):
    protocol_key = None
    inference_key = None
    retrievers = {}
    rows = {"comparison.csv": [], "logic.csv": []}
    for folder in folders:
        manifest = json.loads((folder / "manifest.json").read_text())
        key = [manifest[k] for k in ("dataset", "queries", "pairs", "pair_sha256", "mode", "config")]
        key.extend(manifest.get(k) for k in ("loop", "reading", "preview_tokenizer_sha256"))
        if manifest.get("reading") == "summary":
            key.extend(manifest.get(k) for k in ("summary_model", "summary_revision"))
        if protocol_key is None:
            protocol_key = key
        elif protocol_key != key:
            raise ValueError("Reports must share the dataset, queries, loop, reading and tool configuration")
        window = (manifest.get("inference_context") or {}).get("tokens")
        limits = manifest.get("native_limits") or {}
        budget = (window, limits)
        if inference_key is None:
            inference_key = budget
        elif inference_key != budget:
            raise ValueError(f"Reports must share the inference context window and budgets: {inference_key} vs {budget}")
        system = manifest["system"]
        if retrievers.setdefault(system, manifest["retriever"]) != manifest["retriever"]:
            raise ValueError(f"Retriever settings differ for {system}")
        for filename in rows:
            with (folder / filename).open(encoding="utf-8-sig") as source:
                for row in csv.DictReader(source):
                    if row["route"] not in protocol.ROUTES:
                        continue
                    rows[filename].append({
                        "agent": manifest["agent"], "retriever": manifest["system"],
                        "reading": manifest["reading"], "mode": manifest["mode"],
                        "loop": manifest.get("loop", "controlled"),
                        "context_window_tokens": window,
                        "max_tokens": limits.get("max_tokens"),
                        "tool_count_max": limits.get("tool_count_max"),
                        "wall_seconds": limits.get("wall_seconds"),
                        "run": str(folder.resolve()), **row,
                    })
    output.mkdir(parents=True, exist_ok=True)
    for filename, report in rows.items():
        # Old reports can lack newer diagnostic columns.
        columns = dict.fromkeys(field for row in report for field in row)
        for row in report:
            for field in columns:
                row.setdefault(field, None)
        write_csv(output / filename, report)


def evaluate(folder, manifest, gold, evidence):
    rows, ranks, logic = [], [], []
    by_route = {name: {} for name in protocol.ROUTES}
    pair_ids = set(manifest["pairs"])
    for qid in manifest["queries"]:
        record = json.loads((folder / "traces" / f"{digest(qid)}.json").read_text())
        if record["query_id"] != qid:
            raise ValueError(f"Trace query ID does not match the manifest: {qid}")
        results = protocol.rankings(record)
        visible = {h["id"] for s in record["searches"] for h in s["visible"]}
        deep = {h["id"] for s in record["searches"] for h in s["backend"]}
        stop = record["exploration_stop"]
        submission_failed = record["status"] not in VALID_SUBMISSIONS
        original_status = record.get("original_submission_status", record["status"])
        structured_status = record.get("structured_submission_status")
        exploration_failed = record.get("exploration_failed", stop in {
            "exploration_error", "native_error", "timeout", "context_token_limit",
        })
        overflows = record.get("context_overflows")
        for route, ranking in results.items():
            by_route[route][qid] = index_rank(ranking)
            pool = deep if route == "rrf_backend" else visible
            rows.append({"route": route, "query_id": qid, **metrics(ranking, gold[qid]),
                         "pool_size": len(pool), "pool_recall": len(pool & gold[qid]) / len(gold[qid]),
                         "visible_pool": len(visible), "backend_pool": len(deep),
                         "returned": len(ranking), "subqueries": len(record["searches"]),
                         "visits": len(record["reads"]),
                         "input_tokens": record["input_tokens"], "output_tokens": record["output_tokens"],
                         "summary_calls": sum(
                             e.get("summary_attempted", False) for e in record["reads"]),
                         "summary_tokens": sum((e.get("summary_usage") or {}).get(
                             "total_tokens", 0) for e in record["reads"]),
                         "seconds": record["seconds"],
                         "exploration_stop": stop, "submission_status": record["status"],
                         "original_submission_status": original_status,
                         "structured_submission_status": structured_status,
                         "structured_submission_trigger": record.get("structured_submission_trigger"),
                         "structured_submission_seconds": record.get("structured_submission_seconds"),
                         "original_submission_valid": int(original_status in VALID_SUBMISSIONS),
                         "structured_submission_attempted": int(record.get("structured_submission_attempted", structured_status is not None)),
                         "structured_submission_valid": (int(structured_status in VALID_SUBMISSIONS)
                                                         if structured_status is not None else None),
                         "context_overflow_count": len(overflows) if overflows is not None else None,
                         "peak_prompt_tokens": record.get("peak_prompt_tokens"),
                         "exploration_failed": int(exploration_failed),
                         "submission_failed": int(submission_failed),
                         "failed": int(submission_failed if route == "agent_ranking" else exploration_failed)})
            ranks.extend({"route": route, "query_id": qid, "corpus_id": doc, "rank": rank}
                         for doc, rank in by_route[route][qid].items())
    summaries = []
    for route, rankings_by_query in by_route.items():
        subset = [row for row in rows if row["route"] == route]
        summary = {"route": route, "query_count": len(subset)}
        for field in subset[0]:
            if field in {"route", "query_id", "exploration_stop", "submission_status",
                         "original_submission_status", "structured_submission_status", "structured_submission_trigger"}:
                continue
            values = [row[field] for row in subset if row[field] is not None]
            summary[field] = sum(values) / len(values) if values else None
        summaries.append(summary)
        scores = defaultdict(list)
        coverage = []
        for item in evidence:
            rel = rankings_by_query.get(item["relevant_query"])
            other = rankings_by_query.get(item["nonrelevant_query"])
            if (rel is None or other is None or not item["witness_supported"]
                    or pair_ids and item["pair_id"] not in pair_ids):
                continue
            doc = item["corpus_id"]
            scores[item["pair_id"]].append(protocol.clipped_pmrr(rel, other, doc))
            coverage.append(doc in rel or doc in other)
        logic.append({"route": route, "pair_count": len(scores), "transitions": len(coverage),
                      "pmrr_at_50_x100": 100 * sum(sum(v) / len(v) for v in scores.values()) / len(scores)
                      if scores else None, "top50_either_side": sum(coverage) / len(coverage) if coverage else None})
    write_csv(folder / "per_query.csv", rows)
    write_csv(folder / "comparison.csv", summaries)
    write_csv(folder / "logic.csv", logic)
    temporary = folder / "ranking.parquet.partial"
    schema = pa.schema([("route", pa.string()), ("query_id", pa.string()),
                        ("corpus_id", pa.string()), ("rank", pa.int32())])
    pq.write_table(pa.Table.from_pylist(ranks, schema=schema), temporary)
    temporary.replace(folder / "ranking.parquet")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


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
                                 ROOT / ".cache/agent-search", offline=True)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["replay", "run", "evaluate", "compare"])
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--agent", choices=protocol.AGENTS, default="openseeker-v1")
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
    args = parser.parse_args()
    if args.workers > 1 and (args.mode not in {"run", "replay"} or args.system != "bm25"):
        parser.error("--workers above 1 requires run or replay with --system bm25")
    if args.context_window is not None and args.mode != "run":
        parser.error("--context-window applies only to live inference")
    if args.mode == "compare":
        if not args.runs or any(p.resolve() == args.output.resolve() for p in args.runs):
            parser.error("compare requires --runs and a separate --output")
        compare(args.runs, args.output)
        return
    cfg = json.loads(args.config.read_text())
    implementation = [file_sha(Path(__file__)), file_sha(Path(protocol.__file__)),
                      file_sha(Path(native_protocol.__file__))]
    native = None
    if args.mode in {"run", "replay"}:
        if not args.upstream:
            args.upstream = ROOT / "external" / ("ABSeeker" if args.agent == "abseeker" else "OpenSeeker")
        native = native_protocol.NativeLoop(args.agent, args.upstream, args.reading,
                                            max_tokens=args.max_tokens, tool_count_max=args.tool_count_max)
    if args.mode == "run":
        if not all([args.endpoint, args.model_revision, args.model_tokenizer, args.upstream]):
            parser.error("run requires --endpoint, --model-revision, --model-tokenizer and --upstream")
        if args.reading == "summary" and not all([args.summary_model, args.summary_revision, args.summary_endpoint]):
            parser.error("summary run requires --summary-model, --summary-revision and --summary-endpoint")
    base = load_config(cfg["dataset_config"])
    corpus, queries, gold, metadata, dataset = prepare_dataset(base)
    pair_path = ROOT / base["data_dir"] / "metadata/operator_pairs.jsonl"
    pairs = [json.loads(line) for line in pair_path.read_text().splitlines()]
    _, evidence = logic_evidence(metadata, pairs, gold)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest_path = args.output / "manifest.json"
        if args.mode == "evaluate":
            manifest = json.loads(manifest_path.read_text())
            if manifest["dataset"] != dataset or manifest["pair_sha256"] != file_sha(pair_path):
                raise ValueError("Evaluation dataset differs from the recorded manifest")
            evaluate(args.output, manifest, gold, evidence)
            return
        if args.system not in cfg["systems"]:
            parser.error(f"unknown retriever: {args.system}")
        started = time.monotonic()
        chosen_pairs = []
        if args.query_id:
            selected = [q for q in queries if q["id"] == args.query_id]
            if len(selected) != 1 or args.sample != "smoke":
                parser.error("--query-id requires a canonical ID and cannot be combined with --sample logic/full")
        elif args.sample == "logic":
            eligible = sorted({e["pair_id"] for e in evidence if e["witness_supported"] and not e["direction_control"]})
            chosen_pairs = sorted(random.Random(base["seed"]).sample(eligible, 12))
            ids = {pairs[i][key] for i in chosen_pairs for key in ("query_a", "query_b")}
            selected = [q for q in queries if q["id"] in ids]
        else:
            selected = select_queries(queries, metadata, 2 if args.sample == "smoke" else None, base["seed"])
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
                                         ROOT / ".cache/agent-search", offline=True)
            retriever_info = retriever.info
        else:
            retriever_info = BM25.metadata(base["bm25"])
        manifest = {"config": cfg, "dataset": dataset, "queries": [q["id"] for q in selected],
                    "pairs": chosen_pairs, "pair_sha256": file_sha(pair_path),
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
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Run configuration changed; select a new output directory")
        atomic_json(manifest_path, manifest)
        trace_dir = args.output / "traces"
        trace_dir.mkdir(exist_ok=True)
        todo = [q for q in selected if not (trace_dir / f"{digest(q['id'])}.json").exists()]
        if args.workers == 1:
            records = (run_query(q, args, cfg, lookup, retriever, preview, native, runtime) for q in todo)
        else:
            records = parallel_records(todo, args.workers, (args, cfg, base, corpus, canonical, preview_path))
        for record in records:
            atomic_json(trace_dir / f"{digest(record['query_id'])}.json", record)
        elapsed = time.monotonic() - started
        atomic_json(args.output / "run_stats.json", {
            "workers": args.workers,
            "completed_this_invocation": len(todo),
            "resumed_from_traces": len(selected) - len(todo),
            "wall_seconds": elapsed,
            "queries_per_hour": 3600 * len(todo) / elapsed if todo and elapsed else None,
        })
        evaluate(args.output, manifest, gold, evidence)


if __name__ == "__main__":
    main()
