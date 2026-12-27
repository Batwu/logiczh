"""DCI-Agent-Lite corpus, isolated launches and host-side ranking conversion."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.parse import urlsplit
from uuid import uuid4

from .sandbox import corpus_volume, docker_images, execute, verify_sandbox
from zhquest.io import atomic_json, digest, freeze_json
from ...base import QueryResult
from ...cache import cache_dir, directory_lock
from ...retrieval.core import document_text
from ...config import ROOT
from ..core import AgentRun, TraceStore, publish


# Pi can concatenate an earlier assistant sentence and the final heading.
RANKING_HEADING = re.compile(
    r"(?:^|[.!?。！？:：])\s*(?:#+\s*)?(?:\*\*)?Relevant Documents\b"
    r"|Relevant Documents\s*\(ranked by relevance", re.IGNORECASE,
)
RANKING_END = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?(?:Explanation|Exact Answer|Confidence)\b", re.IGNORECASE)
RANKED_PATH = re.compile(r"^\s*\d+[.)]\s+(.*?)\s*$")
QID = re.compile(r"Q[1-9][0-9]*")
CORPUS_FILE = re.compile(r"(?:\./)?(?:/?corpus/|\{/?corpus\}/)?(" + QID.pattern + r")\.txt")
OFFICIAL_RUNNER = "scripts/bcplus_eval/run_bcplus_eval.py"


def export_corpus(cache, corpus, dataset_sha):
    target = cache / dataset_sha
    with directory_lock(cache, f"{dataset_sha}.lock"):
        if not target.is_dir():
            with tempfile.TemporaryDirectory(dir=cache) as staging:
                folder = Path(staging) / "corpus"
                folder.mkdir()
                for doc in corpus:
                    if not QID.fullmatch(doc["id"]):
                        raise ValueError(f"Invalid corpus ID: {doc['id']!r}")
                    (folder / f"{doc['id']}.txt").write_text(document_text(doc), encoding="utf-8")
                folder.rename(target)
    return target


def parse_ranking(text, corpus_ids, limit, corpus_dir=None):
    ranking = {}
    inside_section = False
    for line in text.replace("\\n", "\n").splitlines():
        if RANKING_HEADING.search(line):
            inside_section = True
            continue
        if not inside_section:
            continue
        if RANKING_END.match(line):
            break
        row = RANKED_PATH.match(line)
        if row:
            path = row[1].strip("`")
            if corpus_dir is not None:
                for prefix in (f"{corpus_dir}/", f"{{{corpus_dir}}}/"):
                    if path.startswith(prefix):
                        path = path[len(prefix):]
                        break
            match = CORPUS_FILE.fullmatch(path)
            if match and match[1] in corpus_ids:
                ranking.setdefault(match[1], None)
        if len(ranking) == limit:
            break
    return list(ranking)


def agent_status(result, max_turns, *, messages=()):
    """Distinguish provider errors and exhausted budgets from a valid empty ranking."""
    stderr = result.get("launcher_stderr_tail") or ""
    if f"Reached max_turns={max_turns};" in stderr:
        return "turn_limit"
    # Pi can exit normally after a provider refusal. Only the last assistant
    # message is decisive, since an earlier failed request may have recovered.
    last = next((m for m in reversed(messages) if m.get("role") == "assistant"), {})
    reason = last.get("stopReason")
    if reason in ("error", "aborted", "content_filter"):
        error = (last.get("errorMessage") or "").lower()
        if reason == "content_filter" or "content_filter" in error or "content exists risk" in error:
            return "api_rejected"
        return "agent_error"
    if result.get("run_status") != "completed" or result.get("run_error"):
        return "agent_error"
    code = result.get("launcher_returncode")
    if code in (None, 0):
        return "completed"
    return "agent_error"


def require_api_key():
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise RuntimeError("Set OPENAI_API_KEY to the configured DCI provider's API key")


def openai_base_url():
    url = os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
    if not url:
        return None
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment
            or any(character.isspace() for character in url)):
        raise ValueError("OPENAI_BASE_URL must be an HTTPS base URL without credentials, query or fragment")
    return url


def compact_trace(episode):
    """Only discard temporary snapshots after the official result and transcript are complete."""
    full = episode / "conversation_full.json"
    if not (episode / "result.json").is_file() or not full.is_file():
        return
    try:
        transcript = full.read_bytes()
        if json.loads(transcript).get("status") != "completed":
            return
    except (ValueError, OSError):
        return
    short = episode / "conversation.json"
    if short.is_file() and short.read_bytes() == transcript:
        short.unlink()
    for name in ("state.json", "latest_model_context.json"):
        (episode / name).unlink(missing_ok=True)


def launch(work, query, corpus, images, config, api_base_url):
    query_id = query["id"]
    query_root = work / digest(query_id)
    query_root.mkdir(parents=True, exist_ok=True)
    attempt = uuid4().hex
    folder = query_root / attempt
    folder.mkdir()
    (folder / "query.jsonl").write_text(
        json.dumps({"query_id": query_id, "query": query["text"]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    paths = Path("/run/query")
    adapter = ["uv", "run", "python", "-I", "prompt.py", OFFICIAL_RUNNER, str(config["max_ranked_documents"])]
    agent_relative = Path("home/pi-agent")
    if api_base_url:
        provider = {"baseUrl": api_base_url}
        if config["provider"] == "deepseek":
            # The pinned Pi catalog predates DeepSeek V4. Reference the environment
            # variable by name so that the API key never enters models.json.
            provider.update(api="openai-completions", apiKey="OPENAI_API_KEY",
                            compat={"supportsDeveloperRole": False, "supportsStore": False,
                                    "maxTokensField": "max_tokens"},
                            models=[{"id": config["model"], "reasoning": True,
                                     "contextWindow": 1000000, "maxTokens": 65536}])
        atomic_json(folder / agent_relative / "models.json", {"providers": {config["provider"]: provider}})
    arguments = [
        "--enable-ir", "--dataset", str(paths / "query.jsonl"),
        "--corpus-dir", "/corpus",
        "--output-root", str(paths / "official"),
        "--agent-dir", str(paths / agent_relative) if api_base_url else "/tmp/pi-agent",
        "--max-concurrency", "1",
    ]
    for key in ("provider", "model", "tools", "max_turns", "runtime_context_level",
                "pi_thinking_level", "node_max_old_space_size_mb", "corpus_hint"):
        arguments.extend(["--" + key.replace("_", "-"), str(config[key])])
    start = time.monotonic()
    try:
        returncode = execute(images, corpus, folder, [*adapter, *arguments], config)
        status = "completed" if returncode == 0 else "launcher_error"
    except subprocess.TimeoutExpired:
        returncode, status = None, "timeout"
    official_path = folder / "official" / query_id / "result.json"
    result = json.loads(official_path.read_text()) if official_path.is_file() else {}
    if status == "completed":
        transcript = official_path.with_name("conversation_full.json")
        messages = json.loads(transcript.read_text()).get("messages", []) if transcript.is_file() else []
        status = agent_status(result, config["max_turns"], messages=messages)
    if status == "completed":
        compact_trace(official_path.parent)
    return {
        "query_id": query_id, "status": status, "returncode": returncode, "attempt": attempt,
        "elapsed_seconds": time.monotonic() - start, "turn_count": result.get("turn_count"),
        "tool_metrics": result.get("tool_metrics", {}), "agent_usage": result.get("agent_usage", {}),
        "launcher_returncode": result.get("launcher_returncode"),
        "final_text": result.get("final_text", "") if status == "completed" else "",
    }


def retrieve(work, queries, corpus, images, config, api_base_url=None):
    store = TraceStore(work, "launch.json", ("completed", "turn_limit", "timeout", "api_rejected"))

    def dispatch(todo):
        with ThreadPoolExecutor(max_workers=config["max_concurrency"]) as pool:
            futures = {pool.submit(launch, work, q, corpus, images, config, api_base_url): q["id"] for q in todo}
            # Save successful siblings even if one launch raises before producing a record.
            error = None
            for future in as_completed(futures):
                if future.exception() is not None:
                    error = error or future.exception()
                    continue
                record = future.result()
                if record["query_id"] != futures[future]:
                    raise ValueError("DCI launcher returned a different query ID")
                yield record
            if error is not None:
                raise error

    store.execute(queries, dispatch)
    return [store.read(q["id"]) for q in queries]


def query_results(records, corpus_ids, limit, corpus_dir):
    for record in records:
        qid = record["query_id"]
        ranking = parse_ranking(record["final_text"], corpus_ids, limit, corpus_dir)
        usage = record.get("agent_usage") or {}
        yield QueryResult(
            qid, ranking, status="completed" if record["status"] == "completed" else "failed",
            elapsed_seconds=record["elapsed_seconds"],
            diagnostics={"execution_status": record["status"], "turns": record["turn_count"],
                         "tool_calls": (record.get("tool_metrics") or {}).get("call_count"),
                         "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")},
        )


def score_run(output, records, data, queries, limit, corpus_dir=None):
    ids = [query["id"] for query in queries]
    results = query_results(records, {doc["id"] for doc in data.corpus}, limit, corpus_dir)
    _, report = publish(output, data, "dci-agent-lite", ids, results, depth=limit)
    atomic_json(output / "metrics.json", {
        "summary": report["summary"][0], "status_counts": dict(Counter(row["status"] for row in records)),
    })


def run(args, config, api_base_url):
    if config["tools"] != "read,grep":
        raise ValueError("DCI exposes only read,grep in the offline tool container")
    host = AgentRun.load("dci-agent-lite", args.config)
    base, data, corpus = host.base, host.data, host.corpus
    dataset_sha = data.summary["dataset_sha256"]
    corpus_dir = export_corpus(cache_dir("dci") / "corpus", corpus, dataset_sha)
    suffix = f"-smoke-{args.per_template}-per-template" if args.per_template is not None else ""
    output = (args.output_dir or ROOT / "results" / f"zhquest-3.4-dci-read-grep-v1{suffix}").resolve()
    with directory_lock(output, blocking=False):
        queries, _ = host.select(output, per_template=args.per_template)
        manifest = {
            "backend": "docker",
            "settings": config, "dataset_sha256": dataset_sha, "sample_seed": base["seed"],
            "query_ids": [query["id"] for query in queries],
        }
        if api_base_url:
            manifest["openai_base_url"] = api_base_url
        freeze_json(output / "config.json", manifest)
        print(f"Prepared {len(corpus)} files and {len(queries)} selected queries in {output}", flush=True)
        if args.prepare_only:
            return output
        if not args.verify_sandbox:
            require_api_key()
        images = docker_images(config, args.image, args.tools_image)
        freeze_json(output / "image.json", images)
        with corpus_volume(corpus_dir, images["tools"], corpus) as volume:
            with tempfile.TemporaryDirectory(dir=output) as verification:
                verify_sandbox(images, volume, Path(verification), config, f"{corpus[0]['id']}.txt")
            if args.verify_sandbox:
                print("Verified Docker tool isolation without inference", flush=True)
                return output
            records = retrieve(output / "runs", queries, volume, images, config, api_base_url)
        score_run(output, records, data, queries, config["max_ranked_documents"])
        counts = Counter(row["status"] for row in records)
        print(f"DCI query statuses: {dict(counts)}", flush=True)
        if counts["agent_error"] or counts["launcher_error"]:
            raise SystemExit("DCI did not complete all launches; see the per-query logs")
    return output
