"""DCI-Agent-Lite corpus, isolated launches and host-side ranking conversion."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.parse import urlsplit

from .parser import parse_ranking
from .prompt import build_ir_prompt
from .recorder import RunRecorder
from .rpc import PiRpcClient, build_pi_command
from zhquest.io import atomic_json, digest, freeze_json
from ...base import QueryResult
from ...cache import cache_dir, directory_lock
from ...retrieval.core import document_text
from ...config import ROOT
from ..core import AgentRun, TraceStore, publish


QID = re.compile(r"Q[1-9][0-9]*")
TERMINAL = ("completed", "turn_limit", "timeout", "api_rejected")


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


@contextmanager
def pi_container(image, corpus_dir, *, offline=False):
    command = ["docker", "run", "--rm", "--detach", "--init", "--pull", "never", "--read-only",
               "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
               "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777",
               "--mount", f"type=bind,source={corpus_dir},target=/corpus,readonly"]
    if offline:
        command.extend(["--network", "none"])
    container = subprocess.check_output([*command, image], text=True).strip()
    try:
        yield container
    finally:
        subprocess.run(["docker", "rm", "-f", container], check=True, stdout=subprocess.DEVNULL)


def verify_sandbox(container, doc):
    subprocess.run(["docker", "exec", container, "node", "/opt/dci/dist/verify.js", doc],
                   check=True, timeout=90)


def agent_status(messages):
    # Only the final assistant message is decisive after a recoverable API error.
    last = next((m for m in reversed(messages) if m.get("role") == "assistant"), {})
    reason = last.get("stopReason")
    error = last.get("errorMessage") or ""
    if reason in ("error", "aborted", "content_filter"):
        refused = reason == "content_filter" or any(
            text in error.lower() for text in ("content_filter", "content exists risk"))
        return ("api_rejected" if refused else "agent_error"), error or reason
    if not last:
        return "agent_error", "Missing final assistant message"
    return "completed", None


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


def launch(work, query, corpus_ids, container, config, api_base_url):
    query_id = query["id"]
    folder = work / digest(query_id)
    prompt = build_ir_prompt(query["text"], config["corpus_hint"], config["max_ranked_documents"])
    recorder = RunRecorder(query_id, query["text"])
    client = PiRpcClient(build_pi_command(container, config), api_base_url, recorder)
    start = time.monotonic()
    ranking = []
    try:
        text = client.run(prompt, config["max_turns"], config["timeout_seconds"])
        status, error = agent_status(recorder.messages)
        if status == "completed" and not client.turn_limit:
            ranking = parse_ranking(text, corpus_ids, config["max_ranked_documents"])
    except TimeoutError as exc:
        status, error = "timeout", str(exc)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        status = "agent_error" if client.ack else "launcher_error"
        error = str(exc)
    if client.turn_limit:
        status, error = "turn_limit", f"Reached max_turns={config['max_turns']}"
    elapsed = time.monotonic() - start
    atomic_json(folder / "conversation.json", recorder.transcript(status))
    log = folder / "error.log"
    if error:
        key = os.environ.get("OPENAI_API_KEY")
        detail = client.stderr.decode(errors="replace")
        if key:
            error = error.replace(key, "[redacted]")
            detail = detail.replace(key, "[redacted]")
        log.write_text((error + "\n" + detail).strip(), encoding="utf-8")
    else:
        log.unlink(missing_ok=True)
    return dict(query_id=query_id, status=status, elapsed_seconds=elapsed, ranking=ranking,
                turn_count=recorder.turns, tool_metrics=recorder.tool_metrics(),
                agent_usage=dict(recorder.usage), error=error)


def retrieve(work, queries, corpus_ids, container, config, api_base_url=None):
    store = TraceStore(work, "result.json", TERMINAL)

    def dispatch(todo):
        with ThreadPoolExecutor(max_workers=config["max_concurrency"]) as pool:
            futures = {pool.submit(launch, work, q, corpus_ids, container, config, api_base_url): q["id"] for q in todo}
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


def query_results(records):
    for record in records:
        qid = record["query_id"]
        ranking = record["ranking"] if record["status"] == "completed" else []
        usage = record.get("agent_usage") or {}
        yield QueryResult(
            qid, ranking, status="completed" if record["status"] == "completed" else "failed",
            elapsed_seconds=record["elapsed_seconds"],
            diagnostics={"execution_status": record["status"], "turns": record["turn_count"],
                         "tool_calls": (record.get("tool_metrics") or {}).get("call_count"),
                         "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")},
        )


def score_run(output, records, data, queries, limit):
    ids = [query["id"] for query in queries]
    results = query_results(records)
    _, report = publish(output, data, "dci-agent-lite", ids, results, depth=limit)
    atomic_json(output / "metrics.json", {
        "summary": report["summary"][0], "status_counts": dict(Counter(row["status"] for row in records)),
    })


def run(args, config, api_base_url):
    host = AgentRun.load("dci-agent-lite", args.config)
    base, data, corpus = host.base, host.data, host.corpus
    dataset_sha = data.summary["dataset_sha256"]
    corpus_dir = export_corpus(cache_dir("dci") / "corpus", corpus, dataset_sha)
    suffix = f"-smoke-{args.per_template}-per-template" if args.per_template is not None else ""
    output = (args.output_dir or ROOT / "results" / f"zhquest-3.4-dci-read-grep-off-v2{suffix}").resolve()
    with directory_lock(output, blocking=False):
        queries, _ = host.select(output, per_template=args.per_template)
        if args.prepare_only:
            print(f"Prepared {len(corpus)} files and {len(queries)} selected queries in {output}", flush=True)
            return output

        corpus_ids = {doc["id"] for doc in corpus}
        # Check the exact flat directory before mounting it, including any existing cache.
        expected = {f"{doc_id}.txt" for doc_id in corpus_ids}
        with os.scandir(corpus_dir) as files:
            for item in files:
                if item.name not in expected or not item.is_file(follow_symlinks=False):
                    raise ValueError(f"Unexpected entry in DCI corpus: {item.name}")
                expected.remove(item.name)
        if corpus_dir.is_symlink() or expected:
            raise ValueError("DCI corpus must contain exactly the exported regular QID files")
        if not args.verify_sandbox:
            require_api_key()
        with pi_container(args.image, corpus_dir, offline=args.verify_sandbox) as container:
            verify_sandbox(container, f"{corpus[0]['id']}.txt")
            if args.verify_sandbox:
                print("Verified read/grep with a read-only corpus and no model requests", flush=True)
                return output
            image_id = subprocess.check_output(
                ["docker", "inspect", "--format", "{{.Image}}", container], text=True).strip()
            freeze_json(output / "config.json", {
                "backend": "pi-rpc-v2", "image": image_id, "settings": config,
                "dataset_sha256": dataset_sha, "sample_seed": base["seed"],
                "query_ids": [query["id"] for query in queries], "openai_base_url": api_base_url,
            })
            records = retrieve(output / "runs", queries, corpus_ids, container, config, api_base_url)
        score_run(output, records, data, queries, config["max_ranked_documents"])
        counts = Counter(row["status"] for row in records)
        print(f"DCI query statuses: {dict(counts)}", flush=True)
        if counts["agent_error"] or counts["launcher_error"]:
            raise SystemExit("DCI did not complete all launches; see the per-query logs")
    return output
