#!/usr/bin/env python3
"""Run official DCI-Agent-Lite IR with filesystem isolation and score on the host."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from zhquest.evaluation.evaluator import finish_run

from zhquest.data.dataset import load_dataset
from zhquest.methods.config import AGENT_CONFIGS, ROOT, load_config, load_agent_config
from zhquest.methods.cache import cache_dir, methods_hash
from zhquest.methods.base import MethodInput, QueryResult, write_results
from zhquest.io import atomic_json, digest, file_sha
from zhquest.data.sampling import freeze_sample, select_queries
from dci_macos import MacOSRuntime, OFFICIAL_RUNNER, check_macos, run_native, verify_sandbox

RANKING_HEADING = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?Relevant Documents\b", re.IGNORECASE)
RANKING_END = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?(?:Explanation|Exact Answer|Confidence)\b", re.IGNORECASE)
RANKED_PATH = re.compile(r"^\s*\d+[.)]\s+(.*?)\s*$")
QID = re.compile(r"Q[1-9][0-9]*")
CORPUS_FILE = re.compile(rf"(?:\./)?(?:/?corpus/)?({QID.pattern})\.txt")


def export_corpus(cache, corpus, dataset_sha):
    target = cache / dataset_sha
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / f"{dataset_sha}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.is_dir():
            with tempfile.TemporaryDirectory(dir=cache) as staging:
                folder = Path(staging) / "corpus"
                folder.mkdir()
                for doc in corpus:
                    if not QID.fullmatch(doc["id"]):
                        raise ValueError(f"Invalid corpus ID: {doc['id']!r}")
                    (folder / f"{doc['id']}.txt").write_text(doc["title"] + "\n" + doc["text"], encoding="utf-8")
                folder.rename(target)
    return target


def parse_ranking(text, corpus_ids, limit, corpus_dir=None):
    ranking = {}
    inside_section = False
    for line in text.splitlines():
        if RANKING_HEADING.match(line):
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
                path = path.removeprefix(str(corpus_dir) + "/")
            match = CORPUS_FILE.fullmatch(path)
            if match and match[1] in corpus_ids:
                ranking.setdefault(match[1], None)
        if len(ranking) == limit:
            break
    return list(ranking)


def save_manifest(path, value):
    if path.is_file() and json.loads(path.read_text()) != value:
        raise ValueError(f"Run settings differ from {path}; choose a new output directory")
    atomic_json(path, value)


def require_api_key():
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise RuntimeError("Set OPENAI_API_KEY in the run environment before invoking the official DCI model")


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


def docker_image(config, image):
    if not shutil.which("docker"):
        raise RuntimeError("Docker is required for the corpus-only read-only mount")
    completed = subprocess.run(["docker", "image", "inspect", image], check=True, capture_output=True, text=True)
    info, = json.loads(completed.stdout)
    labels = info["Config"]["Labels"] or {}
    for source in ("dci", "pi"):
        if labels.get(f"org.zhquest.{source}.revision") != config[f"{source}_revision"]:
            raise ValueError(f"{image} has an unexpected {source} revision; rebuild from the pinned checkouts")
    return info["Id"]


def run_query(work, query, corpus_dir, image_id, config, native=None, api_base_url=None):
    query_id = query["id"]
    query_root = work / digest(query_id)
    query_root.mkdir(parents=True, exist_ok=True)
    record_path = query_root / "launch.json"
    if record_path.is_file():
        record = json.loads(record_path.read_text())
        if record["status"] in ("completed", "turn_limit", "timeout"):
            return record
    attempt = uuid4().hex
    folder = query_root / attempt
    folder.mkdir()
    (folder / "query.jsonl").write_text(
        json.dumps({"query_id": query_id, "query": query["text"]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    name = f"zhquest-dci-{attempt}"
    paths = folder if native else Path("/run/query")
    shutil.copyfile(Path(__file__).with_name("dci_ir.py"), folder / "dci_ir.py")
    adapter = ["-I", str(paths / "dci_ir.py"), str((native.dci / OFFICIAL_RUNNER) if native else OFFICIAL_RUNNER),
               str(config["max_ranked_documents"])]
    agent_relative = Path("home/pi-agent")
    if api_base_url:
        atomic_json(folder / agent_relative / "models.json", {
            "providers": {"openai": {"baseUrl": api_base_url}},
        })
    arguments = [
        "--enable-ir", "--dataset", str(paths / "query.jsonl"),
        "--corpus-dir", str(corpus_dir if native else Path("/corpus")),
        "--output-root", str(paths / "official"),
        "--agent-dir", str(paths / agent_relative) if native or api_base_url else "/tmp/pi-agent",
        "--max-concurrency", "1",
    ]
    for key in ("provider", "model", "tools", "max_turns", "runtime_context_level",
                "pi_thinking_level", "node_max_old_space_size_mb", "corpus_hint"):
        arguments.extend(["--" + key.replace("_", "-"), str(config[key])])
    if native:
        arguments.extend(["--package-dir", str(native.pi / "packages" / "coding-agent")])
        command = native.command(folder, corpus_dir, [native.python, *adapter, *arguments])
    else:
        command = [
            "docker", "run", "--rm", "--init", "--pull", "never", "--name", name,
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", f"{os.getuid()}:{os.getgid()}", "--env", "OPENAI_API_KEY",
            "--mount", f"type=bind,source={corpus_dir},target=/corpus,readonly",
            "--mount", f"type=bind,source={folder},target=/run/query",
            image_id, "uv", "run", "python", *adapter, *arguments,
        ]
    start = time.monotonic()
    returncode = None
    with (folder / "stdout.log").open("wb") as stdout, (folder / "stderr.log").open("wb") as stderr:
        try:
            options = {"stdout": stdout, "stderr": stderr, "timeout": config["timeout_seconds"]}
            if native:
                returncode = run_native(command, cwd=native.dci, env=native.environment(folder), **options)
            else:
                returncode = subprocess.run(command, check=False, **options).returncode
            status = "completed" if returncode == 0 else "launcher_error"
        except subprocess.TimeoutExpired:
            if not native:
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False, timeout=30)
            status = "timeout"
    official_path = folder / "official" / query_id / "result.json"
    result = json.loads(official_path.read_text()) if official_path.is_file() else {}
    if status == "completed":
        if (result.get("run_status") != "completed" or result.get("run_error")
                or result.get("launcher_returncode") not in (None, 0)):
            status = "agent_error"
        elif f"Reached max_turns={config['max_turns']};" in result.get("launcher_stderr_tail", ""):
            status = "turn_limit"
    record = {
        "query_id": query_id, "status": status, "returncode": returncode, "attempt": attempt,
        "elapsed_seconds": time.monotonic() - start, "turn_count": result.get("turn_count"),
        "tool_metrics": result.get("tool_metrics", {}), "agent_usage": result.get("agent_usage", {}),
        "final_text": result.get("final_text", "") if status == "completed" else "",
    }
    atomic_json(record_path, record)
    return record


def score_run(output, records, data, queries, limit, corpus_dir=None):
    results = []
    corpus_ids = {doc["id"] for doc in data.corpus}
    for record in records:
        qid = record["query_id"]
        ranking = parse_ranking(record["final_text"], corpus_ids, limit, corpus_dir)
        usage = record.get("agent_usage") or {}
        results.append(QueryResult(
            qid, ranking, status="completed" if record["status"] == "completed" else "failed",
            elapsed_seconds=record["elapsed_seconds"],
            diagnostics={"execution_status": record["status"], "turns": record["turn_count"],
                         "tool_calls": (record.get("tool_metrics") or {}).get("call_count"),
                         "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")},
        ))
    states = write_results(output / "ranking.parquet", results)
    report = finish_run(output, data, "dci-agent-lite", [query["id"] for query in queries], limit, states=states)
    atomic_json(output / "metrics.json", {
        "summary": report["summary"][0], "status_counts": dict(Counter(row["status"] for row in records)),
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=AGENT_CONFIGS["dci-agent-lite"])
    parser.add_argument("--backend", choices=("macos", "docker"),
                        default="macos" if sys.platform == "darwin" else "docker")
    parser.add_argument("--image", default="zhquest-dci:fixed")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--per-template", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--verify-sandbox", action="store_true", help="Check native filesystem isolation for each selected query")
    args = parser.parse_args(argv)
    if args.per_template is not None and args.per_template < 1:
        parser.error("--per-template must be positive")
    if args.verify_sandbox and args.backend != "macos":
        parser.error("--verify-sandbox is for the macOS backend")
    if args.backend == "macos" and not args.prepare_only:
        check_macos()
    try:
        config = load_agent_config("dci-agent-lite", args.config)
    except ValueError as exc:
        parser.error(str(exc))
    api_base_url = openai_base_url()
    if api_base_url and config["provider"] != "openai":
        parser.error("OPENAI_BASE_URL requires the openai provider")
    base = load_config(config["dataset_config"])
    data = load_dataset(base)
    corpus = data.corpus
    inputs = MethodInput.from_dataset(data, "dci-agent-lite")
    queries = select_queries(inputs.queries, data.metadata, args.per_template, base["seed"])
    dataset_sha = data.summary["dataset_sha256"]
    corpus_dir = export_corpus(cache_dir("dci") / "corpus", corpus, dataset_sha)
    suffix = f"-smoke-{args.per_template}-per-template" if args.per_template is not None else ""
    implementation = "-macos" if args.backend == "macos" else ""
    output = (args.output_dir or ROOT / "results" / f"zhquest-3.4-dci{implementation}-v1{suffix}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze_sample(output, data, queries, base["seed"], args.per_template)
        manifest = {
            "methods_sha256": methods_hash(), "ir_adapter_sha256": file_sha(Path(__file__).with_name("dci_ir.py")),
            "settings": config, "dataset_sha256": dataset_sha, "sample_seed": base["seed"],
            "query_ids": [query["id"] for query in queries], "adapter_sha256": file_sha(Path(__file__)),
        }
        if args.backend == "macos":
            manifest["macos_adapter_sha256"] = file_sha(Path(__file__).with_name("dci_macos.py"))
        if api_base_url:
            manifest["openai_base_url"] = api_base_url
        save_manifest(output / "config.json", manifest)
        print(f"Prepared {len(corpus)} files and {len(queries)} selected queries in {output}", flush=True)
        if args.prepare_only:
            return output
        protected = [ROOT / base["data_dir"] / name / "test.parquet"
                     for name in ("qrels", "queries", "contrast_pairs")]
        if args.verify_sandbox:
            try:
                verification_runtime = MacOSRuntime.load(config)
            except RuntimeError as exc:
                print(f"Checking the filesystem policy before native setup: {exc}", flush=True)
                verification_runtime = None
            with tempfile.TemporaryDirectory(dir=output) as verification:
                for index, query in enumerate(queries):
                    scratch = Path(verification) / digest(query["id"])
                    scratch.mkdir()
                    doc = corpus_dir / f"{corpus[index % len(corpus)]['id']}.txt"
                    verify_sandbox(scratch, corpus_dir, doc, protected, verification_runtime)
            print(f"Verified macOS sandbox for {len(queries)} queries", flush=True)
            return output
        require_api_key()
        native, image_id = None, None
        if args.backend == "macos":
            native = MacOSRuntime.load(config)
            with tempfile.TemporaryDirectory(dir=output) as verification:
                doc = corpus_dir / f"{corpus[0]['id']}.txt"
                verify_sandbox(Path(verification), corpus_dir, doc, protected, native)
            save_manifest(output / "native.json", native.manifest())
        else:
            image_id = docker_image(config, args.image)
            save_manifest(output / "image.json", {"id": image_id})
        work = output / "runs"
        with ThreadPoolExecutor(max_workers=config["max_concurrency"]) as pool:
            records = list(pool.map(
                lambda query: run_query(work, query, corpus_dir, image_id, config, native, api_base_url),
                queries,
            ))
        score_run(output, records, data, queries,
                  config["max_ranked_documents"], corpus_dir if native else None)
        counts = Counter(row["status"] for row in records)
        print(f"DCI query statuses: {dict(counts)}", flush=True)
        if counts["agent_error"] or counts["launcher_error"]:
            raise SystemExit("DCI did not complete all launches; see the per-query logs")
    return output


if __name__ == "__main__":
    main()
