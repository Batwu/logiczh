#!/usr/bin/env python3
"""Run official DCI-Agent-Lite IR with a corpus-only mount and score on the host."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq

from run_experiment import ROOT, atomic_json, digest, file_sha, metrics_for_ranking, prepare_dataset, write_csv
from run_search_r1 import PRIMARY_METRICS, select_queries

RANKING_HEADING = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?Relevant Documents\b", re.IGNORECASE)
RANKING_END = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?(?:Explanation|Exact Answer|Confidence)\b", re.IGNORECASE)
RANKED_PATH = re.compile(r"^\s*\d+[.)]\s+(.*?)\s*$")
QID = re.compile(r"Q[1-9][0-9]*")
CORPUS_FILE = re.compile(rf"(?:\./)?(?:/?corpus/)?({QID.pattern})\.txt")


def export_corpus(cache, corpus, archive_sha):
    target = cache / archive_sha
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / f"{archive_sha}.lock").open("a") as lock:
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


def parse_ranking(text, corpus_ids, limit):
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


def docker_image(config, image):
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise RuntimeError("Set OPENAI_API_KEY in the run environment before invoking the official DCI model")
    if not shutil.which("docker"):
        raise RuntimeError("Docker is required for the corpus-only read-only mount")
    completed = subprocess.run(["docker", "image", "inspect", image], check=True, capture_output=True, text=True)
    info, = json.loads(completed.stdout)
    labels = info["Config"]["Labels"] or {}
    for source in ("dci", "pi"):
        if labels.get(f"org.zhquest.{source}.revision") != config[f"{source}_revision"]:
            raise ValueError(f"{image} has an unexpected {source} revision; rebuild from the pinned checkouts")
    return info["Id"]


def run_query(work, query, corpus_dir, image_id, config):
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
    command = [
        "docker", "run", "--rm", "--init", "--pull", "never", "--name", name,
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", f"{os.getuid()}:{os.getgid()}", "--env", "OPENAI_API_KEY",
        "--mount", f"type=bind,source={corpus_dir},target=/corpus,readonly",
        "--mount", f"type=bind,source={folder},target=/run/query",
        image_id, "uv", "run", "python", "scripts/bcplus_eval/run_bcplus_eval.py",
        "--enable-ir", "--dataset", "/run/query/query.jsonl", "--corpus-dir", "/corpus",
        "--output-root", "/run/query/official", "--agent-dir", "/tmp/pi-agent",
        "--max-concurrency", "1",
    ]
    for key in ("provider", "model", "tools", "max_turns", "runtime_context_level",
                "pi_thinking_level", "node_max_old_space_size_mb", "corpus_hint"):
        command.extend(["--" + key.replace("_", "-"), str(config[key])])
    start = time.monotonic()
    returncode = None
    with (folder / "stdout.log").open("wb") as stdout, (folder / "stderr.log").open("wb") as stderr:
        try:
            returncode = subprocess.run(command, stdout=stdout, stderr=stderr,
                                        timeout=config["timeout_seconds"], check=False).returncode
            status = "completed" if returncode == 0 else "launcher_error"
        except subprocess.TimeoutExpired:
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


def score_run(output, records, corpus_ids, gold, metadata, limit):
    per_query, ranked = [], []
    groups = defaultdict(list)
    for record in records:
        qid = record["query_id"]
        ranking = parse_ranking(record["final_text"], corpus_ids, limit)
        meta = metadata[qid]
        metrics = metrics_for_ranking(ranking, gold[qid])
        row = {
            "query_id": qid, "template_id": meta["template_id"], "domain": meta["domain"],
            "gold_depends_on_inferred_false": meta["gold_depends_on_inferred_false"],
            "status": record["status"], "documents": len(ranking), "turns": record["turn_count"],
            "elapsed_seconds": record["elapsed_seconds"],
            **{metric: metrics[metric] for metric in PRIMARY_METRICS},
        }
        per_query.append(row)
        ranked.extend({"query_id": qid, "corpus_id": doc, "rank": rank}
                      for rank, doc in enumerate(ranking, 1))
        for label in ("overall", row["template_id"], row["domain"],
                      f"inferred_false={row['gold_depends_on_inferred_false']}"):
            groups[label].append(row)
    summary = [{"group": label, "query_count": len(rows),
                **{metric: sum(row[metric] for row in rows) / len(rows) for metric in PRIMARY_METRICS},
                "empty_rankings": sum(row["documents"] == 0 for row in rows)}
               for label, rows in groups.items()]
    write_csv(output / "per_query.csv", per_query)
    write_csv(output / "summary.csv", summary)
    schema = pa.schema([("query_id", pa.string()), ("corpus_id", pa.string()), ("rank", pa.int32())])
    temp = output / "ranking.parquet.partial"
    pq.write_table(pa.Table.from_pylist(ranked, schema), temp, compression="zstd")
    temp.replace(output / "ranking.parquet")
    atomic_json(output / "metrics.json", {
        "summary": summary[0], "status_counts": dict(Counter(row["status"] for row in per_query)),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "experiment_zhquest_v3_dci.json")
    parser.add_argument("--image", default="zhquest-dci:fixed")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--per-template", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.per_template is not None and args.per_template < 1:
        parser.error("--per-template must be positive")
    config = json.loads(args.config.read_text())
    base = json.loads((ROOT / config["dataset_config"]).read_text())
    corpus, canonical, gold, metadata, dataset = prepare_dataset(base)
    queries = select_queries(canonical, metadata, args.per_template, base["seed"])
    archive_sha = dataset["archive_sha256"]
    corpus_dir = export_corpus(ROOT / ".cache" / "dci" / "corpus", corpus, archive_sha)
    suffix = f"-smoke-{args.per_template}-per-template" if args.per_template is not None else ""
    output = (args.output_dir or ROOT / "results" / f"zhquest-v3-dci-v1{suffix}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save_manifest(output / "config.json", {
            "settings": config, "dataset_archive_sha256": archive_sha, "sample_seed": base["seed"],
            "query_ids": [query["id"] for query in queries], "adapter_sha256": file_sha(Path(__file__)),
        })
        print(f"Prepared {len(corpus)} files and {len(queries)} selected queries in {output}", flush=True)
        if args.prepare_only:
            return
        image_id = docker_image(config, args.image)
        save_manifest(output / "image.json", {"id": image_id})
        work = output / "runs"
        with ThreadPoolExecutor(max_workers=config["max_concurrency"]) as pool:
            records = list(pool.map(lambda query: run_query(work, query, corpus_dir, image_id, config), queries))
        score_run(output, records, {doc["id"] for doc in corpus}, gold, metadata, config["max_ranked_documents"])
        counts = Counter(row["status"] for row in records)
        print(f"DCI query statuses: {dict(counts)}", flush=True)
        if counts["agent_error"] or counts["launcher_error"]:
            raise SystemExit("DCI did not complete all launches; see the per-query logs")


if __name__ == "__main__":
    main()
