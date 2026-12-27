"""Derive three rankings from each saved episode without contacting the model."""
import csv
import json

from zhquest.evaluation.reports import write_csv
from ..base import QueryResult
from . import protocol
from .core import TraceStore, publish

VALID_SUBMISSIONS = {"completed", "empty_submission"}


def compare(folders, output):
    protocol_key = None
    inference_key = None
    retrievers = {}
    rows = {"comparison.csv": [], "logic.csv": []}
    for folder in folders:
        manifest = json.loads((folder / "manifest.json").read_text())
        key = [manifest[k] for k in ("dataset", "queries", "pairs", "pair_sha256", "mode", "config")]
        key.extend(manifest.get(k) for k in ("loop", "reading", "preview_tokenizer_sha256", "submission_version"))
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


def route_results(store, query_ids, gold):
    for qid in query_ids:
        record = store.read(qid)
        results = protocol.rankings(record)
        visible = {h["id"] for s in record["searches"] for h in s["visible"]}
        deep = {h["id"] for s in record["searches"] for h in s["backend"]}
        stop = record["exploration_stop"]
        submission_failed = record["status"] not in VALID_SUBMISSIONS
        original_status = record.get("original_submission_status", record["status"])
        structured_status = record.get("structured_submission_status")
        exploration_failed = record.get("exploration_failed", stop != "answer")
        overflows = record.get("context_overflows")
        for route, ranking in results.items():
            failed = submission_failed if route == "agent_ranking" else exploration_failed
            pool = deep if route == "rrf_backend" else visible
            yield QueryResult(
                qid, ranking, route=route, status="failed" if failed else "completed",
                elapsed_seconds=record["seconds"], diagnostics={
                    "model_calls": record.get("model_calls"), "tool_calls": record.get("native_tool_calls"),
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
                    "invalid_ids": record.get("invalid_ids"),
                    "original_finish_reason": record.get("original_finish_reason"),
                    "structured_finish_reason": record.get("structured_finish_reason"),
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
                    "failed": int(failed)})


def evaluate(folder, manifest, data):
    ids = manifest["queries"]
    outputs = route_results(TraceStore(folder / "traces"), ids, data.labels.positive)
    rows, report = publish(folder, data, manifest.get("agent", "abseeker"), ids, outputs,
                           pairs=manifest["pairs"], mode=manifest.get("mode", "run"), variant=manifest.get("system"))
    # Retain the route comparison format consumed by the agent compare command.
    summaries = []
    for overall in report["summary"]:
        if overall["group"] != "overall":
            continue
        subset = [row for row in rows if row["route"] == overall["route"]]
        summary = dict(overall)
        for field in subset[0]:
            values = [row[field] for row in subset if row[field] is not None]
            if not values or isinstance(values[0], (int, float)):
                summary[field] = sum(values) / len(values) if values else None
        summaries.append(summary)
    logic = [{"route": row["route"], "pair_count": row["pair_count"], "transitions": row["transitions"],
              "pmrr_at_50_x100": 100 * row["pmrr"] if row["pmrr"] is not None else None,
              "top50_either_side": row["coverage"], "positive_hit_at_50": row["positive_hit"],
              "negative_hit_at_50": row["negative_hit"]}
             for row in report["contrast"] if row["k"] == 50 and row["contrast_type"] == "overall"]
    write_csv(folder / "comparison.csv", summaries)
    write_csv(folder / "logic.csv", logic)
