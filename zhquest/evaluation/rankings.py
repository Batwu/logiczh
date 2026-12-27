"""On-disk contracts for completed runs. Rank, not physical row order, is authoritative."""
import math

import pyarrow as pa
import pyarrow.parquet as pq

RANKING_SCHEMA = pa.schema([("query_id", pa.string()), ("corpus_id", pa.string()),
                            ("rank", pa.int32()), ("score", pa.float32()), ("route", pa.string())])
EMPTY_REASONS = ("no_match", "empty_set", "explicit_empty")
FAILURE_REASONS = ("invalid_format", "invalid_documents", "no_submission", "output_truncated",
                   "timeout", "budget_exceeded", "api_error", "execution_error")


def normalize_failure(code, *, finish_reason=None, failure_reason=None, invalid_ids=0):
    """Translate recorded execution codes without guessing from the size of the ranking."""
    if code == "invalid_submission":
        return "invalid_documents" if invalid_ids else "invalid_format"
    if code == "api_error" and failure_reason in ("Timeout", "ConnectTimeout", "ReadTimeout"):
        return "timeout"
    if code == "agent_error" and finish_reason == "error":
        return "api_error"
    if code in FAILURE_REASONS:
        return code
    return {
        "stream_timeout": "timeout", "turn_limit": "budget_exceeded", "context_token_limit": "budget_exceeded",
        "tool_count_limit": "budget_exceeded", "prompt_too_long": "budget_exceeded",
        "api_rejected": "api_error", "inference_error": "api_error",
        "agent_error": "execution_error", "launcher_error": "execution_error",
        "native_error": "execution_error", "exploration_error": "execution_error",
        "empty_fol": "no_submission", "invalid_fol": "invalid_format", "truncated_fol": "output_truncated",
        "no_final_answer": "no_submission", "no_final_answer_after_tools_disabled": "no_submission",
        "giveup": "no_submission",
    }.get(code, "unknown")


def recorded_reason(row):
    if row["status"] == "failed":
        code = row.get("execution_status")
        if row["route"] == "agent_ranking":
            code = row.get("structured_submission_status") or row.get("submission_status")
        if code in (None, "no_submission"):
            code = row.get("exploration_stop") or code
        return normalize_failure(code, finish_reason=row.get("finish_reason"),
                                 failure_reason=row.get("failure_reason"), invalid_ids=row.get("invalid_ids"))
    if row["returned_count"]:
        return "ranked"
    if row["route"] == "agent_ranking" and row.get("submission_status") == "empty_submission":
        return "explicit_empty"
    return "unknown"


def write_table(path, rows, schema=None):
    tmp = path.with_suffix(".parquet.partial")
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)


def query_state(qid, count, *, route="default", status="completed", fallback=False,
                elapsed_seconds=None, result_reason=None, **details):
    row = {"query_id": qid, "route": route, "status": status, "returned_count": count,
           "fallback": fallback, "elapsed_seconds": elapsed_seconds, **details}
    if result_reason is None:
        result_reason = recorded_reason(row)
        if result_reason == "unknown":
            result_reason = "execution_error" if status == "failed" else "no_match"
    return {**row, "result_reason": result_reason}


def validate_states(manifest, rows):
    ids, routes, k = manifest["query_ids"], manifest["routes"], manifest["requested_k"]
    if (not ids or len(ids) != len(set(ids)) or not routes or len(routes) != len(set(routes))
            or type(k) is not int or k <= 0):
        raise ValueError("Invalid query manifest or depth")
    states = {}
    for row in rows:
        key = row["route"], row["query_id"]
        count, elapsed = row["returned_count"], row["elapsed_seconds"]
        if (key in states or row["status"] not in {"completed", "failed"} or type(row["fallback"]) is not bool
                or row["requested_k"] != k or type(count) is not int or not 0 <= count <= k
                or elapsed is not None and (not math.isfinite(elapsed) or elapsed < 0)):
            raise ValueError(f"Invalid or duplicate query state: {key}")
        failed = row["status"] == "failed"
        # Earlier runs preserve status and counts but may not identify why a list is empty.
        reason = row.get("result_reason") or recorded_reason(row)
        if failed:
            kind, allowed = "failed", FAILURE_REASONS
        elif not count:
            kind, allowed = "empty", EMPTY_REASONS
        else:
            kind, allowed = ("short" if count < k else "full"), ("ranked",)
        if reason not in allowed and reason != "unknown":
            raise ValueError(f"Inconsistent result reason for {key}: {reason}")
        states[key] = {**row, "result_reason": reason, "result_type": kind,
                       "effective_count": 0 if failed else count}
    if set(states) != {(route, qid) for route in routes for qid in ids}:
        raise ValueError("Incomplete query status coverage or unknown route")
    return states


def read_rankings(path, states, corpus):
    documents = {d["id"]: d["id"] for d in corpus}
    expected = sum(s["returned_count"] for s in states.values())
    file = pq.ParquetFile(path)
    if file.metadata.num_rows != expected:
        raise ValueError("Ranking length differs from recorded query counts")
    rankings = {key: [None] * row["returned_count"] for key, row in states.items()}
    for batch in file.iter_batches(batch_size=32768):
        cols = batch.to_pydict()
        qids = cols["query_id"]
        routes = cols.get("route", ["default"] * len(qids))
        scores = cols.get("score", [None] * len(qids))
        for route, qid, rank, doc, score in zip(routes, qids, cols["rank"], cols["corpus_id"], scores, strict=True):
            order = rankings.get((route, qid))
            if (order is None or type(rank) is not int or not 1 <= rank <= len(order)
                    or order[rank - 1] is not None or doc not in documents
                    or score is not None and (type(score) not in (float, int) or not math.isfinite(score))):
                raise ValueError(f"Invalid ranking for {route}/{qid} at rank {rank}")
            order[rank - 1] = documents[doc]
    for key, order in rankings.items():
        if None in order or len(order) != len(set(order)):
            raise ValueError(f"Missing rank or duplicate document for {key}")
    return rankings
