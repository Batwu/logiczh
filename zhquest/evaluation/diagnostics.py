"""Operational statistics computed independently of retrieval quality."""
from .grouping import mean, pair_counts
from .rankings import EMPTY_REASONS, FAILURE_REASONS


def diagnostics(rows, k, elapsed_seconds=None):
    n = len(rows)
    failed = sum(row["status"] == "failed" for row in rows)
    elapsed = mean(r["elapsed_seconds"] for r in rows)
    result = {
        "query_count": n, "requested_k": k, "run_failed": failed == n,
        **pair_counts(rows), "pair_coverage_at_50": mean(r["pair_coverage_at_50"] for r in rows),
        "failure_rate": failed / n, "fallback_rate": mean(r["fallback"] for r in rows),
        "mean_returned": mean(r["returned_count"] for r in rows),
        "mean_effective_returned": mean(r["effective_count"] for r in rows),
        "empty_rate": mean(r["returned_count"] == 0 for r in rows),
        "valid_empty_rate": mean(r["result_type"] == "empty" for r in rows),
        "valid_short_rate": mean(r["result_type"] == "short" for r in rows),
        "full_rate": mean(r["result_type"] == "full" for r in rows),
        "mean_elapsed_seconds": elapsed,
        "amortized_seconds": elapsed_seconds / n if elapsed_seconds is not None else None,
    }
    for reason in (*EMPTY_REASONS, *FAILURE_REASONS, "unknown"):
        result[f"{reason}_count"] = sum(r["result_reason"] == reason for r in rows)
    result["invalid_output_rate"] = (result["invalid_format_count"] + result["invalid_documents_count"]
                                     + result["no_submission_count"]) / n
    result["truncation_rate"] = result["output_truncated_count"] / n
    for depth in (10, 50):
        result[f"under_{depth}_rate"] = mean(r["returned_count"] < depth for r in rows) if depth <= k else None
        result[f"valid_short_at_{depth}_rate"] = (
            mean(0 < r["effective_count"] < depth for r in rows) if depth <= k else None)
    for field in ("candidate_recall", "pool_ndcg_at_10", "pool_ndcg_at_50", "eligible_candidates",
                  "model_calls", "tool_calls", "subqueries", "visits", "turns", "input_tokens",
                  "output_tokens", "summary_calls", "summary_tokens", "pool_size", "pool_recall",
                  "removed_by_difference", "gold_removed_by_difference"):
        result[field] = mean(r.get(field) for r in rows)
    if "candidate_recall" in rows[0]:
        result["pools_without_positives"] = sum(r["candidate_recall"] == 0 for r in rows)
    return result


def evaluate_removals(diagnostics, gold):
    """Count excluded positives only after BoolDecomposed has finalized the ranking."""
    for row in diagnostics:
        row["gold_removed_by_difference"] = sum(doc in gold[row["query_id"]] for doc in row.pop("removed_ids"))
