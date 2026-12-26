"""Read-only import of complete pre-refactor 3.4 runs with a frozen sample."""
import csv
import json

from zhquest.io import file_sha
from .evaluator import evaluate_files
from .rankings import query_state, validate_states

# The C-SCIR rename changed the README checksum only. All four tables are identical.
OLD_MANIFEST = "664d0f6fc4b8142b6d878cbdfe87a4dd7a2b5a3496ea13ac541d85b2e25f2f85"
RENAMED_MANIFEST = "aa03e7777438915cabdbd60c7e7e438e67b49726333eb97cbe379ac9a62d238e"


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def score_legacy(folder, data, output, *, templates=None):
    if (folder / "queries.parquet").exists():
        raise ValueError("Unfinished current export, missing evaluation.json")
    root = folder if (folder / "sample.json").exists() else folder.parent
    sample = read_json(root / "sample.json")
    source = sample["dataset_sha256"]
    current = data.summary["dataset_sha256"]
    if ((source != current and (source, current) != (OLD_MANIFEST, RENAMED_MANIFEST))
            or sample["corpus_ids_sha256"] != data.summary["corpus_ids_sha256"]):
        raise ValueError("Legacy sample uses a different dataset")
    ids = sample["query_ids"]
    rows = read_rows(folder / "per_query.csv")
    config = read_json(root / "config.json") if (root / "config.json").exists() else {}
    routes, mode, variant, candidate, elapsed = ["default"], "run", None, None, None
    states = []
    if (folder / "manifest.json").is_file():
        info = read_json(folder / "manifest.json")
        if (info["dataset"]["dataset_sha256"] != source or info["queries"] != ids
                or info["pairs"] != sample["pair_ids"]):
            raise ValueError("Legacy agent sample mismatch")
        method, variant, mode, k = info["agent"], info["system"], info["mode"], 50
        routes = ["rrf_visible", "rrf_backend", "agent_ranking"]
        if any(row["route"] == "base" for row in rows):
            routes.append("base")
        for row in rows:
            costs = {key: float(row[key]) for key in ("pool_recall", "pool_size", "subqueries", "visits",
                     "input_tokens", "output_tokens", "summary_calls", "summary_tokens") if row.get(key)}
            states.append(query_state(row["query_id"], int(row["returned"]), route=row["route"],
                                      status="failed" if int(row["failed"]) else "completed",
                                      elapsed_seconds=float(row["seconds"]), **costs))
    else:
        info = read_json(folder / "metrics.json")
        if info.get("dataset_sha256", config.get("dataset_sha256", source)) != source:
            raise ValueError("Legacy settings use a different dataset")
        elapsed = info.get("elapsed_seconds")
        if "settings" in config and "max_ranked_documents" in config["settings"]:
            method, k = "dci-agent-lite", config["settings"]["max_ranked_documents"]
            for row in rows:
                states.append(query_state(row["query_id"], int(row["documents"]), execution_status=row["status"],
                                          status="completed" if row["status"] == "completed" else "failed",
                                          turns=int(row["turns"]) if row["turns"] else None,
                                          elapsed_seconds=float(row["elapsed_seconds"])))
        else:
            method, k = info.get("system"), info.get("top_k", config.get("top_k"))
            if "candidate_sha256" in info:
                method, variant, candidate = info["method"], info["base_system"], info["candidate_sha256"]
                for i, qid in enumerate(ids):
                    saved = read_json(folder / "per_query" / f"{i:06d}.json")
                    if saved["query_id"] != qid:
                        raise ValueError("Legacy rerank checkpoint mismatch")
                    states.append(query_state(qid, k, fallback=bool(saved["trace"].get("fallback"))))
            elif info.get("method", "").startswith("BoolDecomposed"):
                method, variant = "booldecomposed", method
                for row in read_rows(folder / "candidate_diagnostics.csv"):
                    states.append(query_state(row["query_id"], int(row["returned_count"]),
                                              **{key: int(row[key]) for key in ("eligible_candidates",
                                                 "removed_by_difference", "gold_removed_by_difference")}))
            else:
                if "variant" in info or info.get("method") == "recursive-lao":
                    method, variant = "setcomp-lsr", info.get("variant", "recursive-lao")
                elif info.get("method", "").startswith("ITLR"):
                    method, variant = "itlr", method
                if not method or not k:
                    raise ValueError("Cannot determine legacy method or requested depth")
                states = [query_state(qid, min(k, len(data.corpus))) for qid in ids]
    if sorted((r.get("route", "default"), r["query_id"]) for r in rows) != sorted(
            (route, qid) for route in routes for qid in ids):
        raise ValueError("Incomplete legacy per-query records")
    manifest = {"format_version": 0, "dataset_sha256": current, "source_dataset_sha256": source,
                "method": method, "variant": variant, "mode": mode, "query_ids": ids, "routes": routes,
                "pair_ids": sample["pair_ids"], "annotated_decomposition": sample["annotated_decomposition"],
                "candidate_sha256": candidate, "elapsed_seconds": elapsed, "requested_k": k,
                "ranking_sha256": file_sha(folder / "ranking.parquet")}
    checked = validate_states(manifest, [{**row, "requested_k": k} for row in states])
    return evaluate_files(folder, data, output, manifest, checked, templates)
