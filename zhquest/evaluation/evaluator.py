"""One scoring path for newly exported rankings and offline recomputation."""
import json

import pyarrow.parquet as pq

from zhquest.io import atomic_json, digest, file_sha
from .contrast import evaluate_contrasts
from .diagnostics import diagnostics
from .grouping import summarize
from .metrics import metrics_for_ranking, pool_metrics
from .rankings import query_state, read_rankings, validate_states, write_table
from .reports import write_report


def finish_run(folder, data, method, ids, k, *, states=None, routes=("default",), pair_ids=(),
               mode="run", variant=None, candidate_sha256=None, elapsed_seconds=None):
    """Finalize only after ranking export. Variable-length methods must supply explicit states."""
    if states is None:
        states = [query_state(qid, min(k, len(data.corpus))) for qid in ids]
    rows = [{**state, "requested_k": k} for state in states]
    manifest = {
        "format_version": 1, "method": method, "variant": variant, "mode": mode,
        "dataset_sha256": data.summary["dataset_sha256"], "query_ids": ids, "routes": list(routes),
        "annotated_decomposition": data.annotations is not None, "pair_ids": list(pair_ids),
        "requested_k": k, "candidate_sha256": candidate_sha256, "elapsed_seconds": elapsed_seconds,
        "ranking_sha256": file_sha(folder / "ranking.parquet"),
    }
    validate_states(manifest, rows)
    write_table(folder / "queries.parquet", rows)
    manifest["states_sha256"] = file_sha(folder / "queries.parquet")
    report = score_saved(folder, data, folder, manifest=manifest)
    atomic_json(folder / "evaluation.json", manifest)
    return report


def score_saved(folder, data, output, *, manifest=None, templates=None):
    if manifest is None:
        manifest = json.loads((folder / "evaluation.json").read_text())
    if manifest["format_version"] != 1 or manifest["dataset_sha256"] != data.summary["dataset_sha256"]:
        raise ValueError(f"{folder}: incompatible release or ranking format")
    for name, key in (("queries", "states_sha256"), ("ranking", "ranking_sha256")):
        if file_sha(folder / f"{name}.parquet") != manifest[key]:
            raise ValueError(f"{folder}: {name} fingerprint mismatch")
    states = validate_states(manifest, pq.ParquetFile(folder / "queries.parquet").read().to_pylist())
    return evaluate_files(folder, data, output, manifest, states, templates)


def evaluate_files(folder, data, output, manifest, states, templates=None):
    ids, k = manifest["query_ids"], manifest["requested_k"]
    if not set(ids) <= data.metadata.keys():
        raise ValueError("Unknown query IDs in evaluation manifest")
    pairs = manifest["pair_ids"] or None
    if pairs and len(pairs) != len(set(pairs)):
        raise ValueError("Duplicate selected pair")
    for pid in pairs or ():
        pair = data.labels.pairs.get(pid)
        if not pair or pair["query_a"] not in ids or pair["query_b"] not in ids:
            raise ValueError("Invalid selected pair")
    orders = read_rankings(folder / "ranking.parquet", states, data.corpus)
    pool = None
    if manifest["candidate_sha256"]:
        saved = json.loads((folder.parent / "candidates.json").read_text())
        pool = saved["candidates"]
        settings = saved["settings"]
        if (digest(pool) != manifest["candidate_sha256"] or set(pool) != set(ids)
                or settings["dataset_sha256"] != manifest.get("source_dataset_sha256", manifest["dataset_sha256"]) or settings["top_k"] != k
                or settings["candidate_sha256"] != manifest["candidate_sha256"]):
            raise ValueError("Candidate fingerprint or scope mismatch")
    if templates:
        ids = [qid for qid in ids if data.metadata[qid]["template_id"] in templates]
        if set(templates) != {data.metadata[q]["template_id"] for q in ids}:
            raise ValueError(f"{folder}: requested templates not covered")
        if pairs:
            pairs = [pid for pid in pairs if all(data.labels.pairs[pid][key] in ids for key in ("query_a", "query_b"))]
    selected = set(ids)
    if pairs is None:
        pairs = [pid for pid, pair in data.labels.pairs.items()
                 if pair["query_a"] in selected and pair["query_b"] in selected]
    report = {"pair_ids_sha256": digest(sorted(pairs)), "evaluation_version": 3, "inputs": manifest,
              "query_ids_sha256": digest(sorted(ids)),
              "templates": sorted({data.metadata[q]["template_id"] for q in ids}, key=lambda t: int(t[1:])),
              "summary": [], "contrast": [], "diagnostics": []}
    all_rows, pair_rows = [], []
    for route in manifest["routes"]:
        rows, rankings, failed = [], {}, set()
        for qid in ids:
            state = states[route, qid]
            ranking = orders[route, qid]
            is_failed = state["status"] == "failed"
            if is_failed:
                failed.add(qid)
            rankings[qid] = ranking
            gold = data.labels.positive[qid]
            scores = metrics_for_ranking(ranking, gold, k, negatives=data.labels.negative.get(qid, ()),
                                         failed=is_failed)
            if pool is not None:
                candidates = [doc for doc, _ in pool[qid]]
                scores.update(pool_metrics(ranking, gold, candidates, k, failed=is_failed))
                if state["fallback"] and ranking != candidates:
                    raise ValueError("Fallback changed candidate order")
                if not is_failed and k in (10, 50, 100, 1000) and scores[f"recall_at_{k}"] != scores["candidate_recall"]:
                    raise ValueError("Reranking changed candidate recall")
            rows.append({**state, **data.metadata[qid], "gold_count": len(gold), **scores})
        contrasts, details = evaluate_contrasts(rankings, data.labels, k, pairs, failed)
        pair_rows.extend({"route": route, **row} for row in details)
        summary = summarize(rows)
        diag = diagnostics(rows, k, None if templates else manifest["elapsed_seconds"])
        for key, group in (("summary", summary), ("diagnostics", [diag]), ("contrast", contrasts)):
            report[key].extend({"route": route, **row} for row in group)
        all_rows.extend(rows)
    write_report(output, report, all_rows, pair_rows)
    return report
