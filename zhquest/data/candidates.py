"""Select a matching Base run and validate ordered, finite Top-K candidates."""
import json
import math

import pyarrow.parquet as pq


def ranking_source(system, directories, dataset_sha):
    for directory in directories:
        path = directory / system / "ranking.parquet"
        if not path.is_file() or not (path.parent / "metrics.json").is_file():
            continue
        dataset = json.loads((directory / "dataset.json").read_text())
        if dataset.get("dataset_sha256") != dataset_sha:
            raise ValueError(f"Ranking uses a different dataset: {path}")
        return path
    raise FileNotFoundError(f"No completed Base ranking for {system} in {', '.join(map(str, directories))}")


def load_candidates(path, query_ids, document_ids, top_k):
    if top_k < 1 or not query_ids or len(set(query_ids)) != len(query_ids):
        raise ValueError("Expected a positive depth and distinct query IDs")
    selected = pq.read_table(path, columns=["query_id", "corpus_id", "rank", "score"],
                             filters=[("query_id", "in", list(query_ids)), ("rank", "<=", top_k)])
    pools = {qid: [] for qid in query_ids}
    for row in selected.to_pylist():
        pools[row["query_id"]].append((row["rank"], row["corpus_id"], row["score"]))
    for qid, rows in pools.items():
        rows.sort(key=lambda row: row[0])
        if ([row[0] for row in rows] != list(range(1, top_k + 1))
                or len({row[1] for row in rows}) != top_k
                or any(row[1] not in document_ids or row[2] is None or not math.isfinite(row[2]) for row in rows)):
            raise ValueError(f"Invalid Top-{top_k} pool for {qid} in {path}")
    return {qid: [[doc, score] for _, doc, score in rows] for qid, rows in pools.items()}
