"""On-disk contracts for completed runs. Rank, not physical row order, is authoritative."""
import math

import pyarrow as pa
import pyarrow.parquet as pq

RANKING_SCHEMA = pa.schema([("query_id", pa.string()), ("corpus_id", pa.string()),
                            ("rank", pa.int32()), ("score", pa.float32()), ("route", pa.string())])


def write_table(path, rows, schema=None):
    tmp = path.with_suffix(".parquet.partial")
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)


def query_state(qid, count, *, route="default", status="completed", fallback=False,
                elapsed_seconds=None, **details):
    return {"query_id": qid, "route": route, "status": status, "returned_count": count,
            "fallback": fallback, "elapsed_seconds": elapsed_seconds, **details}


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
        states[key] = row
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
