"""Label-free method inputs and rank-preserving, variable-length output adapters."""
from dataclasses import dataclass, field
from itertools import islice
from typing import Sequence

from .registry import get_method


@dataclass(frozen=True)
class MethodInput:
    queries: list[dict]
    corpus: list[dict]
    annotations: dict | None = None
    candidates: dict | None = None

    @classmethod
    def from_dataset(cls, data, name, *, queries=None, candidates=None):
        spec = get_method(name)
        rows = data.queries if queries is None else queries
        inputs = [{"id": q["id"], "text": q["text"]} for q in rows]
        ids = {q["id"] for q in inputs}
        if spec.needs_candidates != (candidates is not None):
            raise ValueError(f"Unexpected or missing candidate pool for {name}")
        if candidates is not None:
            return cls.for_candidates(rows, data.corpus, candidates)
        corpus = []
        if spec.family != "agent":
            corpus = [{k: doc[k] for k in ("id", "title", "text")} for doc in data.corpus]
        annotations = None
        if spec.annotated:
            if not data.annotations or not ids <= data.annotations.keys():
                raise ValueError(f"Missing annotated queries for {name}")
            annotations = {q: data.annotations[q] for q in ids}
        return cls(inputs, corpus, annotations)

    @classmethod
    def for_candidates(cls, queries, corpus, candidates):
        inputs = [{"id": q["id"], "text": q["text"]} for q in queries]
        ids = {q["id"] for q in inputs}
        if set(candidates) != ids:
            raise ValueError("Candidate query coverage mismatch")
        allowed = {doc for pool in candidates.values() for doc, _ in pool}
        documents = [{k: doc[k] for k in ("id", "title", "text") if k in doc}
                     for doc in corpus if doc["id"] in allowed]
        if len(documents) != len(allowed):
            raise ValueError("Unknown candidate document")
        return cls(inputs, documents, candidates=candidates)


@dataclass(frozen=True)
class QueryResult:
    query_id: str
    doc_ids: Sequence[str]
    scores: Sequence[float] | None = None
    route: str = "default"
    status: str = "completed"
    fallback: bool = False
    elapsed_seconds: float | None = None
    diagnostics: dict = field(default_factory=dict)
    result_reason: str | None = None

    def state(self):
        from zhquest.evaluation.rankings import query_state
        if {"query_id", "route", "status", "returned_count", "fallback", "elapsed_seconds",
                "requested_k", "result_reason", "result_type", "effective_count"} & self.diagnostics.keys():
            raise ValueError("Diagnostics must not override common state fields")
        return query_state(self.query_id, len(self.doc_ids), route=self.route, status=self.status,
                           result_reason=self.result_reason, fallback=self.fallback,
                           elapsed_seconds=self.elapsed_seconds, **self.diagnostics)


def write_results(path, results):
    """Stream at most 32 rankings at a time. Empty results still have a state."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from zhquest.evaluation.rankings import RANKING_SCHEMA

    temp = path.with_name(path.name + ".partial")
    results = iter(results)
    states = []
    seen = set()
    try:
        with pq.ParquetWriter(temp, RANKING_SCHEMA, compression="zstd") as writer:
            while batch := list(islice(results, 32)):
                queries, docs, positions, scores, routes = [], [], [], [], []
                for result in batch:
                    key = result.route, result.query_id
                    n = len(result.doc_ids)
                    if key in seen or result.status not in ("completed", "failed"):
                        raise ValueError(f"Duplicate or invalid query result: {key}")
                    seen.add(key)
                    if result.scores is not None and len(result.scores) != n:
                        raise ValueError(f"Score length mismatch: {key}")
                    states.append(result.state())
                    queries.extend([result.query_id] * n)
                    docs.extend(result.doc_ids)
                    positions.extend(range(1, n + 1))
                    scores.extend([None] * n if result.scores is None else result.scores)
                    routes.extend([result.route] * n)
                if docs:
                    writer.write_table(pa.Table.from_arrays([queries, docs, positions, scores, routes],
                                                            schema=RANKING_SCHEMA))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return states


def export_ranking(path, ranks, scores, doc_ids, query_ids):
    """Adapt both rectangular search matrices and ragged set-composition results."""
    import numpy as np

    documents = np.asarray(doc_ids, dtype=object)

    def rows():
        for qid, indices, values in zip(query_ids, ranks, scores, strict=True):
            indices = np.asarray(indices)
            if indices.size and (indices.dtype.kind not in "iu" or indices.min() < 0 or indices.max() >= len(documents)):
                raise ValueError(f"Invalid document indices for {qid}")
            yield QueryResult(qid, documents[indices] if indices.size else [], values)

    return write_results(path, rows())
