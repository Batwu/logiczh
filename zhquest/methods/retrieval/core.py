"""Label-free full-corpus retrieval. A backend can produce several independent heads."""
from typing import NamedTuple, Protocol

import numpy as np

from ..encoding import top_indices


class Ranking(NamedTuple):
    ranks: np.ndarray | list[np.ndarray]
    scores: np.ndarray | list[np.ndarray]
    details: dict


class Retriever(Protocol):
    def build_index(self, documents: list[str]) -> None: ...
    def encode_queries(self, queries: list[str]): ...
    def search(self, encoded, k: int) -> dict[str, Ranking]: ...


def document_text(row):
    return row["title"] + "\n" + row["text"]


def rank_rows(rows, query_count, document_count, k):
    """Stream scores in corpus order. Break all ties by the original document index."""
    width = min(k, document_count)
    ranks = np.empty((query_count, width), dtype=np.int32)
    scores = np.empty(ranks.shape, dtype=np.float32)
    for i, row in zip(range(query_count), rows, strict=True):
        if row.shape != (document_count,):
            raise ValueError("Expected one score for every document")
        ranks[i] = top_indices(row, width)
        scores[i] = row[ranks[i]]
    return ranks, scores


def retrieve(backend: Retriever, documents, queries, k):
    """Run one index build and query encoding per group. An empty mapping means paused."""
    if not documents or not queries or k < 1:
        raise ValueError("Full retrieval requires documents, queries and a positive depth")
    backend.build_index(documents)
    encoded = backend.encode_queries(queries)
    results = backend.search(encoded, k)
    width = min(k, len(documents))
    for system, (ranks, scores, _) in results.items():
        if len(ranks) != len(queries) or len(scores) != len(queries):
            raise ValueError("Invalid result dimensions")
        for row, values in zip(ranks, scores):
            if (row.ndim != 1 or values.shape != row.shape or len(row) > width
                    or (system not in ("bm25", "bge-m3-sparse") and len(row) != width)):
                raise ValueError("Invalid result dimensions")
            if (row.dtype.kind not in "ui" or (row.size and (row.min() < 0 or row.max() >= len(documents)))
                    or not np.isfinite(values).all() or len(set(row)) != len(row)):
                raise ValueError("Invalid scores, out-of-range or duplicate document indices")
    return results
