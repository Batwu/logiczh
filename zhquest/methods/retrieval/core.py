"""Label-free full-corpus retrieval. A backend can produce several independent heads."""
from typing import NamedTuple, Protocol

import numpy as np

from ..encoding import top_indices


class Ranking(NamedTuple):
    ranks: np.ndarray
    scores: np.ndarray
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
    for ranks, scores, _ in results.values():
        if ranks.shape != (len(queries), min(k, len(documents))) or scores.shape != ranks.shape:
            raise ValueError("Invalid result dimensions")
        if (ranks.dtype.kind not in "ui" or ranks.min() < 0 or ranks.max() >= len(documents)
                or not np.isfinite(scores).all() or any(len(set(row)) != len(row) for row in ranks)):
            raise ValueError("Invalid scores, out-of-range or duplicate document indices")
    return results
