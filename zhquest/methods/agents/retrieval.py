"""Live retrieval over the same ZhQuest corpus and settings as the Base runs."""
from __future__ import annotations

import time

from zhquest.methods.retrieval.bm25 import BM25 as BM25Index
from zhquest.methods.retrieval.core import document_text


class BM25(BM25Index):
    """Preserve the live-tool interface on the same sparse index as Base."""
    def __init__(self, documents, spec):
        super().__init__(spec)
        self.build_index(documents)

    def rank(self, queries, k):
        result = self.search(self.encode_queries(queries), k)["bm25"]
        return list(zip(result.ranks, result.scores))


class ZhQuestRetriever:
    """Return the official /retrieve response shape without an HTTP round trip."""
    def __init__(self, corpus, spec):
        self.corpus = [
            {"id": row["id"], "contents": document_text(row)} for row in corpus
        ]
        documents = [row["contents"] for row in self.corpus]
        start = time.perf_counter()
        self.backend = BM25(documents, spec)
        self.info = self.backend.info
        self.setup_seconds = time.perf_counter() - start

    def retrieve(self, queries, topk=3):
        return {
            "result": [
                [{"document": self.corpus[int(i)], "score": float(s)} for i, s in zip(ranks, scores)]
                for ranks, scores in self.backend.rank(queries, topk)
            ],
        }
