"""Live retrieval over the same ZhQuest corpus and settings as the Base runs."""
from __future__ import annotations

import time

from zhquest.methods.cache import directory_lock, open_vectors
from zhquest.methods.config import ROOT
from zhquest.methods.retrieval.bm25 import BM25 as BM25Index
from zhquest.methods.retrieval.core import document_text
from zhquest.methods.retrieval.dense import load_retriever


class BM25(BM25Index):
    """Preserve the live-tool interface on the same sparse index as Base."""
    def __init__(self, documents, spec):
        super().__init__(spec)
        self.build_index(documents)

    def rank(self, queries, k):
        result = self.search(self.encode_queries(queries), k)["bm25"]
        return list(zip(result.ranks, result.scores))


class DenseRetriever:
    def __init__(self, system, documents, canonical, config, device, cache_dir, offline):
        self.index = index = load_retriever(system, config, documents, canonical,
                                            ROOT / config["output_dir"], device, offline)
        shape = (len(documents), index.spec["dimension"])
        index.documents, _ = open_vectors(index.folder, "documents", index.signature, shape, readonly=True)
        if index.documents is None:
            index.folder = cache_dir / system / index.signature
            with directory_lock(index.folder):
                index.build_index(documents)
        self.info = {key: index.details[key] for key in
                     ("model", "device", "dtype", "query_prefix", "max_length", "pooling")}
        self.info.update(backend=system, document_vector_signature=index.signature)

    def rank(self, queries, k):
        result = self.index.search(self.index.encode_live(queries), k)[self.index.system]
        return list(zip(result.ranks, result.scores))


class ZhQuestRetriever:
    """Return the official /retrieve response shape without an HTTP round trip."""
    def __init__(self, corpus, canonical, system, config, device, cache_dir, offline):
        self.corpus = [
            {"id": row["id"], "contents": document_text(row)} for row in corpus
        ]
        documents = [row["contents"] for row in self.corpus]
        start = time.perf_counter()
        if system == "bm25":
            self.backend = BM25(documents, config["bm25"])
        else:
            self.backend = DenseRetriever(system, documents, canonical, config, device, cache_dir, offline)
        self.info = self.backend.info
        self.setup_seconds = time.perf_counter() - start

    def retrieve(self, queries, topk=3):
        return {
            "result": [
                [{"document": self.corpus[int(i)], "score": float(s)} for i, s in zip(ranks, scores)]
                for ranks, scores in self.backend.rank(queries, topk)
            ],
        }
