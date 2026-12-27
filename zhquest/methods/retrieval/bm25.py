"""Full-text BM25 shared by offline experiments and the live search tool."""
from collections import Counter
import logging
import time

import numpy as np

from ..cache import cache_dir
from ..encoding import tokenize, top_indices
from .core import Ranking, retrieve


class BM25:
    def __init__(self, spec):
        self.spec = spec
        self.info = self.metadata(spec)

    @staticmethod
    def metadata(spec):
        return {"backend": "bm25", "device": "cpu", **spec, "positive_only": True}

    def terms(self, text):
        return Counter(tokenize(text, self.tokenizer, self.spec["hmm"]))

    def build_index(self, documents):
        import jieba
        from scipy.sparse import csr_matrix

        started = time.perf_counter()
        self.tokenizer = jieba.Tokenizer()
        self.tokenizer.tmp_dir = str(cache_dir())
        self.tokenizer.initialize()
        self.vocab = {}
        offsets, indices, counts, lengths = [0], [], [], []
        for i, text in enumerate(documents, 1):
            terms = self.terms(text)
            for term, frequency in terms.items():
                indices.append(self.vocab.setdefault(term, len(self.vocab)))
                counts.append(frequency)
            lengths.append(sum(terms.values()))
            offsets.append(len(indices))
            if i % 2000 == 0:
                logging.getLogger("experiment").info("BM25 indexed %s/%s documents", i, len(documents))
        lengths = np.asarray(lengths, dtype=np.float64)
        self.average_length = float(lengths.mean())
        n = len(documents)
        tf = csr_matrix((np.asarray(counts, dtype=np.float64), indices, offsets), shape=(n, len(self.vocab)))
        tf.sort_indices()
        df = np.bincount(tf.indices, minlength=len(self.vocab))
        idf = np.log1p((n - df + 0.5) / (df + 0.5))
        k1, b = self.spec["k1"], self.spec["b"]
        normalization = k1 * (1 - b + b * lengths / max(self.average_length, 1.0))
        denominators = tf.data + np.repeat(normalization, np.diff(tf.indptr))
        tf.data = idf[tf.indices] * tf.data * (k1 + 1) / denominators
        self.matrix = tf.astype(np.float32)
        self.index_seconds = time.perf_counter() - started

    def encode_queries(self, queries):
        from scipy.sparse import csc_matrix

        started = time.perf_counter()

        def vector(text):
            terms = [(self.vocab[t], count) for t, count in self.terms(text).items() if t in self.vocab]
            if not terms:
                return None
            return csc_matrix(([count for _, count in terms], ([idx for idx, _ in terms], [0] * len(terms))),
                              shape=(len(self.vocab), 1), dtype=np.float32)

        vectors = [vector(text) for text in queries]
        self.query_seconds = time.perf_counter() - started
        return vectors

    def search(self, encoded, k):
        started = time.perf_counter()
        ranks, scores = [], []
        for q in encoded:
            row = np.empty(0, dtype=np.float32) if q is None else (self.matrix @ q).toarray().ravel()
            # Keep corpus order for ties and return an empty ranking for no matches.
            matches = np.flatnonzero(row > 0)
            indices = matches[top_indices(row[matches], k)]
            ranks.append(indices)
            scores.append(row[indices])
        details = {
            "index_seconds": self.index_seconds, "search_seconds": self.query_seconds + (time.perf_counter() - started),
            "vocabulary_size": len(self.vocab), "average_document_tokens": self.average_length,
            "tokenizer": f"jieba default dictionary; HMM={self.spec['hmm']}; no stopword list or task dictionary",
            "idf": "log(1 + (N-df+0.5)/(df+0.5))", "query_tf": "linear",
            "document_input": "complete title + newline + text", "device": "cpu", "dtype": "float32",
            "positive_only": self.info["positive_only"],
        }
        return {"bm25": Ranking(ranks, scores, details)}


def bm25_rank(documents, query_texts, config, output=None):
    return retrieve(BM25(config["bm25"]), documents, query_texts, config["top_k"])["bm25"]
