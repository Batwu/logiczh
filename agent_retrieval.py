"""Live retrieval over the same ZhQuest corpus and settings as the Base runs."""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from zhquest.io import digest
from zhquest.methods.cache import cache_dir as project_cache, dense_signature, directory_lock, open_vectors
from zhquest.methods.encoding import (
    encode_texts, exact_dense_search, model_max_length, pool_embeddings, tokenize, top_indices,
)
from zhquest.methods.config import ROOT
from zhquest.methods.resources import choose_device, load_dense, precision, resolve_model


class BM25:
    def __init__(self, documents, spec):
        import jieba
        from scipy.sparse import csr_matrix

        self.tokenizer = jieba.Tokenizer()
        self.tokenizer.tmp_dir = str(project_cache())
        self.tokenizer.initialize()
        self.hmm = spec["hmm"]
        self.vocab = {}
        indptr, indices, counts, lengths = [0], [], [], []
        for text in documents:
            terms = Counter(tokenize(text, self.tokenizer, self.hmm))
            for term, frequency in terms.items():
                indices.append(self.vocab.setdefault(term, len(self.vocab)))
                counts.append(frequency)
            lengths.append(sum(terms.values()))
            indptr.append(len(indices))
        lengths = np.asarray(lengths, dtype=np.float64)
        self.matrix = csr_matrix(
            (np.asarray(counts, dtype=np.float64), indices, indptr),
            shape=(len(documents), len(self.vocab)),
        )
        self.matrix.sort_indices()
        df = np.bincount(self.matrix.indices, minlength=len(self.vocab))
        idf = np.log1p((len(documents) - df + 0.5) / (df + 0.5))
        k1, b = spec["k1"], spec["b"]
        normalization = k1 * (1 - b + b * lengths / max(float(lengths.mean()), 1.0))
        frequency = self.matrix.data
        self.matrix.data = (
            idf[self.matrix.indices] * frequency * (k1 + 1)
            / (frequency + np.repeat(normalization, np.diff(self.matrix.indptr)))
        )
        self.matrix = self.matrix.astype(np.float32)
        self.info = self.metadata(spec)

    @staticmethod
    def metadata(spec):
        return {"backend": "bm25", "device": "cpu", **spec}

    def rank(self, queries, k):
        from scipy.sparse import csc_matrix

        rows = []
        for query in queries:
            counts = Counter(tokenize(query, self.tokenizer, self.hmm))
            terms = [(self.vocab[t], count) for t, count in counts.items() if t in self.vocab]
            query_vector = csc_matrix(
                ([count for _, count in terms], ([index for index, _ in terms], [0] * len(terms))),
                shape=(len(self.vocab), 1), dtype=np.float32,
            )
            scores = (self.matrix @ query_vector).toarray().ravel()
            ranks = top_indices(scores, k)
            rows.append((ranks, scores[ranks]))
        return rows


class DenseRetriever:
    def __init__(self, system, documents, canonical, config, device, cache_dir, offline):
        import torch
        device = choose_device(device)

        spec = config["models"][system]
        model_path, lock = resolve_model(system, spec, offline)
        self.device = device
        self.prefix = spec["query_prefix"]
        self.max_length = model_max_length(config, spec)
        self.pooling = spec["pooling"]
        dtype = precision(device)
        torch.set_num_threads(config["torch_threads"])
        self.tokenizer, self.model = load_dense(model_path, spec, device, dtype)
        signature = dense_signature(config, lock["revision"], device, dtype, digest(documents), digest(canonical))
        base_dir = ROOT / config["output_dir"] / system / "embeddings"
        self.documents, _ = open_vectors(base_dir, "documents", signature,
                                         (len(documents), spec["dimension"]), readonly=True)
        if self.documents is None:
            folder = cache_dir / system / signature
            with directory_lock(folder):
                self.documents, _ = encode_texts(
                    documents, self.tokenizer, self.model, spec, config, device,
                    folder, "documents", signature,
                )
        self.info = {
            "backend": system, "model": lock, "device": device, "dtype": str(dtype),
            "query_prefix": self.prefix, "max_length": self.max_length,
            "pooling": self.pooling, "document_vector_signature": signature,
        }

    def rank(self, queries, k):
        import torch
        import torch.nn.functional as F

        batch = self.tokenizer(
            [self.prefix + query for query in queries], padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            hidden = self.model(**batch, return_dict=True).last_hidden_state
            pooled = pool_embeddings(hidden, batch["attention_mask"], self.pooling)
            vectors = F.normalize(pooled.float(), p=2, dim=1).cpu().numpy()
        ranks, scores = exact_dense_search(self.documents, vectors, k)
        return list(zip(ranks, scores))


class ZhQuestRetriever:
    """Return the official /retrieve response shape without an HTTP round trip."""
    def __init__(self, corpus, canonical, system, config, device, cache_dir, offline):
        self.corpus = [
            {"id": row["id"], "contents": row["title"] + "\n" + row["text"]} for row in corpus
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
