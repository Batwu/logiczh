"""Exact full-corpus search with BGE-M3's official inference heads."""
from dataclasses import dataclass
import json
import logging
import time

import numpy as np

from zhquest.io import atomic_json, digest
from ..cache import M3_SHARD_SIZE, m3_signatures
from .core import Ranking, rank_rows, retrieve
from ..resources import choose_device, load_m3, resolve_model


def sparse_matrix(rows, vocabulary_size):
    from scipy.sparse import csr_matrix

    weights, indices, offsets = [], [], [0]
    for row in rows:
        weights.extend(row.values())
        indices.extend(int(token) for token in row)
        offsets.append(len(weights))
    return csr_matrix((weights, indices, offsets), shape=(len(rows), vocabulary_size), dtype=np.float32)


def padded_vectors(vectors, device):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    lengths = [len(row) for row in vectors]
    if not lengths or min(lengths) == 0:
        raise ValueError("Empty ColBERT token sequence")
    padded = pad_sequence([torch.from_numpy(row) for row in vectors], batch_first=True)
    return padded.to(device=device, dtype=torch.float32), torch.tensor(lengths, device=device)


def colbert_scores(query_batch, document_batch):
    import torch

    q, q_lengths = query_batch
    d, d_lengths = document_batch
    scores = (q.flatten(0, 1) @ d.flatten(0, 1).T).reshape(q.size(0), q.size(1), d.size(0), d.size(1))
    d_mask = torch.arange(d.size(1), device=d.device) < d_lengths[:, None]
    maxima = scores.masked_fill(~d_mask[None, None, :, :], -torch.inf).amax(dim=-1)
    q_mask = torch.arange(q.size(1), device=q.device) < q_lengths[:, None]
    return maxima.masked_fill(~q_mask[:, :, None], 0).sum(dim=1) / q_lengths[:, None]


def _colbert_blocks(vectors, max_items, token_budget):
    """Limit padded token vectors per scoring block. Keep a single long item intact."""
    order = sorted(range(len(vectors)), key=lambda i: len(vectors[i]))
    start = 0
    while start < len(order):
        end = min(start + max_items, len(order))
        while end > start + 1 and (end - start) * len(vectors[order[end - 1]]) > token_budget:
            end -= 1
        yield order[start:end]
        start = end


def colbert_shard(query_blocks, vectors, device, output, block_size, token_budget):
    import torch

    for indices in _colbert_blocks(vectors, block_size, token_budget):
        block = padded_vectors([vectors[i] for i in indices], device)
        scores = torch.empty((output.shape[0], len(indices)), dtype=torch.float32, device=device)
        for ids, query_batch in query_blocks:
            scores[ids] = colbert_scores(query_batch, block)
        output[:, indices] = scores.cpu().numpy()


def open_score_checkpoint(folder, signature, modes, shape, shard_size):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "state.json"
    existing = path.is_file()
    state = json.loads(path.read_text()) if existing else {
        "signature": signature, "next_document": 0, "encoding_seconds": 0.0, "scoring_seconds": 0.0,
        "reference_checks": 0, "query_encoding_seconds": 0.0,
        "scoring_by_mode": dict.fromkeys(modes, 0.0), "cached_document_shards": 0,
    }
    offset = state["next_document"]
    if (state["signature"] != signature or not 0 <= offset <= shape[1]
            or (offset != shape[1] and offset % shard_size)):
        raise ValueError(f"Incompatible BGE-M3 checkpoint: {path}")
    matrices = {
        mode: (np.lib.format.open_memmap(folder / f"{mode}.npy", mode="r+") if existing else
               np.lib.format.open_memmap(folder / f"{mode}.npy", mode="w+", dtype=np.float32, shape=shape))
        for mode in modes
    }
    if any(matrix.shape != shape or matrix.dtype != np.float32 for matrix in matrices.values()):
        raise ValueError(f"Invalid BGE-M3 score matrix in {folder}")
    if not existing:
        atomic_json(path, state)
    return path, state, matrices


def document_representations(path, model, texts, options, vocabulary_size):
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            result = {}
            if options["return_dense"]:
                result["dense_vecs"] = saved["dense"]
            if options["return_sparse"]:
                offsets, indices, values = (saved[k] for k in ("sparse_offsets", "sparse_indices", "sparse_values"))
                result["lexical_weights"] = [
                    dict(zip(map(str, indices[a:b]), values[a:b])) for a, b in zip(offsets, offsets[1:])
                ]
            if options["return_colbert_vecs"]:
                rows, offsets = saved["colbert"], saved["colbert_offsets"]
                result["colbert_vecs"] = [rows[a:b] for a, b in zip(offsets, offsets[1:])]
        if any(len(rows) != len(texts) for rows in result.values()):
            raise ValueError(f"Mismatched BGE-M3 document shard: {path}")
        return result, True
    result = model.encode_corpus(texts, **options)
    arrays = {}
    if options["return_dense"]:
        arrays["dense"] = result["dense_vecs"]
    if options["return_sparse"]:
        sparse = sparse_matrix(result["lexical_weights"], vocabulary_size)
        arrays.update(sparse_offsets=sparse.indptr, sparse_indices=sparse.indices, sparse_values=sparse.data)
    if options["return_colbert_vecs"]:
        rows = result["colbert_vecs"]
        arrays.update(colbert=np.concatenate(rows), colbert_offsets=np.cumsum([0, *map(len, rows)]))
    temp = path.with_suffix(".partial")
    with temp.open("wb") as file:
        np.savez(file, **arrays)
    temp.replace(path)
    return result, False


@dataclass
class EncodedQueries:
    raw: dict
    dense: np.ndarray | None
    sparse: object
    blocks: list


class M3Retriever:
    """Build a lazy document-shard index and score all requested heads in one pass."""
    def __init__(self, systems, config, requested_device, offline, runtime_batch_size=None, *,
                 checkpoint=None, document_cache=None, stop_after_shards=None, check_reference=False):
        import torch
        from importlib.metadata import version

        system = systems[0]
        spec = config["models"][system]
        path, lock = resolve_model(system, spec, offline)
        modes = {config["models"][name]["m3_mode"]: name for name in systems}
        for name in systems:
            other = config["models"][name]
            if any(other[key] != spec[key] for key in ("model_id", "lock_key", "max_length", "batch_size")):
                raise ValueError("Joint BGE-M3 retrieval requires the same model and input settings")
        device = choose_device(requested_device)
        torch.set_num_threads(config["torch_threads"])
        batch_size = runtime_batch_size or spec["batch_size"]
        length = spec["max_length"]
        dtype = "float32" if device == "cpu" else "float16"
        model = load_m3(path, device, dtype)
        options = dict(batch_size=batch_size, max_length=length, return_dense="dense" in modes,
                       return_sparse="sparse" in modes, return_colbert_vecs="colbert" in modes)
        details = {"model": lock, "max_length": length, "device": device, "batch_size": batch_size,
                   "search": "exact full-corpus scoring", "dtype": dtype, "FlagEmbedding": version("FlagEmbedding")}
        self.model, self.modes, self.options = model, modes, options
        self.colbert = config["models"][modes["colbert"]] if "colbert" in modes else None
        self.details = details
        self.checkpoint, self.cache_root = checkpoint, document_cache
        self.stop_after_shards, self.check_reference = stop_after_shards, check_reference

    def benchmark(self, documents, benchmark_size):
        model, options, details = self.model, self.options, self.details
        system = next(iter(self.modes.values()))
        started = time.perf_counter()
        order = sorted(range(len(documents)), key=lambda i: len(documents[i]))
        sample = [documents[order[i]] for i in np.linspace(0, len(order) - 1, min(benchmark_size, len(order)), dtype=int)]
        model.encode_corpus(sample, **options)
        return {system: (None, None, {**details, "benchmark_documents": len(sample),
                                     "benchmark_seconds": time.perf_counter() - started})}

    def build_index(self, documents):
        if self.checkpoint is None or self.cache_root is None:
            raise ValueError("BGE-M3 full-corpus scoring requires checkpoint and document-cache directories")
        self.documents = documents
        self.documents_hash = digest(documents)

    def encode_queries(self, queries):
        import torch

        model, modes, options = self.model, self.modes, self.options
        device = self.details["device"]
        self.query_count = len(queries)
        shape = (len(queries), len(self.documents))
        # Only resume a previous implementation if its exact query and document keys match.
        path = self.checkpoint / "state.json"
        saved = json.loads(path.read_text())["signature"] if path.is_file() else None
        query_hash = digest(queries)
        keys = list(m3_signatures(self.documents_hash, self.details, modes))
        if saved is None:
            # A fresh query run can reuse compatible document shards without a score checkpoint.
            keys = [next((key for key in keys if (self.cache_root / key / "000000.npz").is_file()), keys[0])]
        for key in keys:
            signature = digest({"document_signature": key, "queries": query_hash,
                                "check_reference": self.check_reference})
            if saved is None or saved == signature:
                break
        else:
            raise ValueError(f"Incompatible BGE-M3 checkpoint: {path}")
        self.document_signature = key
        self.document_cache = self.cache_root / key
        self.document_cache.mkdir(parents=True, exist_ok=True)
        self.state_path, state, self.matrices = open_score_checkpoint(
            self.checkpoint, signature, modes, shape, M3_SHARD_SIZE)
        self.state = state
        if state["next_document"] == len(self.documents):
            return None
        started = time.perf_counter()
        representations = model.encode_queries(queries, **options)
        vocabulary_size = len(model.tokenizer)
        q_sparse = sparse_matrix(representations["lexical_weights"], vocabulary_size) if "sparse" in modes else None
        q_dense = np.asarray(representations["dense_vecs"], dtype=np.float32) if "dense" in modes else None
        query_blocks = []
        if "colbert" in modes:
            raw = representations["colbert_vecs"]
            for ids in _colbert_blocks(raw, self.colbert["colbert_query_batch_size"],
                                       self.colbert["colbert_query_token_budget"]):
                query_blocks.append((torch.as_tensor(ids, device=device), padded_vectors([raw[i] for i in ids], device)))
        state["query_encoding_seconds"] += time.perf_counter() - started
        return EncodedQueries(representations, q_dense, q_sparse, query_blocks)

    def _score_shards(self, encoded):
        import torch

        documents, matrices, state = self.documents, self.matrices, self.state
        resume_at = state["next_document"]
        vocabulary_size = len(self.model.tokenizer)
        logger = logging.getLogger("experiment")
        with torch.inference_mode():
            for shard, start in enumerate(range(resume_at, len(documents), M3_SHARD_SIZE)):
                end = min(start + M3_SHARD_SIZE, len(documents))
                started = time.perf_counter()
                docs, reused = document_representations(
                    self.document_cache / f"{start:06d}.npz", self.model, documents[start:end],
                    self.options, vocabulary_size,
                )
                state["cached_document_shards"] += reused
                state["encoding_seconds"] += time.perf_counter() - started
                started = time.perf_counter()
                if encoded.dense is not None:
                    mode_started = time.perf_counter()
                    matrices["dense"][:, start:end] = encoded.dense @ np.asarray(docs["dense_vecs"], dtype=np.float32).T
                    state["scoring_by_mode"]["dense"] += time.perf_counter() - mode_started
                if encoded.sparse is not None:
                    mode_started = time.perf_counter()
                    matrices["sparse"][:, start:end] = (encoded.sparse @ sparse_matrix(
                        docs["lexical_weights"], vocabulary_size).T).toarray()
                    state["scoring_by_mode"]["sparse"] += time.perf_counter() - mode_started
                if encoded.blocks:
                    mode_started = time.perf_counter()
                    colbert_shard(encoded.blocks, docs["colbert_vecs"], self.details["device"],
                                  matrices["colbert"][:, start:end],
                                  self.colbert["colbert_document_batch_size"],
                                  self.colbert["colbert_document_token_budget"])
                    state["scoring_by_mode"]["colbert"] += time.perf_counter() - mode_started
                state["scoring_seconds"] += time.perf_counter() - started
                if self.check_reference and (start == 0 or end == len(documents)):
                    for i in range(min(4, self.query_count)):
                        j = (i * 31) % (end - start)
                        for mode, matrix in matrices.items():
                            expected = reference_score(self.model, mode, encoded.raw, docs, i, j)
                            np.testing.assert_allclose(matrix[i, start + j], expected, atol=3e-5, rtol=3e-5)
                            state["reference_checks"] += 1
                for matrix in matrices.values():
                    matrix.flush()
                state["next_document"] = end
                atomic_json(self.state_path, state)
                if shard % 5 == 0 or end == len(documents):
                    logger.info("BGE-M3: %d/%d documents, encoding %.1fs, scoring %.1fs",
                                end, len(documents), state["encoding_seconds"], state["scoring_seconds"])
                if self.stop_after_shards is not None and shard + 1 >= self.stop_after_shards and end < len(documents):
                    return False
        return True

    def search(self, encoded, k):
        state, matrices, modes = self.state, self.matrices, self.modes
        resume_at = state["next_document"]
        details, document_signature, documents = self.details, self.document_signature, self.documents
        logging.getLogger("experiment").info("BGE-M3 %s: resuming at document %d/%d",
                                             ", ".join(modes), resume_at, len(documents))
        if encoded is not None and not self._score_shards(encoded):
            return {}
        results = {}
        for mode, matrix in matrices.items():
            started = time.perf_counter()
            ranks, scores = rank_rows(matrix, *matrix.shape, k)
            if mode == "sparse":
                # Scores are descending. Trim only the returned lists, never the cached matrices.
                lengths = np.count_nonzero(scores > 0, axis=1)
                ranks = [row[:n] for row, n in zip(ranks, lengths)]
                scores = [row[:n] for row, n in zip(scores, lengths)]
            results[modes[mode]] = Ranking(ranks, scores, {
                **({"positive_only": True} if mode == "sparse" else {}),
                **details, "mode": mode, "joint_modes": sorted(modes), "document_encoding_seconds": state["encoding_seconds"],
                "query_encoding_seconds": state["query_encoding_seconds"], "search_seconds": state["scoring_by_mode"][mode],
                "top_k_seconds": time.perf_counter() - started, "reference_checks": state["reference_checks"],
                "resumed_at_document": resume_at, "document_count": len(documents), "query_count": matrix.shape[0],
                "cached_document_shards": state["cached_document_shards"], "document_cache_signature": document_signature,
            })
        return results


def m3_rank_many(documents, queries, systems, config, requested_device, offline, benchmark_size=0,
                 *, runtime_batch_size=None, checkpoint=None, document_cache=None, stop_after_shards=None,
                 check_reference=False):
    backend = M3Retriever(systems, config, requested_device, offline, runtime_batch_size,
                          checkpoint=checkpoint, document_cache=document_cache,
                          stop_after_shards=stop_after_shards, check_reference=check_reference)
    if benchmark_size:
        return backend.benchmark(documents, benchmark_size)
    return retrieve(backend, documents, queries, config["top_k"])


def reference_score(model, mode, queries, documents, i, j):
    if mode == "dense":
        return float(np.dot(queries["dense_vecs"][i].astype(np.float32), documents["dense_vecs"][j].astype(np.float32)))
    if mode == "sparse":
        # Match the FP32 sparse matrix calculation even when the encoder returns FP16.
        query = {k: np.float32(v) for k, v in queries["lexical_weights"][i].items()}
        document = {k: np.float32(v) for k, v in documents["lexical_weights"][j].items()}
        return model.compute_lexical_matching_score(query, document)
    return float(model.colbert_score(queries["colbert_vecs"][i].astype(np.float32),
                                    documents["colbert_vecs"][j].astype(np.float32)))
