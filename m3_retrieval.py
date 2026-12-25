"""Exact full-corpus search with BGE-M3's official inference heads."""
import json
import logging
import time
from pathlib import Path

import numpy as np

from run_experiment import atomic_json, choose_device, digest, file_sha, resolve_model, top_indices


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


def colbert_block(query_vectors, document_vectors, device):
    return colbert_scores(padded_vectors(query_vectors, device), padded_vectors(document_vectors, device)).cpu().numpy()


def colbert_shard(query_blocks, vectors, device, output, block_size=32):
    import torch

    # Group similar lengths on the NPU so one long document doesn't pad the
    # whole shard to 8191 tokens. Scatter scores back to original corpus IDs.
    order = list(range(len(vectors)))
    if device == "npu":
        order.sort(key=lambda i: len(vectors[i]))
    start = 0
    while start < len(order):
        end = min(start + block_size, len(order))
        if device == "npu":
            while end > start + 1 and (end - start) * len(vectors[order[end - 1]]) > 65536:
                end -= 1
        indices = order[start:end]
        block = padded_vectors([vectors[i] for i in indices], device)
        scores = torch.empty((output.shape[0], len(indices)), dtype=torch.float32, device=device)
        for ids, query_batch in query_blocks:
            scores[ids] = colbert_scores(query_batch, block)
        output[:, indices] = scores.cpu().numpy()
        start = end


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


def m3_rank_many(documents, queries, systems, config, requested_device, offline, benchmark_size=0,
                 *, runtime_batch_size=None, checkpoint=None, document_cache=None, stop_after_shards=None,
                 check_reference=False):
    import torch
    from FlagEmbedding import BGEM3FlagModel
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
    model = BGEM3FlagModel(path, devices=[device], use_fp16=dtype == "float16")
    options = dict(batch_size=batch_size, max_length=length, return_dense="dense" in modes,
                   return_sparse="sparse" in modes, return_colbert_vecs="colbert" in modes)
    details = {"model": lock, "max_length": length, "device": device, "batch_size": batch_size,
               "search": "exact full-corpus scoring", "dtype": dtype, "FlagEmbedding": version("FlagEmbedding")}
    if benchmark_size:
        started = time.perf_counter()
        order = sorted(range(len(documents)), key=lambda i: len(documents[i]))
        sample = [documents[order[i]] for i in np.linspace(0, len(order) - 1, min(benchmark_size, len(order)), dtype=int)]
        model.encode_corpus(sample, **options)
        return {system: (None, None, {**details, "benchmark_documents": len(sample),
                                     "benchmark_seconds": time.perf_counter() - started})}
    if checkpoint is None or document_cache is None:
        raise ValueError("BGE-M3 full-corpus scoring requires checkpoint and document-cache directories")
    shard_size, document_block = 128, 32
    shape = (len(queries), len(documents))
    document_signature = digest({"documents": digest(documents), "details": details, "modes": sorted(modes),
                                 "code": file_sha(Path(__file__)), "torch": torch.__version__,
                                 "transformers": version("transformers"), "shard_size": shard_size})
    signature = digest({"document_signature": document_signature, "queries": digest(queries),
                        "check_reference": check_reference})
    document_cache = document_cache / document_signature
    document_cache.mkdir(parents=True, exist_ok=True)
    state_path, state, matrices = open_score_checkpoint(checkpoint, signature, modes, shape, shard_size)
    resume_at = state["next_document"]
    logger = logging.getLogger("experiment")
    logger.info("BGE-M3 %s: resuming at document %d/%d", ", ".join(modes), resume_at, len(documents))
    if resume_at < len(documents):
        started = time.perf_counter()
        representations = model.encode_queries(queries, **options)
        vocabulary_size = len(model.tokenizer)
        q_sparse = sparse_matrix(representations["lexical_weights"], vocabulary_size) if "sparse" in modes else None
        q_dense = np.asarray(representations["dense_vecs"], dtype=np.float32) if "dense" in modes else None
        query_blocks = []
        if "colbert" in modes:
            raw = representations["colbert_vecs"]
            order = np.argsort([len(row) for row in raw], kind="stable")
            start = 0
            while start < len(raw):
                end = min(start + 64, len(raw))
                while (end - start) * len(raw[order[end - 1]]) > 1536:
                    end -= 1
                ids = order[start:end]
                query_blocks.append((torch.as_tensor(ids, device=device), padded_vectors([raw[i] for i in ids], device)))
                start = end
        state["query_encoding_seconds"] += time.perf_counter() - started
        with torch.inference_mode():
            for shard, start in enumerate(range(resume_at, len(documents), shard_size)):
                end = min(start + shard_size, len(documents))
                started = time.perf_counter()
                docs, reused = document_representations(document_cache / f"{start:06d}.npz", model,
                                                        documents[start:end], options, vocabulary_size)
                state["cached_document_shards"] += reused
                state["encoding_seconds"] += time.perf_counter() - started
                started = time.perf_counter()
                if q_dense is not None:
                    mode_started = time.perf_counter()
                    matrices["dense"][:, start:end] = q_dense @ np.asarray(docs["dense_vecs"], dtype=np.float32).T
                    state["scoring_by_mode"]["dense"] += time.perf_counter() - mode_started
                if q_sparse is not None:
                    mode_started = time.perf_counter()
                    matrices["sparse"][:, start:end] = (q_sparse @ sparse_matrix(
                        docs["lexical_weights"], vocabulary_size).T).toarray()
                    state["scoring_by_mode"]["sparse"] += time.perf_counter() - mode_started
                if query_blocks:
                    mode_started = time.perf_counter()
                    colbert_shard(query_blocks, docs["colbert_vecs"], device,
                                  matrices["colbert"][:, start:end], document_block)
                    state["scoring_by_mode"]["colbert"] += time.perf_counter() - mode_started
                state["scoring_seconds"] += time.perf_counter() - started
                if check_reference and (start == 0 or end == len(documents)):
                    for i in range(min(4, len(queries))):
                        j = (i * 31) % (end - start)
                        for mode, matrix in matrices.items():
                            expected = reference_score(model, mode, representations, docs, i, j)
                            np.testing.assert_allclose(matrix[i, start + j], expected, atol=3e-5, rtol=3e-5)
                            state["reference_checks"] += 1
                for matrix in matrices.values():
                    matrix.flush()
                state["next_document"] = end
                atomic_json(state_path, state)
                if shard % 5 == 0 or end == len(documents):
                    logger.info("BGE-M3: %d/%d documents, encoding %.1fs, scoring %.1fs",
                                end, len(documents), state["encoding_seconds"], state["scoring_seconds"])
                if stop_after_shards is not None and shard + 1 >= stop_after_shards and end < len(documents):
                    return {}
    k = min(config["top_k"], len(documents))
    results = {}
    for mode, matrix in matrices.items():
        started = time.perf_counter()
        ranks = np.stack([top_indices(row, k) for row in matrix]).astype(np.int32)
        results[modes[mode]] = (ranks, np.take_along_axis(matrix, ranks, axis=1), {
            **details, "mode": mode, "joint_modes": sorted(modes), "document_encoding_seconds": state["encoding_seconds"],
            "query_encoding_seconds": state["query_encoding_seconds"], "search_seconds": state["scoring_by_mode"][mode],
            "top_k_seconds": time.perf_counter() - started, "reference_checks": state["reference_checks"],
            "resumed_at_document": resume_at, "document_count": len(documents), "query_count": len(queries),
            "cached_document_shards": state["cached_document_shards"], "document_cache_signature": document_signature,
        })
    return results


def reference_score(model, mode, queries, documents, i, j):
    if mode == "dense":
        return float(np.dot(queries["dense_vecs"][i].astype(np.float32), documents["dense_vecs"][j].astype(np.float32)))
    if mode == "sparse":
        return model.compute_lexical_matching_score(queries["lexical_weights"][i], documents["lexical_weights"][j])
    return float(model.colbert_score(queries["colbert_vecs"][i].astype(np.float32),
                                    documents["colbert_vecs"][j].astype(np.float32)))
