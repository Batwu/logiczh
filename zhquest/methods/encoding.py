"""Text preprocessing, resumable encoding and exact scoring shared across method families."""
import json
import logging
import re
import time

import numpy as np

from zhquest.io import atomic_json
from .cache import directory_lock, open_vectors, save_progress
from .resources import empty_device_cache

LOG = logging.getLogger("experiment")


def top_indices(scores, k):
    """Scores descending, then corpus index ascending; corpus is sorted by QID."""
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite retrieval score")
    return np.lexsort((np.arange(len(scores)), -scores))[:k]


def tokenize(text, tokenizer, hmm):
    return [t for t in tokenizer.cut(text, HMM=hmm) if re.search(r"[^\W_]", t)]


def pool_embeddings(hidden, attention_mask, pooling):
    import torch
    if pooling == "cls":
        return hidden[:, 0]
    if pooling == "mean":
        mask = attention_mask.bool().unsqueeze(-1)
        return hidden.float().masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    # Correct for both left and right padding, including mixed sequence lengths.
    positions = torch.arange(attention_mask.shape[1], device=hidden.device).expand_as(attention_mask)
    last = positions.masked_fill(attention_mask == 0, -1).max(dim=1).values
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]


def model_max_length(config, spec):
    return spec.get("max_length", config["max_length"])


def tokenize_texts(texts, tokenizer, max_length):
    # Obtain exact pre-truncation lengths, preserving full query syntax in this corpus.
    all_ids, lengths = [], []
    for start in range(0, len(texts), 256):
        batch_texts = texts[start:start + 256]
        # The fast tokenizer's backend may add specials (Qwen EOS) that its Python
        # build_inputs_with_special_tokens method does not add. Use the canonical
        # tokenizer entry point for both length accounting and actual model input.
        full = tokenizer(batch_texts, add_special_tokens=True, truncation=False)["input_ids"]
        lengths.extend(map(len, full))
        if any(len(ids) > max_length for ids in full):
            encoded = tokenizer(batch_texts, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
        else:
            encoded = full
        all_ids.extend(encoded)
    return all_ids, {
        "count": len(texts), "truncated_count": sum(x > max_length for x in lengths),
        "truncated_fraction": sum(x > max_length for x in lengths) / max(1, len(lengths)),
        "original_token_length_median": float(np.median(lengths)),
        "original_token_length_p95": float(np.percentile(lengths, 95)),
        "original_token_length_max": max(lengths, default=0),
        "kept_token_count": sum(map(len, all_ids)),
    }


def encode_texts(texts, tokenizer, model, spec, config, device, folder, kind, signature, benchmark_size=0):
    with directory_lock(folder, f".{kind}.lock"):
        stats_path = folder / f"{kind}.encoding.json"
        if not benchmark_size and stats_path.is_file():
            vectors, _ = open_vectors(folder, kind, signature, (len(texts), spec["dimension"]), readonly=True)
            if vectors is not None:
                return vectors, {**json.loads(stats_path.read_text()), "reused": True}
        return _encode_texts(texts, tokenizer, model, spec, config, device, folder, kind, signature, benchmark_size)


def _encode_texts(texts, tokenizer, model, spec, config, device, folder, kind, signature, benchmark_size):
    import torch
    import torch.nn.functional as F

    started = time.perf_counter()
    ids, stats = tokenize_texts(texts, tokenizer, model_max_length(config, spec))
    tokenization_seconds = time.perf_counter() - started
    dimension = spec["dimension"]
    batch_size = spec["batch_size"]
    stats["initial_batch_size"] = batch_size
    # Sorting by length reduces padding; stable global order also supports resuming.
    order = sorted(range(len(ids)), key=lambda i: (len(ids[i]), i))
    if benchmark_size:
        # Evenly sample the length-sorted distribution, rather than just the shortest docs.
        order = [order[i] for i in np.linspace(0, len(order) - 1, min(benchmark_size, len(order)), dtype=int)]
        vectors = np.empty((len(texts), dimension), dtype=np.float32)
        completed, previous_seconds = 0, 0
    else:
        vectors, state = open_vectors(folder, kind, signature, (len(texts), dimension))
        completed = state["completed"]
        previous_seconds = state.get("encoding_seconds", 0.0)
    done_start = completed
    encode_started = time.perf_counter()
    last_log = encode_started
    LOG.info("%s encoding: resume at %s/%s, batch=%s, device=%s", kind, completed, len(order), batch_size, device)
    while completed < len(order):
        indices = order[completed:completed + batch_size]
        batch = tokenizer.pad({"input_ids": [ids[i] for i in indices]}, padding=True, return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items()}
        try:
            with torch.inference_mode():
                result = model(**batch, return_dict=True).last_hidden_state
                pooled = pool_embeddings(result, batch["attention_mask"], spec["pooling"])
                encoded = F.normalize(pooled.float(), p=2, dim=1).cpu().numpy()
            norms = np.linalg.norm(encoded, axis=1)
            if not np.isfinite(encoded).all() or not np.allclose(norms, 1.0, atol=1e-4):
                raise ValueError("Invalid or non-unit embeddings")
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            empty_device_cache(device)
            LOG.warning("Memory pressure: reducing encoding batch size to %s", batch_size)
            continue
        vectors[indices] = encoded
        completed += len(indices)
        del result, pooled, batch, encoded
        if not benchmark_size:
            save_progress(folder, kind, vectors, state, completed,
                          previous_seconds + time.perf_counter() - encode_started)
        current = time.perf_counter()
        if current - last_log > 20 or completed == len(order):
            rate = (completed - done_start) / max(current - encode_started, 1e-6)
            LOG.info("%s %s/%s (%.2f docs/s, ETA %.1f min)", kind, completed, len(order), rate, (len(order) - completed) / max(rate, 1e-9) / 60)
            last_log = current
    stats.update(tokenization_seconds=tokenization_seconds, encoding_seconds=previous_seconds + time.perf_counter() - encode_started, final_batch_size=batch_size)
    if benchmark_size:
        stats.update(benchmark_documents=len(order), benchmark_seconds=time.perf_counter() - encode_started)
    else:
        atomic_json(folder / f"{kind}.encoding.json", stats)
    return vectors, stats


def exact_dense_search(documents, queries, top_k, block_size=64):
    """Compatibility import for callers of the first-stage encoding module."""
    from .retrieval.dense import exact_dense_search as search
    return search(documents, queries, top_k, block_size)
