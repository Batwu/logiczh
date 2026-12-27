"""Verified Base document and atomic-query vectors for annotated methods."""
import json

import numpy as np

from zhquest.io import atomic_json, digest
from .cache import (
    M3_SHARD_SIZE, dense_signature, directory_lock, embedding_dir, m3_signature, open_vectors,
)
from .config import ROOT
from .encoding import encode_texts, model_max_length
from .retrieval.core import document_text
from .resources import choose_device, load_dense, load_m3


def base_cache(system, config, corpus, lock):
    """Use the Base run only to identify the model, device and active M3 heads."""
    path = ROOT / config["output_dir"] / system / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"{system}: run Base retrieval first")
    result = json.loads(path.read_text())
    details = result["details"]
    spec = config["models"][system]
    if (result["system"] != system or details["max_length"] != model_max_length(config, spec)
            or any(details["model"][k] != lock[k] for k in ("model_id", "revision"))):
        raise ValueError(f"{system}: incompatible Base model")
    texts = [document_text(row) for row in corpus]
    if "m3_mode" in spec:
        if (details["mode"] != spec["m3_mode"] or details["mode"] not in details["joint_modes"]
                or details["encoding_version"] != config["encoding_version"]):
            raise ValueError(f"{system}: incompatible BGE-M3 encoding")
        signature = m3_signature(digest(texts), details, details["joint_modes"])
    else:
        signature = dense_signature(config, spec, lock["revision"], details["device"], details["dtype"],
                                    "documents", texts)
    if signature != details["document_cache_signature"]:
        raise ValueError(f"{system}: incompatible Base document vectors")
    return details, embedding_dir(spec.get("lock_key", system), signature)


def dense_documents(folder, details, spec, count):
    if spec.get("m3_mode") == "dense":
        docs = np.empty((count, 1024), dtype=np.float32)
        for start in range(0, count, M3_SHARD_SIZE):
            with np.load(folder / "shards" / f"{start:06d}.npz", allow_pickle=False) as saved:
                rows = docs[start:start + M3_SHARD_SIZE]
                dense = saved["dense"]
                if dense.shape != rows.shape or dense.dtype.name != details["dtype"]:
                    raise ValueError(f"{folder}: invalid dense vectors in shard {start}")
                rows[:] = dense
        tolerance = 8e-4
    else:
        docs, _ = open_vectors(folder, "documents", details["document_cache_signature"],
                               (count, spec["dimension"]), readonly=True)
        if docs is None:
            raise ValueError(f"{folder}: incomplete or incompatible document encoding")
        tolerance = 1e-4
    if not np.isfinite(docs).all() or not np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=tolerance, rtol=0):
        raise ValueError(f"{folder}: document vectors are not finite unit vectors")
    return docs


def atom_vectors(system, texts, path, config, details):
    """BoolDecomposed and ITLR share the same distinct, ordered atomic inputs."""
    spec = config["models"][system]
    signature = dense_signature(config, spec, details["model"]["revision"], details["device"],
                                details["dtype"], "atoms", texts)
    folder = embedding_dir(spec.get("lock_key", system), signature)
    with directory_lock(folder):
        shape = (len(texts), spec.get("dimension", 1024))
        vectors, _ = open_vectors(folder, "atoms", signature, shape, readonly=True)
        if vectors is not None:
            return vectors, "reused"
        return encode_atoms(texts, path, config, spec, details, folder, signature), "encoded"


def encode_atoms(texts, path, config, spec, details, folder, signature):
    import torch

    device = choose_device(details["device"])
    torch.set_num_threads(config["torch_threads"])
    if spec.get("m3_mode") == "dense":
        model = load_m3(path, device, details["dtype"])
        output = model.encode_queries(texts, batch_size=details["batch_size"], max_length=details["max_length"],
                                      return_dense=True, return_sparse=False, return_colbert_vecs=False)
        vectors = np.asarray(output["dense_vecs"], dtype=np.float32)
        if vectors.shape != (len(texts), 1024) or not np.isfinite(vectors).all():
            raise ValueError("Invalid BGE-M3 atom vectors")
        np.save(folder / "atoms.npy", vectors, allow_pickle=False)
        atomic_json(folder / "atoms.state.json", {"signature": signature, "completed": len(texts)})
        return vectors

    dtype = getattr(torch, details["dtype"].removeprefix("torch."))
    tokenizer, model = load_dense(path, spec, device, dtype)
    prompted = [spec["query_prefix"] + text for text in texts]
    vectors, _ = encode_texts(prompted, tokenizer, model, spec, config, device, folder, "atoms", signature)
    return vectors


def read_documents(folder, count, vocabulary_size):
    from scipy import sparse

    shards = []
    for start in range(0, count, M3_SHARD_SIZE):
        with np.load(folder / "shards" / f"{start:06d}.npz", allow_pickle=False) as values:
            rows = min(M3_SHARD_SIZE, count - start)
            shape = (rows, vocabulary_size)
            matrix = sparse.csr_matrix((values['sparse_values'], values['sparse_indices'],
                                        values['sparse_offsets']), shape=shape, dtype=np.float32)
            matrix.check_format(full_check=True)
            if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
                raise ValueError(f'Invalid sparse document weights at offset {start}')
            shards.append(matrix)
    return sparse.vstack(shards, format='csc', dtype=np.float64)
