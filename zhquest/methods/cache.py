"""Shared encoding caches and resumable vector files."""
from contextlib import contextmanager
import json

from zhquest.io import atomic_json, digest
from .config import ROOT


def cache_dir(*parts):
    folder = ROOT.joinpath(".cache", *parts)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@contextmanager
def directory_lock(folder, filename=".lock", *, blocking=True):
    import fcntl
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / filename).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def embedding_dir(system, signature):
    return ROOT / ".cache" / "embeddings" / system / signature


def dense_signature(config, spec, revision, device, dtype, kind, texts):
    """Only the selected encoder and its ordered inputs affect this vector file."""
    return digest({
        "version": config["encoding_version"], "model": spec["model_id"], "revision": revision,
        "device": device, "dtype": str(dtype), "max_length": spec.get("max_length", config["max_length"]),
        "pooling": spec.get("pooling", "m3_dense"), "dimension": spec.get("dimension", 1024),
        "normalize": True, "kind": kind, "texts": texts,
        "prefix": "" if kind == "documents" else spec.get("query_prefix", ""),
    })


def open_vectors(folder, kind, signature, shape, *, readonly=False):
    """Open an exact checkpoint. Readers never see partial vectors or create files."""
    import numpy as np

    path = folder / f"{kind}.npy"
    state_path = folder / f"{kind}.state.json"
    if not state_path.exists():
        if readonly:
            return None, None
        if path.exists():
            raise ValueError(f"Vector file exists without encoding state: {path}")
        vectors = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
        state = {"signature": signature, "completed": 0, "encoding_seconds": 0.0}
        atomic_json(state_path, state)
        return vectors, state
    state = json.loads(state_path.read_text())
    if state.get("signature") != signature:
        if readonly:
            return None, None
        raise ValueError(f"Encoding cache signature mismatch: {state_path}")
    done = state.get("completed")
    if type(done) is not int or not 0 <= done <= shape[0]:
        raise ValueError(f"Invalid encoding progress: {state_path}")
    if readonly and done != shape[0]:
        return None, None
    if not path.is_file():
        raise ValueError("Encoding state exists without vector file")
    vectors = np.load(path, mmap_mode="r" if readonly else "r+", allow_pickle=False)
    if vectors.shape != shape or vectors.dtype != np.float32:
        raise ValueError(f"Encoding vector shape or dtype mismatch: {path}")
    return vectors, state


def save_progress(folder, kind, vectors, state, completed, seconds):
    vectors.flush()
    state.update(completed=completed, encoding_seconds=seconds)
    atomic_json(folder / f"{kind}.state.json", state)


M3_SHARD_SIZE = 128


def m3_signature(documents_hash, details, modes):
    model = details["model"]
    return digest({
        "version": details["encoding_version"], "model": model["model_id"], "revision": model["revision"],
        "device": details["device"], "dtype": details["dtype"], "max_length": details["max_length"],
        "documents": documents_hash, "modes": sorted(modes), "shard_size": M3_SHARD_SIZE,
    })


def cached_generation(folder, loaded, prompt):
    key = digest({"model": loaded.lock, "prompt": prompt})
    path = folder / (key + ".json")
    if path.is_file():
        return json.loads(path.read_text())["text"]
    result = loaded.generate(prompt)
    atomic_json(path, {"text": result})
    return result
