"""Common on-disk cache contracts. Keep previous run paths and fingerprints."""
from contextlib import contextmanager
import json
from pathlib import Path

from zhquest.io import atomic_json, digest, file_sha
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


def dense_signature(config, revision, device, dtype, documents_hash, queries_hash):
    return digest({"config": config, "revision": revision, "device": device, "dtype": str(dtype),
                   "documents": documents_hash, "queries": queries_hash})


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
        raise ValueError(f"Encoding cache signature mismatch: {state_path}; use a new output directory")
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


def m3_signature(documents_hash, details, modes, *, code=None):
    import torch
    from importlib.metadata import version

    keys = ("model", "max_length", "device", "batch_size", "search", "dtype", "FlagEmbedding")
    return digest({"documents": documents_hash, "details": {k: details[k] for k in keys},
                   "modes": sorted(modes), "code": code or file_sha(Path(__file__).parent / "retrieval/m3.py"),
                   "torch": torch.__version__, "transformers": version("transformers"),
                   "shard_size": M3_SHARD_SIZE})


def m3_signatures(documents_hash, details, modes):
    """Current implementation first, followed by verified format-compatible predecessors."""
    for code in (None,
                 "a8d54f7d4ba4899046347c66b961e419dac526d2dc0267c3a170ddeac6dd623d",  # 883e164
                 "204fbea3c92bee6555f2b00a482c0b1b8cb479e64b4a1ace5c4e8bbf664c23f7",  # 05db5c0
                 "0194b3e4855a897d57496e1b31d340b542049493d6279e08a55d7ceafa0d1661",  # fddcf94
                 "b0b7ffa0c8ff053f69984392e609efdeb0c1030f9e0a2f3bdd7e338a2ab9a2eb",  # 3ceed11
                 "e9fe9f7c2dc51fdcd15e96dd5b64c93bebd6d5381919701e720769cbac43c121",  # f74d6ae
                 "ae97b43e0eab55a8665c7230ce585a383a3507834628aa6d7e978ac09c5ddc97"):  # 6ac28f9
        yield m3_signature(documents_hash, details, modes, code=code)


def checked_m3_signature(documents_hash, details):
    for signature in m3_signatures(documents_hash, details, details["joint_modes"]):
        if signature == details["document_cache_signature"]:
            return signature
    raise ValueError("Incompatible BGE-M3 document cache signature")


def cached_generation(folder, loaded, prompt):
    key = digest({"model": loaded.lock, "prompt": prompt})
    path = folder / (key + ".json")
    if path.is_file():
        return json.loads(path.read_text())["text"]
    result = loaded.generate(prompt)
    atomic_json(path, {"text": result})
    return result
