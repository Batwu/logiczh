"""Exact dense retrieval for frozen encoders and local training exports."""
import time

import numpy as np

from zhquest.io import digest
from ..cache import dense_signature
from ..encoding import encode_texts, model_max_length, pool_embeddings
from ..resources import choose_device, empty_device_cache, load_dense, precision, resolve_model
from .core import Ranking, rank_rows, retrieve


def exact_dense_search(documents, queries, top_k, block_size=64):
    def rows():
        for start in range(0, len(queries), block_size):
            yield from np.asarray(queries[start:start + block_size], dtype=np.float32) @ documents.T

    return rank_rows(rows(), len(queries), len(documents), top_k)


class DenseRetriever:
    def __init__(self, system, config, spec, device, tokenizer, encoder, folder, signature, **details):
        self.system = system
        self.config = config
        self.spec = spec
        self.device = device
        self.tokenizer = tokenizer
        self.model = encoder
        self.folder = folder
        self.signature = signature
        self.details = dict(details, device=device, pooling=spec["pooling"], dimension=spec["dimension"],
                            query_prefix=spec["query_prefix"], max_length=model_max_length(config, spec))

    def encode(self, texts, kind, benchmark_size=0):
        return encode_texts(texts, self.tokenizer, self.model, self.spec, self.config, self.device,
                            self.folder, kind, self.signature, benchmark_size)

    def build_index(self, documents):
        self.documents, self.details["document_encoding"] = self.encode(documents, "documents")

    def encode_queries(self, queries):
        prompted = [self.spec["query_prefix"] + text for text in queries]
        vectors, self.details["query_encoding"] = self.encode(prompted, "queries")
        return vectors

    def encode_live(self, queries):
        """Tool queries are dynamic and must not overwrite the frozen query cache."""
        import torch
        import torch.nn.functional as F

        batch = self.tokenizer(
            [self.spec["query_prefix"] + text for text in queries], padding=True, truncation=True,
            max_length=self.details["max_length"], return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            hidden = self.model(**batch, return_dict=True).last_hidden_state
            pooled = pool_embeddings(hidden, batch["attention_mask"], self.spec["pooling"])
            return F.normalize(pooled.float(), p=2, dim=1).cpu().numpy()

    def search(self, encoded, k):
        started = time.perf_counter()
        ranks, scores = exact_dense_search(self.documents, encoded, k, self.config["query_block_size"])
        return {self.system: Ranking(ranks, scores, {
            **self.details, "search_seconds": time.perf_counter() - started,
            "search": "exact normalized float32 dot product; no ANN",
        })}


def load_retriever(system, config, documents, queries, output, device_arg, offline,
                   runtime_batch_size=None, resolver=None, *, export=None):
    import torch

    spec = config["models"][system]
    path, lock = (resolver or resolve_model)(system, spec, offline=offline)
    device = choose_device(device_arg)
    dtype = precision(device)
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["torch_threads"])
    revision = lock["revision"]
    folder = output / system / "embeddings"
    if export is not None:
        revision = digest({"backbone": lock, "checkpoint": export.revision})
        system = "logicol"
        folder = output / "embeddings"
    tokenizer, model = load_dense(path, spec, device, dtype, weights_path=export.path if export else None)
    signature = dense_signature(config, revision, device, dtype, digest(documents), digest(queries))
    # Batch boundaries can change without changing the length-sorted resume order.
    if runtime_batch_size is not None:
        spec = {**spec, "batch_size": runtime_batch_size}
    details = {"model": lock, "dtype": str(dtype)}
    if device.startswith("npu"):
        index = int(device.split(":")[1]) if ":" in device else torch.npu.current_device()
        details.update(device_name=torch.npu.get_device_name(index), device_index=index,
                       attention=model.config._attn_implementation)
    return DenseRetriever(system, config, spec, device, tokenizer, model, folder, signature, **details)


def dense_rank(documents, query_texts, system, config, output, device_arg, offline=False, benchmark_size=0,
               *, runtime_batch_size=None, resolver=resolve_model):
    backend = load_retriever(system, config, documents, query_texts, output, device_arg, offline,
                             runtime_batch_size, resolver)
    device = backend.device
    try:
        if benchmark_size:
            _, stats = backend.encode(documents, "benchmark", benchmark_size)
            return None, None, {**backend.details, "benchmark": stats}
        return retrieve(backend, documents, query_texts, config["top_k"])[system]
    finally:
        del backend
        empty_device_cache(device)
