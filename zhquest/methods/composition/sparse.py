"""Run Set-Comp LSR using Recursive LAO over BGE-M3 Sparse vectors."""
from importlib.metadata import version
import json
from time import perf_counter

import numpy as np

from zhquest.evaluation.rankings import query_state
from zhquest.evaluation.reports import write_csv
from zhquest.io import file_sha
from ..config import EXTENDED_CONFIG, ROOT, load_config
from ..registry import get_method
from ..resources import choose_device, resolve_model, load_m3
from ..retrieval.m3 import sparse_matrix
from . import recursive_lao
from .core import prepare, publish

SYSTEM = get_method("setcomp-lsr").backbones[0]


def load_backbone(config, inputs, dataset):
    source = ROOT / config["output_dir"]
    stored = json.loads((source / "dataset.json").read_text())
    details = json.loads((source / SYSTEM / "metrics.json").read_text())["details"]
    path, lock = resolve_model(SYSTEM, config["models"][SYSTEM], offline=True)
    if (stored != dataset or details["model"] != lock or details["FlagEmbedding"] != version("FlagEmbedding")
            or details["mode"] != "sparse" or details["query_count"] != len(inputs.queries)
            or details["document_count"] != len(inputs.corpus)):
        raise ValueError("Incompatible BGE-M3 Sparse dataset or model")
    device = choose_device(details["device"])
    return source, details, device, load_m3(path, device, details["dtype"])


def encode_atoms(model, details, texts, vocab):
    encoded = model.encode_queries(texts, batch_size=details["batch_size"], max_length=details["max_length"],
                                   return_dense=False, return_sparse=True, return_colbert_vecs=False)
    rows = sparse_matrix(encoded["lexical_weights"], vocab)
    if rows.shape[0] != len(texts) or not np.isfinite(rows.data).all() or (rows.data < 0).any():
        raise ValueError("Invalid BGE-M3 Sparse query weights")
    return {text: {(int(i),): float(w) for i, w in zip(row.indices, row.data, strict=True) if w != 0}
            for text, row in zip(texts, rows, strict=True)}


def run_sparse(root, per_template=None):
    import resource
    import sys

    config = load_config(EXTENDED_CONFIG)
    data, batch = prepare("setcomp-lsr", config, root, per_template)
    source, details, device, model = load_backbone(config, batch.inputs, data.summary)
    vocab = len(model.tokenizer)
    k = config["top_k"]
    started = perf_counter()
    docs, reused, signature = recursive_lao.document_index(
        source, details, batch.inputs.corpus, len(batch.inputs.queries), vocab, data.summary, root)
    index_seconds = perf_counter() - started
    encoding_started = perf_counter()
    atoms = encode_atoms(model, details, batch.texts, vocab)
    encoding_seconds = perf_counter() - encoding_started
    ids = [q["id"] for q in batch.selected]
    ranks, scores, timings = recursive_lao.score_queries(ids, batch.trees, atoms, docs, k, batch.smoke)
    timings = [{"query_id": qid, "template_id": data.metadata[qid]["template_id"], **row}
               for qid, row in zip(ids, timings, strict=True)]
    write_csv(batch.output / "timings.csv", timings)
    states = [query_state(row["query_id"], len(rank), elapsed_seconds=row["compile_seconds"] + row["retrieval_seconds"])
              for row, rank in zip(timings, ranks, strict=True)]
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    audit = dict(method="recursive-lao", device=device, model=details["model"],
                 query_inputs_sha256=file_sha(batch.output / "query_inputs.json"),
                 reused_csc_index=reused, index_seconds=index_seconds,
                 document_cache_signature=signature, reused_document_vectors=docs.shape[0],
                 document_feature="sqrt_product_for_degree_ge_2",
                 cpt_query_weight="sqrt_product", mixed_degree_alignment="diagonal",
                 cpt_terms_per_operand=recursive_lao.CPT_CODE_TERMS,
                 reference_queries_checked=len(ids) if batch.smoke else 0, query_encoding_seconds=encoding_seconds,
                 peak_rss_bytes=peak_rss if sys.platform == "darwin" else peak_rss * 1024)
    publish(batch, data, "recursive-lao", k, ranks, scores, audit, states=states)
    return batch.output
