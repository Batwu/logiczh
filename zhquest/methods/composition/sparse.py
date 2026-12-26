"""Shared BGE-M3 Sparse preparation for Set-Comp LSR and its recursive variant."""
from importlib.metadata import version
import json
from time import perf_counter

import numpy as np

from zhquest.evaluation.rankings import query_state
from zhquest.evaluation.reports import write_csv
from zhquest.io import file_sha
from ..config import EXTENDED_CONFIG, ROOT, load_config
from ..registry import ORIGINAL_SETCOMP, get_method
from ..resources import choose_device, resolve_model, load_m3
from ..retrieval.core import rank_rows
from ..retrieval.m3 import sparse_matrix
from ..vectors import read_documents
from . import recursive_lao, setcomp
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
    return dict(zip(texts, rows, strict=True))


def rank_variant(rows, query_count, document_count, k, smoke):
    if not smoke:
        return rank_rows(rows, query_count, document_count, k)
    expected = []

    def checked_rows():
        for row in rows:
            expected.append(np.argsort(-row, kind="stable")[:k])
            yield row

    ranks, scores = rank_rows(checked_rows(), query_count, document_count, k)
    np.testing.assert_array_equal(ranks, expected)
    return ranks, scores


def run_variants(batch, data, vectors, docs, k, variants, audit):
    # All four variants share the untruncated atom vectors. Only CPT limits the terms per side.
    trees = batch.trees
    intersections = [q for q in batch.selected if trees[q["id"]]["op"] == "AND"]
    unions_and_differences = [q for q in batch.selected if trees[q["id"]]["op"] in ("OR", "DIFF")]
    transposed = sqrt_docs = None
    for name in ORIGINAL_SETCOMP:
        if name not in variants:
            continue
        cpt = name in ("cpt-paper-q2", "cpt-code-q2")
        queries = intersections if cpt else unions_and_differences
        scope = batch.subset(data, name, queries)
        if cpt:
            if sqrt_docs is None:
                sqrt_docs = docs.sqrt().tocsc()
            rows = setcomp.intersection_scores(queries, trees, vectors, sqrt_docs, name == "cpt-code-q2", batch.smoke)
        else:
            if transposed is None:
                transposed = docs.T.tocsr()
            rows = setcomp.linear_scores(queries, trees, vectors, name, docs, transposed, batch.smoke)
        started = perf_counter()
        ranks, scores = rank_variant(rows, len(queries), docs.shape[0], k, batch.smoke)
        metrics = {**audit, "reference_queries_checked": len(queries) if batch.smoke else 0}
        publish(scope, data, name, k, ranks, scores, metrics, started=started)


def run_recursive(batch, data, vectors, docs, k, audit, encoding_started):
    import resource
    import sys

    atoms = {text: {(int(i),): float(w) for i, w in zip(row.indices, row.data, strict=True) if w != 0}
             for text, row in vectors.items()}
    encoding_seconds = perf_counter() - encoding_started
    ids = [q["id"] for q in batch.selected]
    ranks, scores, timings = recursive_lao.score_queries(ids, batch.trees, atoms, docs, k, batch.smoke)
    timings = [{"query_id": qid, "template_id": data.metadata[qid]["template_id"], **row}
               for qid, row in zip(ids, timings, strict=True)]
    write_csv(batch.output / "timings.csv", timings)
    states = [query_state(row["query_id"], len(rank), elapsed_seconds=row["compile_seconds"] + row["retrieval_seconds"])
              for row, rank in zip(timings, ranks, strict=True)]
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    audit.update(method="recursive-lao", document_feature="sqrt_product_for_degree_ge_2",
                 cpt_query_weight="sqrt_product", mixed_degree_alignment="diagonal",
                 cpt_terms_per_operand=setcomp.CPT_CODE_TERMS,
                 reference_queries_checked=len(ids) if batch.smoke else 0, query_encoding_seconds=encoding_seconds,
                 peak_rss_bytes=peak_rss if sys.platform == "darwin" else peak_rss * 1024)
    publish(batch, data, "recursive-lao", k, ranks, scores, audit, states=states)


def run_sparse(root, variants, per_template=None):
    recursive = tuple(variants) == ("recursive-lao",)
    if not recursive and (not variants or not set(variants) <= set(ORIGINAL_SETCOMP)):
        raise ValueError("Select original Set-Comp variants or recursive-lao separately")
    config = load_config(EXTENDED_CONFIG)
    data, batch = prepare("setcomp-lsr", config, root, per_template,
                          eligible=None if recursive else setcomp.supported_queries)
    source, details, device, model = load_backbone(config, batch.inputs, data.summary)
    vocab = len(model.tokenizer)
    index_args = (source, details, batch.inputs.corpus, len(batch.inputs.queries), vocab)
    audit = {"device": device, "model": details["model"], "query_inputs_sha256": file_sha(batch.output / "query_inputs.json")}
    if recursive:
        started = perf_counter()
        docs, reused, signature = recursive_lao.document_index(*index_args, data.summary, root)
        audit.update(reused_csc_index=reused, index_seconds=perf_counter() - started)
    else:
        docs, signature = read_documents(*index_args)
        audit.update(source_base=SYSTEM, atom_text="text")
    audit.update(document_cache_signature=signature, reused_document_vectors=docs.shape[0])
    encoding_started = perf_counter()
    vectors = encode_atoms(model, details, batch.texts, vocab)
    if recursive:
        run_recursive(batch, data, vectors, docs, config["top_k"], audit, encoding_started)
    else:
        run_variants(batch, data, vectors, docs, config["top_k"], variants, audit)
    return batch.output
