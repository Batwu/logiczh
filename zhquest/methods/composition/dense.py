"""Shared full-corpus atom similarities for BoolDecomposed and ITLR."""
from dataclasses import replace
import logging
from time import perf_counter

import numpy as np

from zhquest.evaluation.diagnostics import evaluate_removals
from zhquest.evaluation.rankings import query_state
from zhquest.evaluation.reports import write_csv
from zhquest.io import atomic_json
from ..config import load_config
from ..registry import get_method
from ..resources import resolve_model
from ..vectors import atom_vectors, base_cache, dense_documents
from . import booldecomposed, itlr
from .core import prepare, publish


def atom_scores(texts, vectors, documents):
    """Materialize every atom-document score before applying method-specific operators."""
    if vectors.shape != (len(texts), documents.shape[1]) or not np.isfinite(vectors).all():
        raise ValueError("Invalid atom vectors")
    matrix = np.empty((len(texts), len(documents)), dtype=np.float32)
    for start in range(0, len(texts), 64):
        block = matrix[start:start + 64]
        block[:] = vectors[start:start + len(block)] @ documents.T
    return dict(zip(texts, matrix, strict=True))


def run_system(batch, data, system, config, plans):
    spec = config["models"][system]
    path, lock = resolve_model(system, spec, offline=True)
    details, folder = base_cache(system, config, batch.inputs.corpus, lock)
    documents = dense_documents(folder, details, spec, len(batch.inputs.corpus))
    k = config["top_k"]
    started = perf_counter()
    vectors, origin = atom_vectors(system, batch.texts, path, config, details)
    logging.info("%s: %d Base documents from %s, %d atom texts (%s)",
                 system, len(documents), folder, len(batch.texts), origin)
    similarities = atom_scores(batch.texts, vectors, documents)
    metrics = {"system": system, "source_base": config["output_dir"], "atom_source": origin,
               "document_encoding_signature": details["document_cache_signature"],
               "reused_document_vectors": len(documents)}
    states = None
    if batch.method == "itlr":
        ranks, scores = itlr.score_queries(plans, similarities, batch.texts, vectors, documents, k, batch.smoke)
        metrics.update(method="ITLR annotated decomposition", base_details=details,
                       document_count=len(documents), full_corpus_reference_checked=batch.smoke)
    else:
        ranks, scores, diagnostics = booldecomposed.score_queries(
            plans, similarities, batch.selected, batch.doc_ids, k, batch.smoke)
        evaluate_removals(diagnostics, data.labels.positive)
        write_csv(batch.output / "candidate_diagnostics.csv", diagnostics)
        states = [query_state(row["query_id"], row["returned_count"], eligible_candidates=row["eligible_candidates"],
                              result_reason="empty_set" if not row["returned_count"] else "ranked",
                              removed_by_difference=row["removed_by_difference"],
                              gold_removed_by_difference=row["gold_removed_by_difference"]) for row in diagnostics]
        metrics.update(method="BoolDecomposed annotated decomposition", base_device=details["device"],
                       reference_queries_checked=len(batch.selected) if batch.smoke else 0,
                       atom_depth=min(2 * k, len(documents)), underfilled_queries=sum(len(r) < k for r in ranks),
                       empty_queries=sum(len(r) == 0 for r in ranks),
                       difference_policy="hard difference then subtract the unmasked dense score of the excluded expression")
    publish(batch, data, system, k, ranks, scores, metrics, states=states, started=started)


def run_dense(method, root, systems, per_template=None):
    if method not in ("booldecomposed", "itlr"):
        raise ValueError(f"Unsupported dense composition method: {method}")
    systems = list(dict.fromkeys(systems))
    if not systems or not set(systems) <= set(get_method(method).backbones):
        raise ValueError(f"Invalid {method} backbones: {systems}")
    config = load_config()
    data, batch = prepare(method, config, root, per_template)
    if method == "itlr":
        plans = itlr.make_plans(batch.selected, batch.inputs.annotations)
        atomic_json(batch.output / "plans.json", {
            "input": "queries.ast_json", "atom_text": "text", "document_count": len(batch.inputs.corpus),
            "query_count": len(plans), "dataset_sha256": data.summary["dataset_sha256"], "plans": plans})
    else:
        plans = batch.trees
    for system in systems:
        spec = config["models"][system]
        if not (spec.get("pooling") or spec.get("m3_mode") == "dense"):
            raise ValueError(f"{system}: {method} requires a dense Base encoder and document vectors")
        folder = batch.output / system
        folder.mkdir(parents=True, exist_ok=True)
        run_system(replace(batch, output=folder), data, system, config, plans)
    return batch.output
