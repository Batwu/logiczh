"""Sampling, label-free inputs and shared evaluation for annotated composition."""
from dataclasses import dataclass
import logging
from pathlib import Path
from time import perf_counter

import numpy as np

from zhquest.data.annotations import atoms, set_trees
from zhquest.data.dataset import load_dataset
from zhquest.data.sampling import freeze_sample, select_queries
from zhquest.evaluation.evaluator import finish_run
from zhquest.io import atomic_json
from ..base import MethodInput, export_ranking


@dataclass(frozen=True)
class CompositionBatch:
    method: str
    inputs: MethodInput  # Keep the complete query order for Base cache verification.
    selected: list[dict]
    texts: list[str]
    trees: dict  # Selected query IDs in ranking order, with original NOT scopes for ITLR.
    output: Path

    @property
    def doc_ids(self):
        return [doc["id"] for doc in self.inputs.corpus]


def prepare(method, config, root, per_template):
    data = load_dataset(config, annotated=True)
    inputs = MethodInput.from_dataset(data, method)
    selected = select_queries(inputs.queries, data.metadata, per_template, config["seed"])
    output = root / (f"smoke-{per_template}-per-template" if per_template else "full")
    freeze_sample(output, data, selected, config["seed"], per_template)
    texts = sorted({text for q in selected for _, text in atoms(inputs.annotations[q["id"]])})
    if method == "itlr":
        trees = {q["id"]: inputs.annotations[q["id"]] for q in selected}
    else:
        trees = set_trees(selected, inputs.annotations)
    atomic_json(output / "query_inputs.json", {"atom_text": "text", "queries": trees})
    return data, CompositionBatch(method, inputs, selected, texts, trees, output)


def publish(batch, data, variant, k, ranks, scores, metrics, *, states=None, started=None):
    folder = batch.output
    ids = [q["id"] for q in batch.selected]
    doc_ids = batch.doc_ids
    width = min(k, len(doc_ids))
    for qid, rank, values in zip(ids, ranks, scores, strict=True):
        if len(rank) > width or (batch.method != "booldecomposed" and len(rank) != width):
            raise ValueError(f"Invalid ranking depth for {qid}")
        if len(set(rank)) != len(rank) or not np.isfinite(values).all() or np.any(np.diff(values) > 0):
            raise ValueError(f"Invalid ranking for {qid}")
    export_ranking(folder / "ranking.parquet", ranks, scores, doc_ids, ids)
    report = finish_run(folder, data, batch.method, ids, k, variant=variant, states=states,
                        elapsed_seconds=perf_counter() - started if started is not None else None)
    audit = {**metrics, "dataset_sha256": data.summary["dataset_sha256"], "query_count": len(ids),
             "unique_atom_texts": len(batch.texts), "top_k": k,
             "summary": report["summary"]}
    if started is not None:
        audit["elapsed_seconds"] = perf_counter() - started
    atomic_json(folder / "metrics.json", audit)
    logging.info("%s/%s: evaluated %d queries", batch.method, variant, len(ids))
