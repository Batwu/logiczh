"""Sampling, label-free inputs and verified outputs for annotated composition."""
from dataclasses import dataclass
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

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
    trees: dict | None  # The set view is never used to compute ITLR scores.
    output: Path
    per_template: int | None

    @property
    def smoke(self):
        return self.per_template is not None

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
    trees = None
    if method != "itlr":
        trees = set_trees(selected, inputs.annotations)
        atomic_json(output / "query_inputs.json", {"atom_text": "text", "queries": trees})
    return data, CompositionBatch(method, inputs, selected, texts, trees, output, per_template)


def export_and_verify(path, query_ids, doc_ids, ranks, scores):
    """Check the exact ordered rows before publishing, including ragged and empty lists."""
    def expected_rows():
        for qid, rank, score in zip(query_ids, ranks, scores, strict=True):
            if len(set(rank)) != len(rank) or not np.isfinite(score).all() or np.any(np.diff(score) > 0):
                raise ValueError(f"Invalid ranking for {qid}")
            for position, (doc, value) in enumerate(zip(rank, score, strict=True), 1):
                yield qid, doc_ids[doc], position, float(value), "default"

    tmp = path.with_name(path.name + ".partial")
    try:
        export_ranking(tmp, ranks, scores, doc_ids, query_ids)
        expected = expected_rows()
        count = 0
        for batch in pq.ParquetFile(tmp).iter_batches():
            for row in zip(*(column.to_pylist() for column in batch.columns), strict=True):
                if row != next(expected, None):
                    raise ValueError(f"{path}: ranking export differs at row {count + 1}")
                count += 1
        if next(expected, None) is not None:
            raise ValueError(f"{path}: incomplete ranking export")
        tmp.replace(path)
        return count
    finally:
        tmp.unlink(missing_ok=True)


def publish(batch, data, variant, k, ranks, scores, metrics, *, states=None, started=None):
    folder = batch.output
    folder.mkdir(parents=True, exist_ok=True)
    ids = [q["id"] for q in batch.selected]
    doc_ids = batch.doc_ids
    width = min(k, len(doc_ids))
    if any(len(row) > width or (batch.method != "booldecomposed" and len(row) != width) for row in ranks):
        raise ValueError(f"Invalid ranking depth for {batch.method}")
    verified = export_and_verify(folder / "ranking.parquet", ids, doc_ids, ranks, scores)
    report = finish_run(folder, data, batch.method, ids, k, variant=variant, states=states,
                        elapsed_seconds=perf_counter() - started if started is not None else None)
    audit = {**metrics, "dataset_sha256": data.summary["dataset_sha256"], "query_count": len(ids),
             "unique_atom_texts": len(batch.texts), "top_k": k, "ranking_rows_verified": verified,
             "summary": report["summary"]}
    if started is not None:
        audit["elapsed_seconds"] = perf_counter() - started
    atomic_json(folder / "metrics.json", audit)
    logging.info("%s/%s: verified %d ranked rows", batch.method, variant, verified)
