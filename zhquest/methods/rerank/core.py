"""Score and resume one frozen candidate pool, preserving its order on ties and fallback."""
from collections import Counter
import json
import logging
import math
import time
from typing import Protocol

from zhquest.evaluation.evaluator import finish_run
from zhquest.io import atomic_json, digest, freeze_json
from ..base import MethodInput, QueryResult, write_results
from ..retrieval.core import document_text
from .pointwise import PointwiseReranker


class Scorer(Protocol):
    info: dict

    def score(self, query: str, documents: list[dict]) -> tuple[list[float] | None, dict]:
        """Return scores, None for Base fallback, or an empty list with a failure trace."""
        ...


def _validate(method, qid, docs, scores):
    if len(scores) != len(docs) or not all(math.isfinite(score) for score in scores):
        raise ValueError(f"{method} returned invalid scores for {qid}")


def _score_pool(scorer, pending, corpus):
    # Candidate slots identify a document within one query even when IDs recur across queries.
    slots = [(qid, pos, doc) for qid, (_, docs) in pending.items() for pos, doc in enumerate(docs)]
    pairs = ((pending[qid][0], document_text(corpus[doc])) for qid, _, doc in slots)
    scores = {qid: [None] * len(docs) for qid, (_, docs) in pending.items()}
    remaining = {qid: len(row) for qid, row in scores.items()}
    elapsed = dict.fromkeys(pending, 0.0)
    for indices, values, seconds in scorer.score_batches(pairs):
        for idx, value in zip(indices, values, strict=True):
            qid, pos, _ = slots[idx]
            scores[qid][pos] = value
            elapsed[qid] += seconds
            remaining[qid] -= 1
            if remaining[qid] == 0:
                yield qid, scores[qid], elapsed[qid]


def checkpoint_path(partial, idx):
    return partial / f"{idx:06d}.json"


def reusable_checkpoint(path, qid, base_docs):
    """Both OrLog preparation and scoring retry missing or failed queries."""
    if not path.is_file():
        return None
    saved = json.loads(path.read_text())
    if saved["query_id"] != qid or saved["base_order"] != base_docs:
        raise ValueError(f"Candidate mismatch in checkpoint {path}")
    return None if saved.get("status") == "failed" else saved


def _checkpoints(method, scorer, inputs, partial):
    partial.mkdir(parents=True, exist_ok=True)
    corpus = {doc["id"]: doc for doc in inputs.corpus}
    paths = {q["id"]: checkpoint_path(partial, idx) for idx, q in enumerate(inputs.queries)}
    rows, pending = {}, {}
    pointwise = isinstance(scorer, PointwiseReranker)

    def save(qid, docs, scores, elapsed, trace):
        failed = "failure" in trace
        _validate(method, qid, [] if failed else docs, scores)
        saved = {"query_id": qid, "status": "failed" if failed else "completed",
                 "elapsed_seconds": elapsed, "base_order": docs,
                 "scores_in_base_order": scores, "trace": trace}
        atomic_json(paths[qid], saved)
        return saved

    for query in inputs.queries:
        qid = query["id"]
        base_docs, base_scores = map(list, zip(*inputs.candidates[qid]))
        saved = reusable_checkpoint(paths[qid], qid, base_docs)
        if saved is not None:
            _validate(method, qid, base_docs, saved["scores_in_base_order"])
        elif pointwise:
            pending[qid] = (query["text"], base_docs)
            continue
        elif scorer is None:
            saved = save(qid, base_docs, base_scores, None, {})
        else:
            start = time.monotonic()
            scores, trace = scorer.score(query["text"], [corpus[doc] for doc in base_docs])
            elapsed = time.monotonic() - start
            if scores is None:
                scores = base_scores
                trace = {**trace, "fallback": trace.get("fallback") or "no_scores"}
            saved = save(qid, base_docs, scores, elapsed, trace)
        if pointwise:
            rows[qid] = saved
        else:
            yield saved

    if pending:
        for qid, scores, elapsed in _score_pool(scorer, pending, corpus):
            rows[qid] = save(qid, pending[qid][1], scores, elapsed, {"timing": "amortized_per_pair"})
    if pointwise:
        for qid in paths:
            yield rows[qid]


def iter_results(method, scorer: Scorer | None, inputs: MethodInput, partial):
    for idx, saved in enumerate(_checkpoints(method, scorer, inputs, partial)):
        qid = saved["query_id"]
        base_docs = saved["base_order"]
        scores = saved["scores_in_base_order"]
        trace = saved["trace"]
        reason = trace.get("fallback")
        diagnostics = {"fallback_reason": str(reason) if reason else None}
        if method == "nsir":
            # PyArrow infers columns from the first row, which can be a successful query.
            diagnostics.update(execution_status="completed", document_id=None, failure_reason=None,
                               api_status=None, finish_reason=None, api_error_code=None)
            diagnostics.update(trace.get("failure", {}))
        order = list(range(len(scores)))
        if scorer is not None and not reason:
            order.sort(key=lambda i: -scores[i])
        yield QueryResult(
            qid, [base_docs[i] for i in order], [scores[i] for i in order], fallback=bool(reason),
            status=saved.get("status", "completed"), elapsed_seconds=saved.get("elapsed_seconds"),
            diagnostics=diagnostics,
        )
        if (idx + 1) % 25 == 0:
            logging.info("%s: %d/%d queries", method, idx + 1, len(inputs.queries))


def run_pool(method, scorer, output, inputs, data, config):
    if ([q["id"] for q in inputs.queries] != config["query_ids"]
            or digest(inputs.candidates) != config["candidate_sha256"]):
        raise ValueError("Inputs do not match the frozen candidate pool")
    output.mkdir(parents=True, exist_ok=True)
    freeze_json(output / "config.json", {**config, "method": method,
                                         "model_settings": scorer.info if scorer is not None else {}})
    results = iter_results(method, scorer, inputs, output / "per_query")
    states = write_results(output / "ranking.parquet", results)
    report = finish_run(output, data, method, config["query_ids"], config["top_k"], states=states,
                        candidate_sha256=config["candidate_sha256"], variant=config["base_system"])
    if method == "nsir":
        config = {**config, "status_counts": dict(Counter(row["execution_status"] for row in states)),
                  "failure_rate": report["diagnostics"][0]["failure_rate"]}
    atomic_json(output / "metrics.json", {"summary": report["summary"],
                                          "fallbacks": sum(row["fallback"] for row in states),
                                          "candidate_recall": report["diagnostics"][0]["candidate_recall"], **config})
