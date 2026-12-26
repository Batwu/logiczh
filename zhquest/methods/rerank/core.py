"""Score and resume one frozen candidate pool, preserving its order on ties and fallback."""
import json
import logging
import math
import time
from typing import Protocol

from zhquest.evaluation.evaluator import finish_run
from zhquest.io import atomic_json, digest, freeze_json
from ..base import MethodInput, QueryResult, write_results


class Scorer(Protocol):
    info: dict

    def score(self, query: str, documents: list[dict]) -> tuple[list[float] | None, dict]:
        """Return scores in candidate order and a trace, or None to retain the Base ranking."""
        ...


def _checkpoint(path, method, scorer, query, corpus, base_docs, base_scores):
    qid = query["id"]
    restored = path.is_file()
    if restored:
        saved = json.loads(path.read_text())
        if saved["query_id"] != qid or saved["base_order"] != base_docs:
            raise ValueError(f"Candidate mismatch in checkpoint {path}")
    else:
        scores, trace, elapsed = base_scores, {}, None
        if scorer is not None:
            start = time.monotonic()
            scores, trace = scorer.score(query["text"], [corpus[doc] for doc in base_docs])
            elapsed = time.monotonic() - start
            if scores is None:
                scores = base_scores
                trace = {**trace, "fallback": trace.get("fallback") or "no_scores"}
        saved = {"query_id": qid, "elapsed_seconds": elapsed, "base_order": base_docs,
                 "scores_in_base_order": scores, "trace": trace}

    values = saved["scores_in_base_order"]
    if len(values) != len(base_docs) or not all(math.isfinite(score) for score in values):
        raise ValueError(f"{method} returned invalid scores for {qid}")
    if not restored:
        atomic_json(path, saved)
    return saved


def iter_results(method, scorer: Scorer | None, inputs: MethodInput, partial):
    partial.mkdir(parents=True, exist_ok=True)
    corpus = {doc["id"]: doc for doc in inputs.corpus}
    for idx, query in enumerate(inputs.queries):
        qid = query["id"]
        base_docs, base_scores = map(list, zip(*inputs.candidates[qid]))
        saved = _checkpoint(partial / f"{idx:06d}.json", method, scorer, query, corpus, base_docs, base_scores)
        scores = saved["scores_in_base_order"]
        reason = saved["trace"].get("fallback")
        order = list(range(len(base_docs)))
        if scorer is not None and not reason:
            order.sort(key=lambda i: -scores[i])
        yield QueryResult(
            qid, [base_docs[i] for i in order], [scores[i] for i in order], fallback=bool(reason),
            elapsed_seconds=saved.get("elapsed_seconds"),
            diagnostics={"fallback_reason": str(reason) if reason else None},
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
    atomic_json(output / "metrics.json", {"summary": report["summary"],
                                          "fallbacks": sum(row["fallback"] for row in states),
                                          "candidate_recall": report["diagnostics"][0]["candidate_recall"], **config})


def run_method(method, scorer, output, pool, queries, corpus, data, config):
    """Keep the direct runner API used by existing evaluation scripts."""
    inputs = MethodInput.for_candidates(queries, corpus.values(), pool)
    return run_pool(method, scorer, output, inputs, data, config)
