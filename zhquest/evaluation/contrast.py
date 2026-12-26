"""pMRR weights pairs equally. Coverage and directional hit rates weight witnesses."""
from collections import defaultdict
from statistics import fmean
from typing import NamedTuple


class _PairStats(NamedTuple):
    pmrr: float
    transitions: int
    covered: int
    positive_hits: int
    negative_hits: int


def paired_mrr(relevant_rank, nonrelevant_rank):
    """FollowIR Eq. 1, algebraically simplified; positive = correct demotion."""
    if relevant_rank < 1 or nonrelevant_rank < 1:
        raise ValueError("p-MRR requires positive exact ranks")
    return (nonrelevant_rank - relevant_rank) / max(relevant_rank, nonrelevant_rank)


def contrast_scores(rankings, labels, requested_k, pair_ids=None, failed=()):
    """Return the original grouped view for callers that only need the summary."""
    summary, _ = evaluate_contrasts(rankings, labels, requested_k, pair_ids, failed)
    return summary


def evaluate_contrasts(rankings, labels, requested_k, pair_ids=None, failed=()):
    """Compute grouped and per-pair metrics from the same witness counts."""
    selected = set(pair_ids) if pair_ids is not None else None
    pairs = {pid: p for pid, p in labels.pairs.items()
             if p["query_a"] in rankings and p["query_b"] in rankings and (selected is None or pid in selected)}
    if selected and set(pairs) != selected:
        raise ValueError("Unknown pair or missing endpoint")
    witnesses = defaultdict(list)
    needed = defaultdict(set)
    for pid, doc, a, b in labels.witnesses:
        if pid in pairs:
            witnesses[pid].append((doc, a, b))
            needed[a].add(doc)
            needed[b].add(doc)
    if witnesses.keys() != pairs.keys():
        raise ValueError("Missing confirmed pair witnesses")
    positions = {q: {} if q in failed else {d: i for i, d in enumerate(rankings[q][:1000], 1) if d in docs}
                 for q, docs in needed.items()}
    details = {}
    for pid in sorted(pairs):
        pair = pairs[pid]
        details[pid] = {"pair_id": pid, "query_a": pair["query_a"], "query_b": pair["query_b"],
                        "contrast_type": pair["contrast_type"], "transition_count": len(witnesses[pid])}
    output = []
    for k in (10, 50, 1000):
        groups = defaultdict(list)
        for pid, row in details.items():
            scores = []
            covered = positive_hits = negative_hits = 0
            for doc, a, b in witnesses[pid]:
                rt = min(k + 1, positions[a].get(doc, k + 1))
                rf = min(k + 1, positions[b].get(doc, k + 1))
                covered += min(rt, rf) <= k
                if k == 50:
                    positive_hits += rt <= k
                    negative_hits += rf <= k
                # An execution failure must not earn credit for demoting a document.
                scores.append(0.0 if a in failed or b in failed else paired_mrr(rt, rf))
            item = _PairStats(fmean(scores), len(scores), covered, positive_hits, negative_hits)
            row[f"pmrr_at_{k}"] = item.pmrr if k <= requested_k else None
            row[f"coverage_at_{k}"] = item.covered / item.transitions if k <= requested_k else None
            if k == 50:
                row["positive_hit_at_50"] = item.positive_hits / item.transitions if k <= requested_k else None
                row["negative_hit_at_50"] = item.negative_hits / item.transitions if k <= requested_k else None
            for group in ("overall", row["contrast_type"]):
                groups[group].append(item)
        for group in ("overall", "logic", "replace", "add_remove"):
            items = groups[group]
            total = sum(item.transitions for item in items)
            available = k <= requested_k and total > 0
            hits_available = available and k == 50
            output.append({"contrast_type": group, "k": k, "pair_count": len(items), "transitions": total,
                           "pmrr": fmean(item.pmrr for item in items) if available else None,
                           "coverage": sum(item.covered for item in items) / total if available else None,
                           "positive_hit": sum(item.positive_hits for item in items) / total if hits_available else None,
                           "negative_hit": sum(item.negative_hits for item in items) / total if hits_available else None})
    return output, list(details.values())
