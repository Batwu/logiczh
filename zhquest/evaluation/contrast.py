"""Confirmed transitions only. pMRR weights pairs equally, coverage weights witnesses."""
from collections import defaultdict
from statistics import fmean


def paired_mrr(relevant_rank, nonrelevant_rank):
    """FollowIR Eq. 1, algebraically simplified; positive = correct demotion."""
    if relevant_rank < 1 or nonrelevant_rank < 1:
        raise ValueError("p-MRR requires positive exact ranks")
    return (nonrelevant_rank - relevant_rank) / max(relevant_rank, nonrelevant_rank)


def contrast_scores(rankings, labels, requested_k, pair_ids=None, failed=()):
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
    positions = {q: {d: i for i, d in enumerate(rankings[q][:1000], 1) if d in docs}
                 for q, docs in needed.items()}
    output = []
    for k in (10, 50, 1000):
        groups = defaultdict(list)
        for pid in sorted(pairs):
            pair = pairs[pid]
            scores, covered = [], 0
            for doc, a, b in witnesses[pid]:
                rt = min(k + 1, positions[a].get(doc, k + 1))
                rf = min(k + 1, positions[b].get(doc, k + 1))
                covered += min(rt, rf) <= k
                # An execution failure must not earn credit for demoting a document.
                scores.append(0.0 if a in failed or b in failed else paired_mrr(rt, rf))
            item = (fmean(scores), covered, len(scores))
            for group in ("overall", pair["contrast_type"]):
                groups[group].append(item)
        for group in ("overall", "logic", "replace", "add_remove"):
            items = groups[group]
            total = sum(item[2] for item in items)
            available = k <= requested_k and total > 0
            output.append({"contrast_type": group, "k": k, "pair_count": len(items), "transitions": total,
                           "pmrr": fmean(item[0] for item in items) if available else None,
                           "coverage": sum(item[1] for item in items) / total if available else None})
    return output
