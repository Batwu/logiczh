"""Binary retrieval measures. Depth is a protocol setting, never inferred from hits."""
from math import log2

METRICS = ("ndcg_at_10", "ndcg_at_50", "recall_at_10", "recall_at_50",
           "mrr_at_10", "map_at_100", "recall_at_100", "recall_at_1000")
DISCOUNTS = [1 / log2(i + 2) for i in range(50)]


def metrics_for_ranking(ranking, gold, requested_k=1000):
    if not gold:
        raise ValueError("Empty Gold: cannot define query-level metrics")
    if requested_k < 1 or len(ranking) > requested_k:
        raise ValueError("Invalid requested depth")
    hits = [i for i, doc in enumerate(ranking[:1000], 1) if doc in gold]
    result = dict.fromkeys(METRICS)
    for k in (10, 50, 100, 1000):
        if k > requested_k:
            continue
        found = [i for i in hits if i <= k]
        result[f"recall_at_{k}"] = len(found) / len(gold)
        if k in (10, 50):
            ideal = sum(DISCOUNTS[:min(k, len(gold))])
            result[f"ndcg_at_{k}"] = sum(DISCOUNTS[i - 1] for i in found) / ideal
        if k == 10:
            result["mrr_at_10"] = 1 / found[0] if found else 0.0
        if k == 100:
            result["map_at_100"] = sum(j / i for j, i in enumerate(found, 1)) / min(k, len(gold))
    return result


def pool_metrics(ranking, gold, candidates, k):
    if len(candidates) != k or len(set(candidates)) != k or set(ranking) != set(candidates):
        raise ValueError("Reranking must preserve the complete candidate pool")
    relevant = gold.intersection(candidates)
    result = {"candidate_recall": len(relevant) / len(gold)}
    scores = metrics_for_ranking(ranking, relevant, k) if relevant else {}
    for cutoff in (10, 50):
        result[f"pool_ndcg_at_{cutoff}"] = scores.get(f"ndcg_at_{cutoff}")
    return result
