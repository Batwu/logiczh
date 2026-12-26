"""Binary retrieval measures. Depth is a protocol setting, never inferred from hits."""
from math import log2

PRIMARY_METRICS = ("ndcg_at_10", "ndcg_at_50", "recall_at_10", "recall_at_50", "pair_acc_at_50")
METRICS = PRIMARY_METRICS + ("mrr_at_10", "map_at_100", "recall_at_100", "recall_at_1000")
DISCOUNTS = [1 / log2(i + 2) for i in range(50)]


def pairwise_metrics(ranking, positives, negatives, requested_k, *, failed=False):
    """Compare explicit positive/negative documents within a query in one Top-50 scan."""
    total = len(positives) * len(negatives)
    if requested_k < 50 or not total:
        return {"pair_acc_at_50": None, "pair_coverage_at_50": None, "document_pair_count": 0}
    if failed:
        return {"pair_acc_at_50": 0.0, "pair_coverage_at_50": 0.0, "document_pair_count": total}

    remaining_pos, remaining_neg = len(positives), len(negatives)
    wins = 0
    for doc in ranking[:50]:
        if doc in positives:
            # Every negative still unseen ranks below this positive, including rank 51.
            wins += remaining_neg
            remaining_pos -= 1
        elif doc in negatives:
            remaining_neg -= 1
    tied = remaining_pos * remaining_neg
    return {"pair_acc_at_50": (wins + 0.5 * tied) / total,
            "pair_coverage_at_50": (total - tied) / total, "document_pair_count": total}


def metrics_for_ranking(ranking, gold, requested_k=1000, *, negatives=(), failed=False):
    if not gold:
        raise ValueError("Empty Gold: cannot define query-level metrics")
    if requested_k < 1 or len(ranking) > requested_k:
        raise ValueError("Invalid requested depth")
    if failed:
        ranking = []
    hits = [i for i, doc in enumerate(ranking[:1000], 1) if doc in gold]
    result = dict.fromkeys(METRICS)
    result.update(pairwise_metrics(ranking, gold, negatives, requested_k, failed=failed))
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


def pool_metrics(ranking, gold, candidates, k, *, failed=False):
    missing_after_failure = failed and len(ranking) == 0
    if (len(candidates) != k or len(set(candidates)) != k
            or (not missing_after_failure and set(ranking) != set(candidates))):
        raise ValueError("Reranking must preserve the complete candidate pool")
    relevant = gold.intersection(candidates)
    result = {"candidate_recall": len(relevant) / len(gold)}
    scores = metrics_for_ranking(ranking, relevant, k, failed=failed) if relevant else {}
    for cutoff in (10, 50):
        result[f"pool_ndcg_at_{cutoff}"] = scores.get(f"ndcg_at_{cutoff}")
    return result
