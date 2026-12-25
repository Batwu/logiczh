"""Shared sampling and primary metrics for ZhQuest experiments."""
import random
from collections import defaultdict

PRIMARY_METRICS = ("ndcg_at_10", "recall_at_10", "mrr_at_10")


def select_queries(queries, metadata, per_template, seed):
    if per_template is None:
        return queries
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in queries:
        groups[metadata[row["id"]]["template_id"]].append(row)
    chosen = [
        row for group in sorted(groups)
        for row in rng.sample(groups[group], min(per_template, len(groups[group])))
    ]
    return sorted(chosen, key=lambda row: row["id"])
