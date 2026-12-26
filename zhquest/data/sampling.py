"""Draw deterministic query and pair samples and freeze their ordered IDs."""
import random
from collections import defaultdict

from zhquest.io import freeze_json


def select_queries(queries, metadata, per_template, seed):
    if per_template is None:
        return queries
    if per_template < 1:
        raise ValueError("per_template must be positive")
    groups = defaultdict(list)
    for row in sorted(queries, key=lambda q: q["id"]):
        groups[metadata[row["id"]]["template_id"]].append(row)
    # A template must select the same IDs even if a method omits other templates.
    chosen = []
    for template, group in groups.items():
        rng = random.Random(f"{seed}:{template}")
        chosen.extend(rng.sample(group, min(per_template, len(group))))
    return sorted(chosen, key=lambda row: row["id"])


def select_pairs(queries, pairs, count, seed, contrast_type="logic"):
    eligible = sorted(pid for pid, pair in pairs.items() if pair["contrast_type"] == contrast_type)
    chosen = sorted(random.Random(seed).sample(eligible, count))
    ids = {pairs[pid][key] for pid in chosen for key in ("query_a", "query_b")}
    selected = [row for row in queries if row["id"] in ids]
    if len(selected) != len(ids):
        raise ValueError("Incomplete query coverage for selected pairs")
    return selected, chosen


def freeze_sample(output, data, selected, seed, per_template=None, pair_ids=()):
    ids = [q["id"] for q in selected]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected a non-empty selection with unique query IDs")
    expected = {q["id"]: q["text"] for q in data.queries}
    if any(expected.get(q["id"]) != q["text"] for q in selected):
        raise ValueError("Query selection differs from the verified release")
    freeze_json(output / "sample.json", {
        "dataset_sha256": data.summary["dataset_sha256"], "seed": seed,
        "corpus_ids_sha256": data.summary["corpus_ids_sha256"],
        "per_template": per_template, "query_ids": ids, "pair_ids": list(pair_ids),
        "templates": sorted({data.metadata[q]["template_id"] for q in ids}),
        "annotated_decomposition": data.annotations is not None,
    })
