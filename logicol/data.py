"""Group construction adapted from LogiCoL ComplexQueryMixDataset."""
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .logic import is_strictly_exclusive, is_subset


def read(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def load_data(root):
    root = Path(root)
    queries = list(read(root / "train_zh_natural.jsonl"))
    corpus = {}
    for row in read(root / "corpus.jsonl"):
        if row["idx"] in corpus or not row["text"].strip():
            raise ValueError(f"Invalid document {row['idx']}")
        corpus[row["idx"]] = row["title"] + "\n" + row["text"]
    pairs = set()
    ids = set()
    for q in queries:
        key = q["query_id"]
        if (key in ids or not q["nl_query"].strip() or not q["documents"]
                or len(q["queries"]) != len(q["operators"]) + 1
                or tuple(q["operators"]) not in {(), ("AND",), ("OR",), ("NOT",),
                                                ("AND","AND"), ("AND","NOT"), ("OR","OR")}):
            raise ValueError(f"Invalid query {key}")
        ids.add(key)
        for doc in q["documents"]:
            if doc not in corpus or (key, doc) in pairs:
                raise ValueError(f"Invalid Gold {key}, {doc}")
            pairs.add((key, doc))
    if not pairs or pairs != {(r["query_id"], r["doc_id"]) for r in read(root / "qrels.jsonl") if r["score"] > 0}:
        raise ValueError("Gold and qrels differ")
    return queries, corpus


@dataclass
class Group:
    rows: list
    logical: bool = True


def groups(rows, alpha, seed):
    rng = random.Random(seed)
    # Sort ONLY for grouping. Never use operators as the unique row key.
    atom = defaultdict(list)
    multi = defaultdict(list)
    for q in rows:
        if q["operators"]:
            multi[tuple(sorted(q["queries"]))].append(q)
        else:
            atom[q["queries"][0]].append(q)
    used = set()
    structured = []
    for key, items in multi.items():
        used.update(key)
        structured.append(Group(items + [q for a in key for q in atom[a]]))
    loose = [q for a in atom if a not in used for q in atom[a]]
    size = max(2, sum(len(g.rows) for g in structured) // max(1, len(structured)))
    rng.shuffle(structured)
    cut = int(alpha * len(structured))
    for g in structured[:cut]:
        loose.extend(g.rows)
    rng.shuffle(loose)
    # Positional storage avoids collisions when random chunks start with the same atoms.
    mixed = [Group(loose[i:i+size], False) for i in range(0, len(loose), size)]
    result = structured[cut:] + mixed
    if {q["query_id"] for g in result for q in g.rows} != {q["query_id"] for q in rows}:
        raise RuntimeError("Incomplete sampler coverage")
    return result


def batch_width(world, per_device):
    # Three whole groups average ~16 query/document pairs on the Chinese split.
    return max(3, world) if per_device is None else world * per_device


def batches(pool, epoch, seed, world, per_device=None, smoke=False):
    rng = random.Random(seed + epoch)
    ordered = list(pool)
    rng.shuffle(ordered)
    if smoke:
        ordered.sort(key=lambda g: (len(g.rows), g.logical), reverse=True)
    width = batch_width(world, per_device)
    # Pad by whole groups, as in DistributedSampler. Never split a logic group.
    ordered += [ordered[i % len(pool)] for i in range(-len(pool) % width)]
    for i in range(0, len(ordered), width):
        part = ordered[i:i+width]
        if sum(len(g.rows) for g in part) == 1:
            part.append(max(pool, key=lambda g: len(g.rows)))
        shards = [part[r::world] for r in range(world)]
        # Rotate the extra group when three groups are shared by two ranks.
        if width % world:
            shift = (i // width) % world
            shards = shards[shift:] + shards[:shift]
        yield shards


def relations(group):
    if not group.logical:
        return
    for i, q in enumerate(group.rows):
        for j, other in enumerate(group.rows):
            if i == j:
                continue
            a = (q["queries"], q["operators"])
            b = (other["queries"], other["operators"])
            yield i, j, is_subset(*b, *a), is_strictly_exclusive(*a, *b)


def describe(rows, corpus, pool):
    legacy_keys = {(tuple(sorted(q["queries"])), tuple(q["operators"])) for q in rows}
    return dict(queries=len(rows), documents=len(corpus), positives=sum(len(q["documents"]) for q in rows),
                restored=len(rows)-len(legacy_keys), groups=len(pool),
                logical=sum(g.logical for g in pool), sizes=dict(Counter(len(g.rows) for g in pool)),
                slots=sum(len(g.rows) for g in pool),
                covered=len({q["query_id"] for g in pool for q in g.rows}))
