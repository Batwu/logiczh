"""ZhQuest 3.4 release contract shared by the publisher and experiment loader."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq

from zhquest.contracts import Labels, Witness
from zhquest.io import file_sha as fingerprint

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "data/releases/ZhQuest-3.4"
SOURCE_SHA = "b35175b488ac977ce725e87ffddc1d9b95c9547f37d724c0b6e600810e2ef742"
COLUMNS = {
    "corpus": ["id", "title", "text"],
    "queries": ["id", "text", "domain", "template_id", "ast_json"],
    "qrels": ["query-id", "corpus-id", "score"],
    "contrast_pairs": ["pair_id", "query_a", "query_b", "contrast_type"],
}
COUNTS = {"corpus": 21514, "queries": 3212, "qrels": 236402, "contrast_pairs": 3858}
PAIR_TYPES = {"logic": 2262, "replace": 1086, "add_remove": 510}
FILES = ["README.md", *(f"{name}/test.parquet" for name in COLUMNS)]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def unique(rows, key):
    index = {r[key]: r for r in rows}
    check(len(index) == len(rows), f"Duplicate {key}")
    return index


def tree(node, texts, *, embed):
    """Preserve original branching. On readback enforce exact keys and atom consistency."""
    op = node["op"]
    if op == "ATOM":
        aid = node["atom"]
        check(isinstance(aid, str) and aid.strip(), "Invalid atom ID")
        if embed:
            check(set(node) == {"op", "atom"} and aid in texts, f"Unknown atom or fields: {aid}")
            return {**node, "text": texts[aid]}
        check(set(node) == {"op", "atom", "text"}, f"Unexpected leaf fields: {aid}")
        text = node["text"]
        check(isinstance(text, str) and text.strip() and texts.setdefault(aid, text) == text,
              f"Inconsistent atom text: {aid}")
        return {"op": op, "atom": aid}
    check(op in ("NOT", "AND", "OR"), f"Unknown operator: {op}")
    keys = ["arg"] if op == "NOT" else ["left", "right"]
    check(set(node) == {"op", *keys}, f"Invalid {op} branches")
    return {"op": op, **{k: tree(node[k], texts, embed=embed) for k in keys}}


def validate_tables(tables) -> Labels:
    for name, columns in COLUMNS.items():
        t = tables[name]
        check(t.column_names == columns and len(t) == COUNTS[name], f"Invalid layout: {name}")
        for col in columns:
            expected = pa.int64() if col == "score" else pa.string()
            check(t[col].type == expected and not t[col].null_count, f"Invalid {name}.{col}")

    docs = set(tables["corpus"]["id"].to_pylist())
    check(len(docs) == COUNTS["corpus"] and all(re.fullmatch(r"Q[1-9][0-9]*", d) for d in docs),
          "Expected unique Wikidata QIDs")
    for field in ("title", "text"):
        check(all(v.strip() for v in tables["corpus"][field].to_pylist()), f"Empty {field}")
    queries = unique(tables["queries"].to_pylist(), "id")
    check(Counter(q["domain"] for q in queries.values()) == {"book": 1060, "film": 2152}, "Domain counts")
    expected = (266, 312, 265, 300, 131, 304, 200, 345, 266, 177, 369, 277)
    check(Counter(q["template_id"] for q in queries.values()) ==
          {f"Q{i}": n for i, n in enumerate(expected, 1)}, "Template counts")
    texts = {}
    for qid, q in queries.items():
        check(qid and q["text"].strip(), "Empty query")
        ast = tree(json.loads(q["ast_json"]), texts, embed=False)
        check((ast["op"] == "ATOM") == (q["template_id"] == "Q1"), f"Q1 mismatch: {qid}")
        if ast["op"] == "ATOM":
            check(texts[ast["atom"]] == q["text"], f"Q1 text mismatch: {qid}")
    check(len(texts) == 1351, "Atom coverage")

    pos, neg = defaultdict(set), defaultdict(set)
    for q, d, score in zip(*(tables["qrels"][c].to_pylist() for c in COLUMNS["qrels"]), strict=True):
        check(q in queries and d in docs and score in (0, 1), f"Invalid judgment: {q}, {d}")
        check(d not in pos[q] and d not in neg[q], f"Duplicate judgment: {q}, {d}")
        (pos if score else neg)[q].add(d)
    check(all(pos.values()) and pos.keys() == queries.keys(), "Missing positive qrels")
    check(sum(map(len, pos.values())) == 49633 and sum(map(len, neg.values())) == 186769, "Label counts")

    pairs = unique(tables["contrast_pairs"].to_pylist(), "pair_id")
    check(Counter(p["contrast_type"] for p in pairs.values()) == PAIR_TYPES, "Contrast types")
    edges, witnesses = set(), set()
    for pid, p in pairs.items():
        a, b = p["query_a"], p["query_b"]
        check(pid and a != b and a in queries and b in queries and queries[a]["domain"] == queries[b]["domain"],
              f"Invalid pair: {pid}")
        edge = frozenset((a, b))
        check(edge not in edges, f"Duplicate edge: {pid}")
        edges.add(edge)
        before = len(witnesses)
        for t, f in [(a, b), (b, a)]:
            witnesses.update(Witness(pid, d, t, f) for d in pos[t] & neg[f])
        check(len(witnesses) > before, f"No confirmed transition: {pid}")
    check(len(set().union(*edges)) == 3037 and len(witnesses) == 51262, "Contrast coverage")
    return Labels(dict(pos), dict(neg), pairs, witnesses)


def release_manifest(folder):
    files = {}
    for name in FILES:
        files[name] = {"sha256": fingerprint(folder / name)}
        if name.endswith(".parquet"):
            files[name]["rows"] = COUNTS[name.split("/")[0]]
    return {"dataset_version": "3.4", "schema_version": 1, "evaluation_version": "confirmed-tf-pair-macro-v1",
            "split": "test", "annotation": "mixed", "source_sha256": SOURCE_SHA, "files": files}


def read_release(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    check(manifest == release_manifest(folder), "Manifest or file fingerprint mismatch")
    tables = {name: pq.ParquetFile(folder / name / "test.parquet").read() for name in COLUMNS}
    return manifest, tables, validate_tables(tables)
