"""Build or verify the four-table ZhQuest 3.4 release without model dependencies."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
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


def fingerprint(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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


def validate_tables(tables):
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
            witnesses.update((pid, d, t, f) for d in pos[t] & neg[f])
        check(len(witnesses) > before, f"No confirmed transition: {pid}")
    check(len(set().union(*edges)) == 3037 and len(witnesses) == 51262, "Contrast coverage")
    return witnesses


def release_manifest(folder):
    files = {}
    for name in FILES:
        files[name] = {"sha256": fingerprint(folder / name)}
        if name.endswith(".parquet"):
            files[name]["rows"] = COUNTS[name.split("/")[0]]
    return {"dataset_version": "3.4", "schema_version": 1, "evaluation_version": "confirmed-tf-pair-macro-v1",
            "split": "test", "annotation": "mixed", "source_sha256": SOURCE_SHA, "files": files}


def verify(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    check(manifest == release_manifest(folder), "Manifest or file fingerprint mismatch")
    tables = {name: pq.ParquetFile(folder / name / "test.parquet").read() for name in COLUMNS}
    return tables, validate_tables(tables)


def write_release(source, folder):
    check(fingerprint(source) == SOURCE_SHA, "Unexpected source revision for MTEB-3.4")
    with ZipFile(source) as z:
        prefix = "MTEB-3.4/"

        def read(name):
            return z.read(prefix + name)

        def rows(name):
            return list(map(json.loads, read(f"metadata/{name}.jsonl").splitlines()))

        hashes = json.loads(read("SHA256.json"))
        check(len(hashes) == 14 and len(z.infolist()) == 15, "Unexpected archive layout")
        for name, expected in hashes.items():
            check(sha256(read(name)).hexdigest() == expected, f"Source digest mismatch: {name}")
        for name in COLUMNS:
            (folder / name).mkdir()
        (folder / "README.md").write_bytes((RELEASE / "README.md").read_bytes())
        for name in ("corpus", "qrels"):
            path = f"{name}/test.parquet"
            (folder / path).write_bytes(read(path))

        original = pq.ParquetFile(io.BytesIO(read("queries/test.parquet"))).read()
        logic = unique(rows("query_logic"), "query_id")
        query_text = dict(zip(original["id"].to_pylist(), original["text"].to_pylist(), strict=True))
        check(query_text.keys() == logic.keys(), "Query logic coverage")
        atoms = {k: v["text"] for k, v in unique(rows("atom_queries"), "atom_id").items()}
        check(len(atoms) == 1347, "Source atom coverage")
        for qid, q in logic.items():
            if q["template"] == "Q1":
                check(atoms.setdefault(q["ast"]["atom"], query_text[qid]) == query_text[qid],
                      f"Inconsistent Q1: {qid}")
        check(len(atoms) == 1351, "Expected four additional Q1 atoms")
        ordered = [logic[q] for q in original["id"].to_pylist()]
        queries = original.append_column("domain", pa.array([q["domain"] for q in ordered]))
        queries = queries.append_column("template_id", pa.array([q["template"] for q in ordered]))
        queries = queries.append_column("ast_json", pa.array([
            json.dumps(tree(q["ast"], atoms, embed=True), ensure_ascii=False, separators=(",", ":"))
            for q in ordered
        ]))
        pairs = pa.Table.from_pylist([{k: p[k] for k in COLUMNS["contrast_pairs"]}
                                      for p in rows("contrast_pairs")])
        for name, table in (("queries", queries), ("contrast_pairs", pairs)):
            pq.write_table(table, folder / name / "test.parquet", compression="zstd")
        (folder / "manifest.json").write_text(
            json.dumps(release_manifest(folder), indent=2) + "\n", encoding="utf-8")

        tables, witnesses = verify(folder)
        check(tables["queries"].select(["id", "text"]).equals(original), "Changed query input")
        check(tables["queries"].equals(queries) and tables["contrast_pairs"].equals(pairs), "Round-trip error")
        restored = {}
        for q in tables["queries"].to_pylist():
            check(tree(json.loads(q["ast_json"]), restored, embed=False) == logic[q["id"]]["ast"],
                  "Changed logical structure")
        check(restored == atoms, "Atom text mismatch")
        ref = pq.ParquetFile(io.BytesIO(read("metadata/pmrr_witnesses.parquet"))).read()
        check(len(ref) == len(witnesses) and witnesses == set(zip(*(
            ref[c].to_pylist() for c in ("pair_id", "corpus_id", "true_query_id", "false_query_id")
        ), strict=True)), "Confirmed transitions differ from the source")


def build(source, output):
    check(not output.exists(), f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / RELEASE.name
        folder.mkdir()
        write_release(source, folder)
        folder.rename(output)


def check_mteb(folder, tables):
    """Exercise the real loader and scorer locally with known ranks, without network or inference."""
    import math
    from importlib.metadata import version
    from datasets import load_dataset
    from mteb.abstasks.retrieval_dataset_loaders import RetrievalDatasetLoader
    from mteb._evaluators.retrieval_metrics import calculate_retrieval_scores

    path = str(folder.resolve())
    loader = RetrievalDatasetLoader(hf_repo=path, revision="main", split="test")
    check(set(loader.dataset_configs) == set(COLUMNS), "Unexpected dataset configurations")
    data = loader.load()
    pairs = load_dataset(path, "contrast_pairs", split="test")
    for name, ds in (("corpus", data["corpus"]), ("queries", data["queries"]), ("contrast_pairs", pairs)):
        table = tables[name]
        check(ds.column_names == COLUMNS[name] and len(ds) == len(table), f"MTEB layout: {name}")
        for start in range(0, len(table), 256):
            check(ds[start:start + 256] == table.slice(start, 256).to_pydict(), f"MTEB data: {name}")

    expected = defaultdict(dict)
    for row in tables["qrels"].to_pylist():
        expected[row["query-id"]][row["corpus-id"]] = row["score"]
    check(data["relevant_docs"] == expected, "MTEB changed explicit judgments")

    # For the 172 queries without judged negatives, only the ideal ranking is available.
    rankings, reference = {}, {}
    for i, (qid, judgments) in enumerate(expected.items()):
        positives = [d for d, score in judgments.items() if score == 1]
        negatives = [d for d, score in judgments.items() if score == 0]
        offset = i % 2 if negatives else 0
        order = negatives[:offset] + positives + negatives[offset:]
        rankings[qid] = {doc: float(100 - j) for j, doc in enumerate(order[:50])}
        reference[qid] = (offset, len(positives))
    scores = calculate_retrieval_scores(rankings, data["relevant_docs"], [10, 50])
    check(scores.all_scores.keys() == expected.keys(), "Missing MTEB scores")
    for qid, (offset, n) in reference.items():
        for k in (10, 50):
            hits = min(n, k - offset)
            ideal = sum(1 / math.log2(j + 2) for j in range(min(n, k)))
            dcg = sum(1 / math.log2(j + 2 + offset) for j in range(hits))
            for key, value in [(f"recall_{k}", hits / n), (f"ndcg_cut_{k}", dcg / ideal)]:
                check(math.isclose(scores.all_scores[qid][key], value, abs_tol=1e-10),
                      f"Unexpected {key} on {qid}")
    print(f"MTEB {version('mteb')}, datasets {version('datasets')}: all fields and "
          f"{len(reference) * 4} reference scores verified")


def pack(folder, target):
    """Include only the six release files and use reproducible ZIP headers."""
    target.parent.mkdir(parents=True, exist_ok=True)
    names = [f"{RELEASE.name}/{name}" for name in [*FILES, "manifest.json"]]
    with TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / target.name
        with ZipFile(archive, "w") as z:
            for name in names:
                info = ZipInfo(name)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                z.writestr(info, (folder / name.split("/", 1)[1]).read_bytes())
        with ZipFile(archive) as z:
            check(z.namelist() == names and z.testzip() is None, "Invalid release ZIP")
        if target.exists():
            check(fingerprint(archive) == fingerprint(target), "Choose a new ZIP path")
        else:
            archive.rename(target)
    print(target, fingerprint(target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, metavar="SOURCE_ZIP", help="Build in a new --output directory")
    parser.add_argument("--output", type=Path, default=RELEASE, help="Directory to verify or create")
    parser.add_argument("--mteb", action="store_true", help="Also check the MTEB loader and metrics")
    parser.add_argument("--zip", type=Path, help="Write a verified release archive")
    args = parser.parse_args()
    if args.build:
        build(args.build, args.output)
    tables, witnesses = verify(args.output)
    print(COUNTS, "confirmed transitions:", len(witnesses))
    if args.mteb:
        check_mteb(args.output, tables)
    if args.zip:
        pack(args.output, args.zip)


if __name__ == "__main__":
    main()
