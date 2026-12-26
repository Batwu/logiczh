"""Read a pinned four-table release. Ordinary queries expose only id and text."""
import json
import logging

from zhquest.contracts import Dataset
from zhquest.data.annotations import depth, has_not
from zhquest.data.validation import ROOT, read_release
from zhquest.io import digest, file_sha


def load_dataset(config, *, annotated=False) -> Dataset:
    folder = ROOT / config["data_dir"]
    sha = file_sha(folder / "manifest.json")
    if sha != config["dataset_sha256"]:
        raise ValueError(f"{folder}: dataset manifest fingerprint mismatch")
    manifest, tables, labels = read_release(folder)
    corpus = sorted(tables["corpus"].to_pylist(), key=lambda r: r["id"])
    queries, metadata = [], {}
    annotations = {} if annotated else None
    for row in sorted(tables["queries"].to_pylist(), key=lambda r: r["id"]):
        qid = row["id"]
        ast = json.loads(row["ast_json"])
        queries.append({"id": qid, "text": row["text"]})
        metadata[qid] = {"template_id": row["template_id"], "domain": row["domain"],
                         "has_not": has_not(ast), "depth": depth(ast)}
        if annotated:
            annotations[qid] = ast
    summary = {
        "dataset_sha256": sha, "manifest": manifest,
        "corpus_count": len(corpus), "query_count": len(queries), "qrel_count": len(tables["qrels"]),
        "positive_count": sum(map(len, labels.positive.values())),
        "negative_count": sum(map(len, labels.negative.values())),
        "pair_count": len(labels.pairs), "witness_count": len(labels.witnesses),
        "corpus_ids_sha256": digest([d["id"] for d in corpus]),
        "query_ids_sha256": digest([q["id"] for q in queries]),
    }
    logging.getLogger(__name__).info("ZhQuest %s verified: %d documents, %d queries, %d positives, %d negatives",
        manifest["dataset_version"], len(corpus), len(queries), summary["positive_count"], summary["negative_count"])
    return Dataset(corpus, queries, metadata, labels, summary, annotations)
