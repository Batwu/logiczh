#!/usr/bin/env python3
"""Audit completed ZhQuest 3.4 Base rankings and publish one comparison."""

import json
import math

import numpy as np
import pyarrow.parquet as pq

from zhquest.data.dataset import load_dataset
from zhquest.io import atomic_json, digest
from zhquest.methods.config import DEFAULT_CONFIG, EXTENDED_CONFIG, ROOT, load_config
from zhquest.evaluation.grouping import evaluate
from zhquest.evaluation.metrics import METRICS
from zhquest.evaluation.reports import percentage_score, write_csv


OUTPUT = ROOT / "results/zhquest-3.4-base-unified-v2"
IMPORTED_QWEN = "results/zhquest-3.4-qwen-cuda-4b-b2-8b-b1-v2"
DATASET_FIELDS = ("dataset_sha256", "corpus_count", "query_count", "qrel_count")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_source(source, reference, dataset):
    recorded = read_json(source / "dataset.json")
    for key in DATASET_FIELDS:
        if recorded.get(key) != dataset[key]:
            raise ValueError(f"{source}: dataset {key} mismatch")
    if recorded.get("manifest") != dataset["manifest"]:
        raise ValueError(f"{source}: dataset manifest mismatch")
    config = read_json(source / "config.json")
    for key in ("top_k", "document_format", "encoding_version"):
        if config.get(key) != reference[key]:
            raise ValueError(f"{source}: incompatible {key}")
    return config


def model_settings(spec):
    return {key: value for key, value in (spec or {}).items() if key != "batch_size"}


def checked_ranks(path, query_ids, doc_ids, k, *, positive_only=False):
    queries = {qid: i for i, qid in enumerate(query_ids)}
    documents = {did: i for i, did in enumerate(doc_ids)}
    counts = dict.fromkeys(query_ids, k)
    if positive_only:
        states = pq.read_table(path.with_name("queries.parquet")).to_pylist()
        counts = {row["query_id"]: row["returned_count"] for row in states}
        if (len(states) != len(queries) or counts.keys() != queries.keys()
                or any(row["requested_k"] != k or not 0 <= row["returned_count"] <= k for row in states)):
            raise ValueError(f"{path}: invalid sparse result counts")
    seen = {qid for qid, count in counts.items() if count == 0}
    ranks = [[] for _ in query_ids] if positive_only else np.empty((len(query_ids), k), dtype=np.int32)
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != sum(counts.values()):
        raise ValueError(f"{path}: incorrect ranking row count")
    expected_ranks = list(range(1, k + 1))
    for group in range(parquet.num_row_groups):
        table = parquet.read_row_group(group, columns=["query_id", "corpus_id", "rank", "score"])
        qids, docs, positions, scores = (column.to_pylist() for column in table.columns)
        start = 0
        while start < len(qids):
            qid = qids[start]
            count = counts.get(qid, 0)
            end = start + count
            ranked_docs = docs[start:end]
            values = scores[start:end]
            if (qid not in queries or qid in seen or any(x != qid for x in qids[start:end])
                    or positions[start:end] != expected_ranks[:count] or len(set(ranked_docs)) != count
                    or any(did not in documents for did in ranked_docs)
                    or any(v is None or not math.isfinite(v) or (positive_only and v <= 0) for v in values)
                    or any(a < b for a, b in zip(values, values[1:]))):
                raise ValueError(f"{path}: invalid ranking for {qid}")
            ranks[queries[qid]] = [documents[did] for did in ranked_docs]
            seen.add(qid)
            start = end
    if seen != queries.keys():
        raise ValueError(f"{path}: query coverage mismatch")
    return ranks


def verify_metrics(path, recorded, recomputed):
    groups = {row["group"]: row for row in recorded}
    if len(groups) != len(recorded) or set(groups) != {row["group"] for row in recomputed}:
        raise ValueError(f"{path}: invalid metric groups")
    # Pre-PairAcc summaries can still be audited and extended from their saved ranks.
    has_pairs = any("pair_acc_at_50" in r or "pair_query_count" in r or "document_pair_count" in r for r in recorded)
    for row in recomputed:
        old = groups[row["group"]]
        if old["query_count"] != row["query_count"]:
            raise ValueError(f"{path}: query count mismatch for {row['group']}")
        if has_pairs and any(old.get(key) != row.get(key) for key in ("pair_query_count", "document_pair_count")):
            raise ValueError(f"{path}: pair count mismatch for {row['group']}")
        for key in METRICS:
            if key == "pair_acc_at_50" and not has_pairs:
                continue
            value = old.get(key)
            if row[key] is None and key in old and value is None:
                continue
            if row[key] is None or not isinstance(value, (int, float)) or not math.isclose(value, row[key], abs_tol=1e-10, rel_tol=0):
                raise ValueError(f"{path}: {key} mismatch for {row['group']}")


def summarize(output=OUTPUT):
    original, extended = map(load_config, (DEFAULT_CONFIG, EXTENDED_CONFIG))
    data = load_dataset(original)
    corpus, queries, dataset = data.corpus, data.queries, data.summary
    doc_ids = [row["id"] for row in corpus]
    query_ids = [row["id"] for row in queries]
    k = original["top_k"]
    completed = {}
    sources = ((original, original["output_dir"]), (original, IMPORTED_QWEN),
               (extended, extended["output_dir"]))
    for expected, directory in sources:
        source = ROOT / directory
        systems = [name for name in expected["systems"] if (source / name / "metrics.json").is_file()]
        if not systems:
            continue
        config = verify_source(source, original, dataset)
        for name in systems:
            path = source / name / "metrics.json"
            result = read_json(path)
            if (result.get("system") != name or name not in config["systems"]
                    or model_settings(config["models"].get(name)) != model_settings(extended["models"].get(name))
                    or (name == "bm25" and config["bm25"] != original["bm25"])):
                raise ValueError(f"{path}: Base configuration mismatch")
            positive_only = name == "bge-m3-sparse" or (name == "bm25" and result["details"].get("positive_only", False))
            ranks = checked_ranks(path.with_name("ranking.parquet"), query_ids, doc_ids, k,
                                  positive_only=positive_only)
            _, summary = evaluate(ranks, doc_ids, queries, data.labels.positive, data.metadata, requested_k=k,
                                  negatives=data.labels.negative)
            verify_metrics(path, result["summary"], summary)
            details = result["details"]
            model = details.get("model", {})
            previous = completed.get(name)
            provenance = (previous["validated_sources"] if previous else []) + [{
                "experiment": expected["experiment_id"],
                "metrics": str(path.relative_to(ROOT)),
                "model_revision": model.get("revision"),
                "device": details.get("device"),
                "dtype": details.get("dtype"),
                "configured_batch_size": config["models"].get(name, {}).get("batch_size"),
                "document_initial_batch_size": details.get("document_encoding", {}).get("initial_batch_size"),
            }]
            completed[name] = {"summary": summary, "experiment": expected["experiment_id"],
                               "model_id": model.get("model_id", name), "revision": model.get("revision", ""),
                               "input_limit": details.get("max_length") or "全文", "validated_sources": provenance}
            print(f"{name}: verified {len(query_ids)} queries × Top-{k} ({source.name})", flush=True)
    if not completed:
        raise ValueError("No completed Base results found")

    pending = [name for name in extended["systems"] if name not in completed]
    rows = []
    for name in extended["systems"]:
        if name not in completed:
            continue
        record = completed[name]
        rows.extend({"system": name, "experiment": record["experiment"], "model_id": record["model_id"],
                     "revision": record["revision"], "input_limit": record["input_limit"], **row,
                     **{key: percentage_score(row[key]) for key in METRICS}}
                    for row in record["summary"])
    headings = ["nDCG@10", "nDCG@50", "Recall@10", "Recall@50", "PairAcc@50",
                "MRR@10", "MAP@100", "Recall@100", "Recall@1000"]
    lines = ["# ZhQuest 3.4 Base 统一对比", "",
             f"同一冻结语料（{len(doc_ids):,} 篇）、主查询（{len(query_ids):,} 条）、显式 qrels（{dataset['qrel_count']:,} 条）。",
             f"从 Top-{k:,} 排名复算适用指标并核对所有分组。PairAcc@50 仅按有显式正负例的查询等权平均，未标注文档不参与配对。",
             "指标以百分制展示，四舍五入保留两位小数。", "",
             "| 方法 | 输入上限 | 配对查询数 | " + " | ".join(headings) + " |",
             "|---|---|---:|" + "---:|" * len(headings)]
    for row in rows:
        if row["group"] == "overall":
            lines.append(f"| {row['system']} | {row['input_limit']} | {row['pair_query_count']} | "
                         + " | ".join(str(row[key]) for key in METRICS) + " |")
    lines += ["", "尚无全量结果：" + ("、".join(pending) if pending else "无"), "",
              "同一系统若有多个已核验来源，按扩展目录、导入的 CUDA 目录、原始目录的顺序选取。"
              "分组指标及所用来源见 comparison.csv，全部已核验来源见 audit.json。", ""]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "comparison.csv", rows)
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    atomic_json(output / "audit.json", {**{key: dataset[key] for key in DATASET_FIELDS},
                                        "query_ids_sha256": digest(query_ids), "top_k": k,
                                        "metrics": list(METRICS), "pending": pending, "completed": completed})
    print(f"Published {len(completed)} completed Base systems to {output}", flush=True)


if __name__ == "__main__":
    summarize()
