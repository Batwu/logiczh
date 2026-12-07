#!/usr/bin/env python3
"""Gold-size-aware retrieval metrics and FollowIR p-MRR on logical contrasts.

Post-hoc evaluation only. Frozen encoder outputs and original reports are kept.
Full ranks are reconstructed on CPU and checked against every stored top-1000
prefix; no embedding model is loaded. A qrel's absence is never a witness of
nonrelevance. Witness-supported negatives follow from positive query labels and
the truth tables of their ASTs, conditional on those provisional labels.
"""
import argparse
import copy
import itertools
import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import run_experiment as base

PROTOCOL = {
    "version": "gold-aware-logic-v1",
    "primary_retrieval": ["ndcg_at_10", "recall_at_20", "recall_at_50"],
    "secondary_retrieval": ["ndcg_at_5", "ndcg_at_20", "recall_at_10", "recall_at_100", "map_at_50", "r_precision", "mrr_at_10"],
    "logic": "FollowIR p-MRR formula; symmetric relevance directions; pair macro; full corpus ranks",
    "logic_main_cohort": "positive-Gold/AST-witness-supported nonrelevance; labels remain provisional",
    "logic_diagnostic_cohort": "Gold set difference, without asserting confirmed negative labels",
    "sources": ["https://arxiv.org/html/2403.15246v3#S3.SS1", "https://arxiv.org/abs/2501.19264",
                "https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html"],
    "limitations": ["Post-hoc metric protocol, with no model/hyperparameter changes",
                    "Incomplete model-annotated Gold; unjudged scored zero for conventional metrics only",
                    "Witness support is logical support from provisional positive labels, not human adjudication",
                    "Group macro is an additional aggregation; pair macro follows the paired-query evaluation unit"],
}
METRIC_NAMES = ["ndcg_at_5", "ndcg_at_10", "ndcg_at_20", "recall_at_10", "recall_at_20", "recall_at_50",
                "recall_at_100", "map_at_50", "r_precision", "mrr_at_10"]
GOLD_BINS = [("5-10", 5, 10), ("11-20", 11, 20), ("21-30", 21, 30), ("31-40", 31, 40), ("41-50", 41, 50)]


def standard_metrics(ranking, gold):
    r = len(gold)
    if r == 0:
        raise ValueError("Undefined metrics for empty Gold")
    gains = np.asarray([int(doc in gold) for doc in ranking], dtype=np.float64)
    result = {}
    for k in [5, 10, 20]:
        dcg = sum(gains[i] / math.log2(i + 2) for i in range(min(k, len(gains))))
        ideal = sum(1 / math.log2(i + 2) for i in range(min(k, r)))
        result[f"ndcg_at_{k}"] = dcg / ideal
    for k in [10, 20, 50, 100]:
        result[f"recall_at_{k}"] = float(gains[:k].sum()) / r
    hits, ap = 0, 0.0
    for i, gain in enumerate(gains[:50], 1):
        if gain:
            hits += 1
            ap += hits / i
    result["map_at_50"] = ap / r
    result["r_precision"] = float(gains[:r].sum()) / r
    first = next((i for i, value in enumerate(gains[:10], 1) if value), None)
    result["mrr_at_10"] = 1 / first if first else 0.0
    return result


def ast_atoms(ast):
    if ast["op"] == "ATOM":
        return {ast["atom"]}
    return ast_atoms(ast["left"]) | ast_atoms(ast["right"])


def ast_truth(ast, values):
    op = ast["op"]
    if op == "ATOM":
        return values[ast["atom"]]
    left, right = ast_truth(ast["left"], values), ast_truth(ast["right"], values)
    if op == "AND":
        return left and right
    if op == "OR":
        return left or right
    if op == "DIFF":
        return left and not right
    raise ValueError(f"Unsupported AST operator: {op}")


def truth_mask(ast, atoms):
    return sum(1 << i for i in range(1 << len(atoms))
               if ast_truth(ast, {atom: bool(i & (1 << j)) for j, atom in enumerate(atoms)}))


def paired_mrr(relevant_rank, nonrelevant_rank):
    """FollowIR Eq. 1, algebraically simplified; positive = correct demotion."""
    if relevant_rank < 1 or nonrelevant_rank < 1:
        raise ValueError("p-MRR requires positive exact ranks")
    return (nonrelevant_rank - relevant_rank) / max(relevant_rank, nonrelevant_rank)


def logic_evidence(metadata, pairs, gold):
    by_atomset = defaultdict(list)
    for qid, m in metadata.items():
        variables = frozenset(ast_atoms(m["ast"]))
        if variables != frozenset(m["atom_ids"]):
            raise ValueError("AST/metadata atom mismatch")
        by_atomset[variables].append(qid)
    grouped = defaultdict(list)
    for i, pair in enumerate(pairs):
        grouped[pair["contrast_group_id"]].append((i, pair))
    evidence, pair_info = [], []
    for group_id, group_pairs in grouped.items():
        atoms = sorted(set().union(*(ast_atoms(metadata[p[key]]["ast"]) for _, p in group_pairs for key in ["query_a", "query_b"])))
        if len(atoms) > 3:
            raise ValueError("Unexpected >3-atom group")
        universe = (1 << (1 << len(atoms))) - 1
        support_queries = []
        for n in range(1, len(atoms) + 1):
            for subset in itertools.combinations(atoms, n):
                support_queries.extend(by_atomset.get(frozenset(subset), []))
        masks = {qid: truth_mask(metadata[qid]["ast"], atoms) for qid in support_queries}
        witness_by_doc = defaultdict(list)
        for qid in support_queries:
            for doc in gold[qid]:
                witness_by_doc[doc].append(qid)
        for index, pair in group_pairs:
            a, b = pair["query_a"], pair["query_b"]
            if set(pair["a_only_gold"]) != gold[a] - gold[b] or set(pair["b_only_gold"]) != gold[b] - gold[a]:
                raise ValueError("operator_pairs differs from qrels")
            info = {"pair_id": index, "contrast_group_id": group_id, "query_a": a, "query_b": b,
                    "template_a": metadata[a]["template_id"], "template_b": metadata[b]["template_id"],
                    "direction_control": pair["same_template_direction_control"],
                    "pair_depends_on_inferred_false": metadata[a]["gold_depends_on_inferred_false"] or metadata[b]["gold_depends_on_inferred_false"]}
            pair_info.append(info)
            for rel, non in [(a, b), (b, a)]:
                for doc in sorted(gold[rel] - gold[non]):
                    positive_witnesses = sorted(witness_by_doc[doc])
                    feasible, clean = universe, universe
                    for qid in positive_witnesses:
                        feasible &= masks[qid]
                        if not metadata[qid]["gold_depends_on_inferred_false"]:
                            clean &= masks[qid]
                    supported = feasible != 0 and feasible & masks[non] == 0
                    clean_supported = (not info["pair_depends_on_inferred_false"] and clean != 0 and clean & masks[non] == 0)
                    if feasible == 0:
                        status = "contradictory_positive_witnesses"
                    elif supported:
                        status = "nonrelevance_entailed_by_positive_witnesses"
                    elif feasible & (universe ^ masks[non]) == 0:
                        status = "target_relevance_entailed_but_qrel_missing"
                    else:
                        status = "nonrelevance_unknown"
                    evidence.append({**info, "corpus_id": doc, "relevant_query": rel, "nonrelevant_query": non,
                                     "witness_supported": supported, "clean_witness_supported": clean_supported,
                                     "support_status": status, "positive_witness_query_ids": positive_witnesses})
    return sorted(pair_info, key=lambda r: r["pair_id"]), evidence


def read_saved_rankings(path, queries, doc_ids, depth):
    query_index = {q["id"]: i for i, q in enumerate(queries)}
    doc_index = {doc: i for i, doc in enumerate(doc_ids)}
    result = np.full((len(queries), depth), -1, dtype=np.int32)
    seen = set()
    file = pq.ParquetFile(path)
    for rg in range(file.num_row_groups):
        rows = file.read_row_group(rg).to_pylist()
        for start in range(0, len(rows), depth):
            chunk = rows[start:start + depth]
            qid = chunk[0]["query_id"]
            if qid in seen or len(chunk) != depth or any(r["query_id"] != qid for r in chunk):
                raise ValueError("Malformed saved ranking")
            seen.add(qid)
            result[query_index[qid]] = [doc_index[r["corpus_id"]] for r in chunk]
    if seen != set(query_index) or np.any(result < 0):
        raise ValueError("Incomplete saved rankings")
    return result


def full_contrast_ranks(system, config, source, output, corpus, queries, needed, saved):
    folder = source / system
    fingerprint = {"pipeline_sha256": base.file_sha(base.ROOT / "run_experiment.py"),
                   "config": config, "ranking_sha256": base.file_sha(folder / "ranking.parquet"),
                   "needed": base.digest({qid: sorted(docs) for qid, docs in needed.items()})}
    if system != "bm25":
        for kind in ["documents", "queries"]:
            fingerprint[kind + "_sha256"] = base.file_sha(folder / "embeddings" / f"{kind}.npy")
    key = base.digest(fingerprint)
    cache = output / system / "full_contrast_ranks.parquet"
    manifest_path = cache.with_suffix(".json")
    if cache.is_file() and manifest_path.is_file() and json.loads(manifest_path.read_text())["cache_key"] == key:
        rows = pq.read_table(cache).to_pylist()
        lookup = defaultdict(dict)
        for row in rows:
            lookup[row["query_id"]][row["corpus_id"]] = row["rank"]
        return lookup
    base.LOG.info("%s: reconstruct full corpus ranks on CPU (no model encoding)", system)
    if system == "bm25":
        full_config = copy.deepcopy(config)
        full_config["top_k"] = len(corpus)
        ranks, scores, _ = base.bm25_rank([r["title"] + "\n" + r["text"] for r in corpus], [r["text"] for r in queries], full_config, output)
    else:
        doc_vectors = np.load(folder / "embeddings/documents.npy", mmap_mode="r")
        query_vectors = np.load(folder / "embeddings/queries.npy", mmap_mode="r")
        ranks, scores = base.exact_dense_search(doc_vectors, query_vectors, len(corpus), config["query_block_size"])
    if not np.array_equal(ranks[:, :saved.shape[1]], saved):
        raise ValueError(f"Reconstructed ranks do not match every stored top-{saved.shape[1]} prefix: {system}")
    del scores
    doc_index = {r["id"]: i for i, r in enumerate(corpus)}
    lookup, rows = defaultdict(dict), []
    inverse = np.empty(len(corpus), dtype=np.int32)
    positions = np.arange(1, len(corpus) + 1, dtype=np.int32)
    for i, query in enumerate(queries):
        qid = query["id"]
        if qid not in needed:
            continue
        inverse[ranks[i]] = positions
        for doc in sorted(needed[qid]):
            rank = int(inverse[doc_index[doc]])
            lookup[qid][doc] = rank
            rows.append({"query_id": qid, "corpus_id": doc, "rank": rank})
    del ranks
    cache.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), cache, compression="zstd")
    base.atomic_json(manifest_path, {"cache_key": key, "fingerprint": fingerprint,
                                  "rank_depth": len(corpus), "all_saved_topk_prefixes_match": True})
    return lookup


def aggregate_queries(rows):
    groups = {"overall": rows, "atomic_Q1": [r for r in rows if r["template_id"] == "Q1"],
              "compositional_Q2_Q12": [r for r in rows if r["template_id"] != "Q1"],
              "depends_on_inferred_false": [r for r in rows if r["gold_depends_on_inferred_false"]],
              "without_inferred_false_dependency": [r for r in rows if not r["gold_depends_on_inferred_false"]]}
    for i in range(1, 13):
        groups[f"Q{i}"] = [r for r in rows if r["template_id"] == f"Q{i}"]
    for name, low, high in GOLD_BINS:
        groups["gold_" + name] = [r for r in rows if low <= r["gold_count"] <= high]
    result = [{"group": name, "query_count": len(values), **{m: float(np.mean([r[m] for r in values])) for m in METRIC_NAMES}}
              for name, values in groups.items() if values]
    templates = [r for r in result if r["group"] in {f"Q{i}" for i in range(1, 13)}]
    result.append({"group": "template_macro_Q1_Q12", "query_count": len(rows),
                   **{m: float(np.mean([r[m] for r in templates])) for m in METRIC_NAMES}})
    return result


def aggregate_logic(pair_rows):
    results = []
    for subset in ["all_contrasts", "operator_changes", "direction_controls"]:
        selected = [p for p in pair_rows if subset == "all_contrasts" or (subset == "direction_controls") == p["direction_control"]]
        for cohort in ["provisional_gold_difference", "witness_supported", "clean_witness_supported"]:
            eligible = [p for p in selected if p[cohort + "_count"] > 0]
            by_group = defaultdict(list)
            for p in eligible:
                by_group[p["contrast_group_id"]].append(p[cohort + "_pmrr"])
            transition_count = sum(p[cohort + "_count"] for p in selected)
            total = sum(p["provisional_gold_difference_count"] for p in selected)
            results.append({"pair_subset": subset, "cohort": cohort,
                            "pmrr_pair_macro_x100": 100 * float(np.mean([p[cohort + "_pmrr"] for p in eligible])) if eligible else None,
                            "pmrr_group_macro_x100": 100 * float(np.mean([np.mean(v) for v in by_group.values()])) if by_group else None,
                            "eligible_pairs": len(eligible), "candidate_pairs": len(selected), "eligible_groups": len(by_group),
                            "document_transitions": transition_count, "candidate_document_transitions": total,
                            "document_transition_coverage": transition_count / total if total else None})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiment.json")
    args = parser.parse_args()
    config = json.loads((base.ROOT / args.config).read_text())
    source = base.ROOT / config["output_dir"]
    output = source / "evaluation-gold-aware-v1"
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    corpus, queries, gold, metadata, dataset = base.prepare_dataset(config)
    doc_ids = [r["id"] for r in corpus]
    counts = sorted(map(len, gold.values()))
    gold_distribution = [{"gold_count_bin": name, "queries": sum(low <= n <= high for n in counts),
                          "fraction": sum(low <= n <= high for n in counts) / len(counts)} for name, low, high in GOLD_BINS]
    base.write_csv(output / "gold_distribution.csv", gold_distribution)
    base.atomic_json(output / "gold_distribution.json", {"bins": gold_distribution, "mean": float(np.mean(counts)),
            "median": float(np.median(counts)), "percentiles": {str(k): float(np.percentile(counts, k)) for k in [25, 75, 90, 95]},
            "recall_macro_ideal_ceilings": {str(k): float(np.mean([min(k, n) / n for n in counts])) for k in [10, 20, 50, 100]}})
    base.atomic_json(output / "protocol.json", {**PROTOCOL, "dataset_archive_sha256": dataset["archive_sha256"],
                       "full_rank_depth": len(corpus), "evaluator_sha256": base.file_sha(Path(__file__))})
    pairs = [json.loads(line) for line in (base.ROOT / config["data_dir"] / "metadata/operator_pairs.jsonl").read_text().splitlines()]
    pair_info, evidence = logic_evidence(metadata, pairs, gold)
    with (output / "logic_evidence.jsonl").open("w") as f:
        for row in evidence:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    base.atomic_json(output / "logic_evidence_summary.json", {"pairs": len(pairs), "groups": len({p["contrast_group_id"] for p in pairs}),
            "document_transitions": len(evidence), "support_status_counts": dict(Counter(r["support_status"] for r in evidence)),
            "clean_supported_transitions": sum(r["clean_witness_supported"] for r in evidence)})
    needed = defaultdict(set)
    for row in evidence:
        needed[row["relevant_query"]].add(row["corpus_id"])
        needed[row["nonrelevant_query"]].add(row["corpus_id"])
    all_standard, all_logic, mains = [], [], []
    for system in config["systems"]:
        folder = output / system
        folder.mkdir(exist_ok=True)
        if not (source / system / "metrics.json").exists():
            base.LOG.warning("Skipping incomplete system: %s", system)
            continue
        saved = read_saved_rankings(source / system / "ranking.parquet", queries, doc_ids, config["top_k"])
        per_query = []
        for i, query in enumerate(queries):
            qid = query["id"]
            row = {"query_id": qid, "template_id": metadata[qid]["template_id"], "gold_count": len(gold[qid]),
                   "gold_depends_on_inferred_false": metadata[qid]["gold_depends_on_inferred_false"]}
            row.update(standard_metrics([doc_ids[j] for j in saved[i, :100]], gold[qid]))
            per_query.append(row)
        standard = aggregate_queries(per_query)
        old = json.loads((source / system / "metrics.json").read_text())
        overall = next(s for s in standard if s["group"] == "overall")
        previous = next(s for s in old["summary"] if s["group"] == "overall")
        if abs(overall["ndcg_at_10"] - previous["ndcg_at_10"]) > 1e-12:
            raise ValueError("nDCG@10 regression against original report")
        ranks = full_contrast_ranks(system, config, source, output, corpus, queries, needed, saved)
        scores_by_pair = defaultdict(lambda: defaultdict(list))
        transitions = []
        for row in evidence:
            rel_rank = ranks[row["relevant_query"]][row["corpus_id"]]
            non_rank = ranks[row["nonrelevant_query"]][row["corpus_id"]]
            value = paired_mrr(rel_rank, non_rank)
            bucket = scores_by_pair[row["pair_id"]]
            bucket["provisional_gold_difference"].append(value)
            if row["witness_supported"]:
                bucket["witness_supported"].append(value)
            if row["clean_witness_supported"]:
                bucket["clean_witness_supported"].append(value)
            transitions.append({k: v for k, v in row.items() if k != "positive_witness_query_ids"} | {
                               "relevant_rank": rel_rank, "nonrelevant_rank": non_rank, "pmrr": value})
        pair_rows = []
        for info in pair_info:
            row = dict(info)
            for cohort in ["provisional_gold_difference", "witness_supported", "clean_witness_supported"]:
                values = scores_by_pair[info["pair_id"]][cohort]
                row[cohort + "_count"] = len(values)
                row[cohort + "_pmrr"] = float(np.mean(values)) if values else None
            pair_rows.append(row)
        logic = aggregate_logic(pair_rows)
        base.write_csv(folder / "per_query.csv", per_query)
        base.write_csv(folder / "retrieval_summary.csv", standard)
        base.write_csv(folder / "logic_pairs.csv", pair_rows)
        base.write_csv(folder / "logic_summary.csv", logic)
        pq.write_table(pa.Table.from_pylist(transitions), folder / "logic_transitions.parquet", compression="zstd")
        base.atomic_json(folder / "metrics.json", {"system": system, "evaluated_at_utc": base.now(), "retrieval": standard,
            "logic": logic, "original_metrics_sha256": base.file_sha(source / system / "metrics.json"),
            "full_rank_prefix_verified": True, "logic_labels_are_provisional": True})
        all_standard.extend({"system": system, **r} for r in standard)
        all_logic.extend({"system": system, **r} for r in logic)
        supported = next(r for r in logic if r["pair_subset"] == "all_contrasts" and r["cohort"] == "witness_supported")
        provisional = next(r for r in logic if r["pair_subset"] == "all_contrasts" and r["cohort"] == "provisional_gold_difference")
        mains.append({"system": system, **overall, "pmrr_witness_x100": supported["pmrr_pair_macro_x100"],
                      "pmrr_gold_difference_x100": provisional["pmrr_pair_macro_x100"],
                      "logic_transition_coverage": supported["document_transition_coverage"]})
        base.LOG.info("%s: %s", system, mains[-1])
    base.write_csv(output / "retrieval_comparison.csv", all_standard)
    base.write_csv(output / "logic_comparison.csv", all_logic)
    base.write_csv(output / "main_comparison.csv", mains)
    lines = ["# Gold 数量感知评测与逻辑对照评测", "", "当前 Gold 未经完整人工审核，相关性结果均为候选实验结果。原版报告保持不变。", "",
             "| 方法 | nDCG@10 | nDCG@20 | Recall@20 | Recall@50 | p-MRR：证据子集 ×100 |", "|---|---:|---:|---:|---:|---:|"]
    for r in mains:
        p = f"{r['pmrr_witness_x100']:+.2f}" if r["pmrr_witness_x100"] is not None else "N/A"
        lines.append(f"| {r['system']} | {r['ndcg_at_10']:.4f} | {r['ndcg_at_20']:.4f} | {r['recall_at_20']:.4f} | {r['recall_at_50']:.4f} | {p} |")
    lines += ["", "p-MRR 使用全语料精确排名，遵循 FollowIR 的文档级公式，并对两种相关性变化方向作对称扩展，再按查询对宏平均。", "",
              "主列仅使用由已有正例查询和 AST 布尔逻辑支持的非相关转变；证据仍依赖当前模型 Gold，不能等同于人工确认。全部 Gold 差集的暂定结果、去掉 inferred-FALSE 依赖后的子集、覆盖率和对照组宏平均见 logic_comparison.csv。", "",
              "常规指标、12 个模板、Gold 数量分组及 R-precision/MAP@50 见 retrieval_comparison.csv。原 Recall@1000 仍保留在旧报告中用于召回诊断。", "",
              "来源：[FollowIR](https://arxiv.org/html/2403.15246v3#S3.SS1)、[mFollowIR](https://arxiv.org/abs/2501.19264)。"]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
