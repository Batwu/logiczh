"""Query-weighted summaries and an equal-weight mean over represented templates."""
from collections import defaultdict
from statistics import fmean

from .metrics import METRICS, metrics_for_ranking


def mean(values):
    present = [v for v in values if v is not None]
    return fmean(present) if present else None


def pair_counts(rows):
    return {"pair_query_count": sum(r["pair_acc_at_50"] is not None for r in rows),
            "document_pair_count": sum(r["document_pair_count"] for r in rows)}


def summarize(rows):
    groups = defaultdict(list)
    templates = sorted({r["template_id"] for r in rows}, key=lambda t: int(t[1:]))
    for row in rows:
        template = row["template_id"]
        for name in ("overall", "atomic_Q1" if template == "Q1" else "compositional_Q2_Q12",
                     "with_negation" if row["has_not"] else "without_negation", row["domain"], template):
            groups[name].append(row)
        if "depth" in row:
            groups[f"depth_{row['depth']}"].append(row)
    summary = [{"group": key, "query_count": len(group), **pair_counts(group),
                **{m: mean(row[m] for row in group) for m in METRICS}} for key, group in groups.items()]
    by_template = [r for r in summary if r["group"] in templates]
    suffix = "Q1_Q12" if len(templates) == 12 else "_".join(templates)
    summary.append({"group": "template_macro_" + suffix, "query_count": len(rows), **pair_counts(rows),
                    **{m: mean(r[m] for r in by_template) for m in METRICS}})
    return summary


def evaluate(ranks, doc_ids, queries, gold, metadata, requested_k=1000, *, negatives=None):
    """In-memory adapter used by the independent Base ranking audit."""
    rows = []
    for query, indices in zip(queries, ranks, strict=True):
        qid = query["id"]
        rows.append({"query_id": qid, **metadata[qid], "gold_count": len(gold[qid]),
                     **metrics_for_ranking([doc_ids[i] for i in indices], gold[qid], requested_k,
                                           negatives=negatives.get(qid, ()) if negatives is not None else ())})
    return rows, summarize(rows)
