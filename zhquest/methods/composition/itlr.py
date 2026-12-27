"""ITLR on the original C-SCIR AST with raw full-corpus cosines (ACL 2025 §2)."""
import json

from zhquest.data.annotations import atoms
from ..retrieval.core import rank_rows


def score(tree, similarities):
    """Boolean rewrites such as De Morgan's laws can change these numerical scores."""
    op = tree["op"]
    if op == "ATOM":
        return similarities[tree["text"]]
    if op == "NOT":
        return 1 - score(tree["arg"], similarities)
    a, b = score(tree["left"], similarities), score(tree["right"], similarities)
    if op == "AND":
        return a * b
    if op == "OR":
        return a + b
    raise ValueError(f"Unsupported ITLR operator: {op}")


def formula(tree):
    """Readable diagnostic only. Scoring consumes the original AST directly."""
    op = tree["op"]
    if op == "ATOM":
        return json.dumps(tree["text"], ensure_ascii=False)
    if op == "NOT":
        return f"NOT ({formula(tree['arg'])})"
    return f"({formula(tree['left'])} {op} {formula(tree['right'])})"


def make_plans(queries, annotations):
    plans = []
    for query in queries:
        ast = annotations[query["id"]]
        plans.append({"query_id": query["id"], "query_text": query["text"],
                      "atoms": dict(atoms(ast)), "ast": ast, "formula": formula(ast)})
    return plans


def score_queries(plans, similarities, document_count, k):
    rows = (score(item["ast"], similarities) for item in plans)
    return rank_rows(rows, len(plans), document_count, k)
