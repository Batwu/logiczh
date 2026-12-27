"""ITLR on the original C-SCIR AST with raw full-corpus cosines (ACL 2025 §2)."""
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


def score_queries(trees, similarities, document_count, k):
    rows = (score(tree, similarities) for tree in trees.values())
    return rank_rows(rows, len(trees), document_count, k)
