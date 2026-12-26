"""Preserve the annotated AST. Only set-based operators need a difference view."""
from functools import reduce


def has_not(node):
    if node["op"] == "ATOM":
        return False
    return node["op"] == "NOT" or has_not(node["left"]) or has_not(node["right"])


def atoms(node):
    if node["op"] == "ATOM":
        yield node["atom"], node["text"]
    elif node["op"] == "NOT":
        yield from atoms(node["arg"])
    else:
        yield from atoms(node["left"])
        yield from atoms(node["right"])


def _binary(op, left, right):
    return {"op": op, "left": left, "right": right}


def conjuncts(node):
    """Flatten consecutive ANDs while keeping every other subtree intact."""
    if node["op"] == "AND":
        yield from conjuncts(node["left"])
        yield from conjuncts(node["right"])
    else:
        yield node


def _set_expression(node):
    """Return (is_negated, positive expression) for the 3.4 template grammar."""
    op = node["op"]
    if op == "ATOM":
        return False, {"op": op, "text": node["text"]}
    if op == "NOT":
        negated, expr = _set_expression(node["arg"])
        return not negated, expr
    if op == "OR":
        neg_l, left = _set_expression(node["left"])
        neg_r, right = _set_expression(node["right"])
        if neg_l != neg_r:
            raise ValueError("Mixed positive/negative OR outside the ZhQuest 3.4 templates")
        # Q10 excludes the intersection, not the union.
        return neg_l, _binary("AND" if neg_l else "OR", left, right)
    if op != "AND":
        raise ValueError(f"Unsupported operator: {op}")
    positives, exclusions = [], []
    for child in conjuncts(node):
        negative, expression = _set_expression(child)
        (exclusions if negative else positives).append(expression)
    # Q7 intersects the positive atoms first. Q9 excludes both atoms together.
    left = reduce(lambda a, b: _binary("AND", a, b), positives) if positives else None
    if not exclusions:
        return False, left
    right = reduce(lambda a, b: _binary("OR", a, b), exclusions)
    if not positives:
        return True, right
    return False, _binary("DIFF", left, right)


def set_trees(queries, annotations):
    trees = {}
    for query in queries:
        qid = query["id"]
        negative, tree = _set_expression(annotations[qid])
        if negative:
            raise ValueError(f"{qid}: set difference requires a positive operand")
        trees[qid] = tree
    return trees


def depth(node):
    """Number of operator levels on the longest path to an atom."""
    if node["op"] == "ATOM":
        return 0
    if node["op"] == "NOT":
        return 1 + depth(node["arg"])
    return 1 + max(depth(node["left"]), depth(node["right"]))


def terms(tree):
    """Leaf texts in a binary set-expression tree after NOT normalization."""
    return [tree['text']] if tree['op'] == 'ATOM' else terms(tree['left']) + terms(tree['right'])
