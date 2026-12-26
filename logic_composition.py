"""Text-only parsing and retrieval operators for the frozen Chinese queries.

No metadata, AST annotations, qrels, corpus facts or entity bindings are inputs.
The grammar deliberately rejects unsupported wording instead of guessing.
"""
from __future__ import annotations

import re
import numpy as np

from zhquest.methods.composition.booldecomposed import compose, raw_scores


def atom(text):
    return {"op": "ATOM", "text": text}


def binary(op, left, right):
    return {"op": op, "left": left, "right": right}


def parse_query(text):
    """Parse only the surface syntax of canonical queries (not query IDs)."""
    parts = re.findall(r"“([^“”]+)”", text)
    if not parts:
        match = re.fullmatch(r"查找(.+)的电影。", text)
        if not match or any(x in text for x in ["满足", "“", "”"]):
            raise ValueError(f"Unsupported atomic query: {text}")
        return atom(match[1])
    iterator = iter(range(len(parts)))
    skeleton = re.sub(r"“[^“”]+”", lambda _: "{" + str(next(iterator)) + "}", text)
    a = [atom(p) for p in parts]
    patterns = {
        "查找同时满足{0}和{1}的电影。": lambda: binary("AND", a[0], a[1]),
        "查找满足{0}或{1}至少一项的电影。": lambda: binary("OR", a[0], a[1]),
        "查找满足{0}但不满足{1}的电影。": lambda: binary("DIFF", a[0], a[1]),
        "查找同时满足{0}{1}和{2}的电影。": lambda: binary("AND", binary("AND", a[0], a[1]), a[2]),
        "查找满足{0}{1}或{2}至少一项的电影。": lambda: binary("OR", binary("OR", a[0], a[1]), a[2]),
        "查找同时满足{0}和{1}，但不满足{2}的电影。": lambda: binary("DIFF", binary("AND", a[0], a[1]), a[2]),
        "查找满足{0}或{1}，但不满足{2}的电影。": lambda: binary("DIFF", binary("OR", a[0], a[1]), a[2]),
        "查找满足{0}，但既不满足{1}也不满足{2}的电影。": lambda: binary("DIFF", a[0], binary("OR", a[1], a[2])),
        "查找满足{0}，但不同时满足{1}和{2}的电影。": lambda: binary("DIFF", a[0], binary("AND", a[1], a[2])),
        "查找同时满足{0}和{1}，或者满足{2}的电影。": lambda: binary("OR", binary("AND", a[0], a[1]), a[2]),
        "查找满足{0}，并且还满足{1}或{2}至少一项的电影。": lambda: binary("AND", a[0], binary("OR", a[1], a[2])),
    }
    if skeleton not in patterns:
        raise ValueError(f"Unsupported query syntax: {skeleton}")
    return patterns[skeleton]()


def leaves(tree):
    if tree["op"] == "ATOM":
        return [tree["text"]]
    return leaves(tree["left"]) + leaves(tree["right"])


def atomic_query(predicate):
    return f"查找{predicate}的电影。"


def trap_text(tree):
    """Positive description of the entire excluded subtree; never split NOT(AND)."""
    if tree["op"] == "ATOM":
        return tree["text"] + "的电影"
    left, right = tree["left"], tree["right"]
    if left["op"] != "ATOM" or right["op"] != "ATOM":
        raise ValueError("Trap grammar only supports atomic or two-atom exclusions")
    a, b = left["text"], right["text"]
    if tree["op"] == "AND":
        return f"同时满足“{a}”和“{b}”的电影"
    if tree["op"] == "OR":
        return f"满足“{a}”或“{b}”至少一项的电影"
    raise ValueError("Unsupported negative subtree")


def truth(tree, values):
    if tree["op"] == "ATOM":
        return values[tree["text"]]
    left, right = truth(tree["left"], values), truth(tree["right"], values)
    return {"AND": left and right, "OR": left or right, "DIFF": left and not right}[tree["op"]]


def stable_order(scores):
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    return np.lexsort((np.arange(len(scores)), -scores))
