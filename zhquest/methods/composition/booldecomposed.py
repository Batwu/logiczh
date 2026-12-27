"""BoolDecomposed over top-2k atom sets and full-corpus similarities."""
from typing import NamedTuple

import numpy as np

from ..encoding import top_indices


class Candidates(NamedTuple):
    mask: np.ndarray
    scores: np.ndarray
    before_diff: "Candidates | None" = None


def compose(tree, scores, masks, *, unmasked=False):
    """Keep all intermediate candidates. DIFF needs unmasked scores on the right."""
    op = tree["op"]
    if op == "ATOM":
        text = tree["text"]
        return Candidates(masks[text], scores[text])
    left = compose(tree["left"], scores, masks, unmasked=unmasked)
    right = compose(tree["right"], scores, masks, unmasked=unmasked or op == "DIFF")
    lm, ls = left.mask, left.scores
    rm, rs = right.mask, right.scores
    if op == "AND":
        return Candidates(lm & rm, ls + rs)
    if op == "OR":
        result = np.maximum(ls, rs)
        if not unmasked:
            result[lm & ~rm] = ls[lm & ~rm]
            result[rm & ~lm] = rs[rm & ~lm]
        return Candidates(lm | rm, result)
    if op == "DIFF":
        return Candidates(lm & ~rm, ls - rs, left)
    raise ValueError(op)


def build_masks(similarities, atom_k):
    masks = {}
    for term, scores in similarities.items():
        mask = np.zeros(len(scores), dtype=bool)
        mask[top_indices(scores, atom_k)] = True
        masks[term] = mask
    return masks


def rank_candidates(eligible, scores, k):
    candidates = np.flatnonzero(eligible)
    return candidates[top_indices(scores[candidates], k)]


def score_queries(trees, similarities, selected, doc_ids, k):
    atom_k = min(2 * k, len(doc_ids))
    masks = build_masks(similarities, atom_k)
    ranks, top_scores, diagnostics = [], [], []
    for query in selected:
        qid = query['id']
        tree = trees[qid]
        eligible, scores, left = compose(tree, similarities, masks)
        order = rank_candidates(eligible, scores, k)
        ranks.append(order)
        top_scores.append(scores[order])
        row = {'query_id': qid, 'eligible_candidates': int(eligible.sum()), 'returned_count': len(order),
               'removed_by_difference': 0, 'removed_ids': [], 'difference_changes_order': False}
        if left is not None:
            removed = np.flatnonzero(left.mask & ~eligible)
            row.update(removed_by_difference=len(removed),
                       removed_ids=[doc_ids[i] for i in removed],
                       difference_changes_order=not np.array_equal(rank_candidates(eligible, left.scores, k), order))
        diagnostics.append(row)
    return ranks, top_scores, diagnostics
