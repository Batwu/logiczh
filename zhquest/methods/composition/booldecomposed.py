"""Set membership, dense scoring and reference checks for BoolDecomposed."""
import numpy as np

from ..encoding import top_indices


def compose(tree, scores, masks):
    """Return eligibility and scores for a recursively composed candidate list.

    Atoms have full-corpus cosine scores and finite top-2k membership masks.
    AND adds; OR maximizes scores of branches that retrieved the document.
    DIFF subtracts the excluded expression's unmasked dense score because
    surviving documents, by definition, are absent from its candidate list.
    No intermediate top-k truncation and no backfilling of rejected documents.
    """
    if tree["op"] == "ATOM":
        return masks[tree["text"]].copy(), scores[tree["text"]].copy()
    lm, ls = compose(tree["left"], scores, masks)
    rm, rs = compose(tree["right"], scores, masks)
    if tree["op"] == "AND":
        return lm & rm, ls + rs
    if tree["op"] == "OR":
        result = np.maximum(ls, rs)
        result[lm & ~rm] = ls[lm & ~rm]
        result[rm & ~lm] = rs[rm & ~lm]
        return lm | rm, result
    if tree["op"] == "DIFF":
        return lm & ~rm, ls - raw_scores(tree["right"], scores)
    raise ValueError(tree["op"])


def raw_scores(tree, scores):
    if tree["op"] == "ATOM":
        return scores[tree["text"]]
    a, b = raw_scores(tree["left"], scores), raw_scores(tree["right"], scores)
    if tree["op"] == "AND":
        return a + b
    if tree["op"] == "OR":
        return np.maximum(a, b)
    return a - b


def build_masks(similarities, atom_k):
    masks = {}
    for term, scores in similarities.items():
        mask = np.zeros(len(scores), dtype=bool)
        mask[top_indices(scores, atom_k)] = True
        masks[term] = mask
    return masks


def reference_candidates(tree, similarities, candidates):
    """Reference implementation with dictionaries and set membership, used by smoke runs."""
    op = tree['op']
    if op == 'ATOM':
        text = tree['text']
        return {i: float(similarities[text][i]) for i in candidates[text]}
    left = reference_candidates(tree['left'], similarities, candidates)
    right = reference_candidates(tree['right'], similarities, candidates)
    if op == 'AND':
        return {i: left[i] + right[i] for i in left.keys() & right.keys()}
    if op == 'OR':
        return {i: max(left[i], right[i]) if i in left and i in right else left.get(i, right.get(i))
                for i in left.keys() | right.keys()}
    return {i: left[i] - reference_score(tree['right'], similarities, i) for i in left.keys() - right.keys()}


def reference_score(node, similarities, document):
    op = node['op']
    if op == 'ATOM':
        return float(similarities[node['text']][document])
    left = reference_score(node['left'], similarities, document)
    right = reference_score(node['right'], similarities, document)
    if op == 'AND':
        return left + right
    if op == 'OR':
        return max(left, right)
    return left - right


def rank_candidates(eligible, scores, k):
    candidates = np.flatnonzero(eligible)
    return candidates[top_indices(scores[candidates], k)]


def score_queries(trees, similarities, selected, doc_ids, k, smoke):
    atom_k = min(2 * k, len(doc_ids))
    masks = build_masks(similarities, atom_k)
    if smoke:
        reference_atoms = {term: set(np.argsort(-row, kind='stable')[:atom_k]) for term, row in similarities.items()}
        for term, ids in reference_atoms.items():
            np.testing.assert_array_equal(np.flatnonzero(masks[term]), sorted(ids))
    ranks, top_scores, diagnostics = [], [], []
    for query in selected:
        qid = query['id']
        tree = trees[qid]
        eligible, scores = compose(tree, similarities, masks)
        order = rank_candidates(eligible, scores, k)
        if smoke:
            ref = reference_candidates(tree, similarities, reference_atoms)
            np.testing.assert_array_equal(np.flatnonzero(eligible), sorted(ref))
            np.testing.assert_allclose(scores[eligible], [ref[i] for i in sorted(ref)], rtol=0, atol=3e-7)
            sorted_ids = sorted(ref, key=lambda i: (-float(scores[i]), i))[:k]
            np.testing.assert_array_equal(order, sorted_ids)
        ranks.append(order)
        top_scores.append(scores[order])
        row = {'query_id': qid, 'eligible_candidates': int(eligible.sum()), 'returned_count': len(order),
               'removed_by_difference': 0, 'removed_ids': [], 'difference_changes_order': False}
        if tree['op'] == 'DIFF':
            before, left_scores = compose(tree['left'], similarities, masks)
            removed = np.flatnonzero(before & ~eligible)
            row.update(removed_by_difference=len(removed),
                       removed_ids=[doc_ids[i] for i in removed],
                       difference_changes_order=not np.array_equal(rank_candidates(eligible, left_scores, k), order))
        diagnostics.append(row)
    return ranks, top_scores, diagnostics
