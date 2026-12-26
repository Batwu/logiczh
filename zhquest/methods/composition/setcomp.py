"""Original Set-Comp LSR variants and template contracts."""
import numpy as np
from scipy import sparse


# Upstream compute_top_term_pairs selects 3 * CPT_topkterms with the setting 5.
CPT_CODE_TERMS = 15

TEMPLATE_SHAPES = {
    'Q2': ('AND', 'ATOM', 'ATOM'),
    'Q3': ('OR', 'ATOM', 'ATOM'),
    'Q4': ('DIFF', 'ATOM', 'ATOM'),
    'Q8': ('DIFF', ('OR', 'ATOM', 'ATOM'), 'ATOM'),
    'Q9': ('DIFF', 'ATOM', ('OR', 'ATOM', 'ATOM')),
}


def tree_shape(tree):
    op = tree['op']
    if op == 'ATOM':
        return op
    return op, tree_shape(tree['left']), tree_shape(tree['right'])


def supported_queries(queries, metadata, trees):
    selected = []
    for query in queries:
        qid = query['id']
        template = metadata[qid]['template_id']
        expected = TEMPLATE_SHAPES.get(template)
        if expected is None:
            continue
        actual = tree_shape(trees[qid])
        if actual != expected:
            raise ValueError(f'{qid}: {template} expected tree shape {expected}, got {actual}')
        selected.append(query)
    return selected


def compose(tree, vectors, variant):
    op = tree['op']
    if op == 'ATOM':
        return vectors[tree['text']]
    if op == 'AND':
        raise ValueError('Intersection uses CPT scoring')
    left = compose(tree['left'], vectors, variant)
    right = compose(tree['right'], vectors, variant)
    if op == 'DIFF':
        if variant == 'alpha':
            return left - right
        # Keep right weights only where the positive side has no positive weight.
        right = right.tocoo()
        if not right.nnz:
            return left
        mask = ~np.isin(right.col, left.indices[left.data > 0])
        penalty = sparse.csr_matrix((right.data[mask], (right.row[mask], right.col[mask])), shape=left.shape)
        return left - penalty
    if op == 'OR':
        return left + right if variant == 'alpha' else left.maximum(right)
    raise ValueError(f'Unsupported operator: {op}')


def cpt_scores(left, right, square_root_docs, code_variant):
    # The dot product over all Cartesian pairs factors into two term-weighted sums.
    def factor(row):
        size = CPT_CODE_TERMS if code_variant else 5
        order = np.lexsort((row.indices, -row.data))[:size]
        weights = row.data[order] if code_variant else np.sqrt(row.data[order])
        return square_root_docs[:, row.indices[order]] @ weights

    return factor(left) * factor(right)


def explicit_cpt(left, right, square_root_docs, code_variant):
    """Independent direct Cartesian-pair sum for the smoke check."""
    def top(row):
        size = CPT_CODE_TERMS if code_variant else 5
        return sorted(zip(row.indices, row.data), key=lambda item: (-item[1], item[0]))[:size]

    result = np.zeros(square_root_docs.shape[0], dtype=np.float64)
    for i, a in top(left):
        column = square_root_docs[:, i].toarray().ravel().astype(np.float64)
        for j, b in top(right):
            weight = float(a) * float(b)
            result += (weight if code_variant else np.sqrt(weight)) * column * square_root_docs[:, j].toarray().ravel()
    return result


def linear_scores(queries, trees, vectors, variant, documents, transposed, smoke):
    roots = sparse.vstack([compose(trees[q["id"]], vectors, variant) for q in queries])
    for start in range(0, len(queries), 64):
        batch = roots[start:start + 64]
        scores = (batch @ transposed).toarray()
        for i, values in enumerate(scores):
            if smoke:
                row = batch[i]
                expected = documents[:, row.indices].toarray().astype(np.float64) @ row.data
                np.testing.assert_allclose(values, expected, rtol=3e-5, atol=3e-6)
            yield values


def intersection_scores(queries, trees, vectors, sqrt_docs, code_variant, smoke):
    for query in queries:
        tree = trees[query["id"]]
        left, right = (vectors[tree[side]["text"]] for side in ("left", "right"))
        values = cpt_scores(left, right, sqrt_docs, code_variant)
        if smoke:
            expected = explicit_cpt(left, right, sqrt_docs, code_variant)
            np.testing.assert_allclose(values, expected, rtol=3e-5, atol=3e-6)
        yield values
