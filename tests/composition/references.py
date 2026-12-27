"""Small independent scoring references for composition tests only."""
import numpy as np


def reference_candidates(tree, similarities, candidates):
    """Combine candidate dictionaries without the production masks or score arrays."""
    op = tree['op']
    if op == 'ATOM':
        text = tree['text']
        return {i: similarities[text][i] for i in candidates[text]}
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
        return similarities[node['text']][document]
    left = reference_score(node['left'], similarities, document)
    right = reference_score(node['right'], similarities, document)
    if op == 'AND':
        return left + right
    if op == 'OR':
        return max(left, right)
    return left - right


def itlr_scores(node, similarities):
    """Independently evaluate the source AST, including original NOT scopes."""
    op = node['op']
    if op == 'ATOM':
        return similarities[node['atom']]
    if op == 'NOT':
        return 1.0 - itlr_scores(node['arg'], similarities)
    left = itlr_scores(node['left'], similarities)
    right = itlr_scores(node['right'], similarities)
    return left * right if op == 'AND' else left + right


def dense_lao_scores(query, documents):
    """Dense evaluation of an already compiled sparse query."""
    scores = np.zeros(documents.shape[0], dtype=np.float64)
    indices = sorted({i for key in query for i in key})
    columns = dict(zip(indices, documents[:, indices].toarray().T, strict=True))
    for key, weight in sorted(query.items()):
        product = np.prod([columns[i] for i in key], axis=0)
        scores += weight * (np.sqrt(product) if len(key) > 1 else product)
    return scores
