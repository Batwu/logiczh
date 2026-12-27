"""Recursive Set-Comp adaptation with on-demand, high-order CSC features."""
from collections import defaultdict
from itertools import product
import logging
from math import prod, sqrt
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy import sparse

from zhquest.data.annotations import conjuncts
from ..encoding import top_indices
from ..vectors import read_documents

LOG = logging.getLogger(__name__)
# Upstream compute_top_term_pairs selects 3 * CPT_topkterms with the setting 5.
CPT_CODE_TERMS = 15


def _top_terms(vector):
    """Match code CPT's weight order and break ties by feature ID."""
    if len(vector) <= CPT_CODE_TERMS:
        return vector
    keys = sorted(vector, key=lambda key: (-vector[key], key))
    return {key: vector[key] for key in keys[:CPT_CODE_TERMS]}


def _cpt(operands):
    """Apply the square root to each Cartesian product before merging permutations."""
    result = defaultdict(float)
    for combination in product(*(_top_terms(row).items() for row in operands)):
        key = tuple(sorted(i for (i,), _ in combination))
        result[key] += sqrt(prod(weight for _, weight in combination))
    return dict(result)


def _diagonal(vector):
    """Preserve singleton scores in CPT space since sqrt(d_i * d_i) = d_i."""
    return {(i, i): weight for (i,), weight in vector.items()}


def compile_query(tree, atoms):
    op = tree['op']
    if op == 'ATOM':
        return atoms[tree['text']]
    if op == 'AND':
        # Q5 keeps every intermediate product. Q12 pools the union before selection.
        return _cpt(compile_query(child, atoms) for child in conjuncts(tree))
    left = compile_query(tree['left'], atoms)
    right = compile_query(tree['right'], atoms)
    # Q7, Q10 and Q11 combine a CPT with an untruncated first-order operand.
    if left and right:
        degrees = len(next(iter(left))), len(next(iter(right)))
        if degrees == (2, 1):
            right = _diagonal(right)
        elif degrees == (1, 2):
            left = _diagonal(left)
    if op == 'OR':
        result = {key: max(left.get(key, 0), right.get(key, 0)) for key in left.keys() | right.keys()}
    elif op == 'DIFF':
        result = {key: -weight for key, weight in right.items() if key not in left}
        result.update(left)
    else:
        raise ValueError(f'Unsupported Recursive LAO operator: {op}')
    return {key: weight for key, weight in result.items() if weight != 0}


def dynamic_scores(query, documents):
    """Intersect CSC columns on demand and accumulate scores over the full corpus."""
    scores = np.zeros(documents.shape[0], dtype=np.float64)
    columns = {i: documents[:, i] for i in sorted({i for key in query for i in key})}
    for key, weight in sorted(query.items()):
        feature = columns[key[0]]
        for i in key[1:]:
            feature = feature.multiply(columns[i])
            if not feature.nnz:
                break
        values = np.sqrt(feature.data) if len(key) > 1 else feature.data
        scores[feature.indices] += weight * values
    return scores


def reference_scores(query, documents):
    """Independent dense calculation for the smoke run."""
    scores = np.zeros(documents.shape[0], dtype=np.float64)
    indices = sorted({i for key in query for i in key})
    columns = dict(zip(indices, documents[:, indices].toarray().T, strict=True))
    for key, weight in sorted(query.items()):
        product = np.prod([columns[i] for i in key], axis=0)
        scores += weight * (np.sqrt(product) if len(key) > 1 else product)
    return scores


def document_index(folder, count, vocab):
    """The source directory already identifies the ordered sparse document vectors."""
    path = folder / "documents.csc.npz"
    reused = path.is_file()
    if reused:
        documents = sparse.load_npz(path)
    else:
        documents = read_documents(folder, count, vocab)
        with NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as tmp:
            temporary_path = Path(tmp.name)
        try:
            sparse.save_npz(temporary_path, documents)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    if (documents.format != "csc" or documents.shape != (count, vocab)
            or documents.dtype != np.float64 or not documents.has_canonical_format
            or not np.isfinite(documents.data).all() or (documents.data < 0).any()):
        raise ValueError(f"Invalid CSC document matrix at {path}")
    LOG.info("%s CSC index for %d existing document vectors", "Reused" if reused else "Built", count)
    return documents, reused


def score_queries(selected_ids, trees, atoms, documents, k, smoke):
    ranks, scores, timings = [], [], []
    for number, qid in enumerate(selected_ids, start=1):
        started = perf_counter()
        query = compile_query(trees[qid], atoms)
        compiled = perf_counter()
        values = dynamic_scores(query, documents)
        order = top_indices(values, k)
        timings.append({'query_id': qid,
                        **{f'degree_{n}_features': sum(len(key) == n for key in query) for n in (1, 2, 3)},
                        'compile_seconds': compiled - started, 'retrieval_seconds': perf_counter() - compiled})
        if smoke:
            expected = reference_scores(query, documents)
            np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(order, np.argsort(-expected, kind='stable')[:k])
        ranks.append(order)
        scores.append(values[order])
        if smoke or number % 100 == 0:
            LOG.info('Scored %d/%d queries over the full corpus', number, len(selected_ids))
    return np.stack(ranks), np.stack(scores).astype(np.float32), timings
