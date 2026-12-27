import unittest

import numpy as np

from zhquest.methods.composition import itlr
from zhquest.methods.composition.dense import atom_scores
from .references import itlr_scores
from .test_logic_composition import binary


def negate(node):
    return {"op": "NOT", "arg": node}


A, B, C = ({"op": "ATOM", "atom": key.lower(), "text": key} for key in "ABC")


class ITLRTests(unittest.TestCase):
    def test_operator_scope_and_repeated_terms(self):
        for tree, expected in [
            (binary("AND", binary("OR", A, B), negate(C)), .3),
            (binary("OR", A, binary("AND", B, negate(C))), .38),
            (binary("OR", A, A), .4),
        ]:
            self.assertAlmostEqual(itlr.score(tree, dict(A=.2, B=.3, C=.4)), expected)

    def test_negative_scope_not_demorgan(self):
        for op, expected in [("OR", -.24), ("AND", .464)]:
            tree = binary("AND", A, negate(binary(op, B, C)))
            self.assertAlmostEqual(itlr.score(tree, dict(A=.8, B=.7, C=.6)), expected)

    def test_raw_cosine_not_probability(self):
        values = dict(A=np.array([-.3, .8]), B=np.array([-.2, .6]))
        np.testing.assert_allclose(itlr.score(binary("AND", A, B), values), [.06, .48])

    def test_full_corpus_scores_and_ranks_against_float64(self):
        vectors = np.array([[1, 0], [0, 1], [.6, -.8]], np.float32)
        docs = np.array([[.8, .6], [-1, 0], [.6, -.8], [0, 1]], np.float32)
        sims = atom_scores(list("ABC"), vectors, docs)
        ref = vectors.astype(np.float64) @ docs.astype(np.float64).T
        for text, row in zip("ABC", ref, strict=True):
            np.testing.assert_allclose(sims[text], row, rtol=0, atol=3e-6)
        tree = binary("AND", A, binary("OR", negate(B), negate(C)))
        expected = itlr_scores(tree, dict(zip("abc", ref, strict=True)))
        ranks, scores = itlr.score_queries([{"ast": tree}], sims, len(docs), len(docs))
        order = np.argsort(-expected, kind="stable")
        np.testing.assert_array_equal(ranks[0], order)
        np.testing.assert_allclose(scores[0], expected[order], rtol=0, atol=1e-5)
