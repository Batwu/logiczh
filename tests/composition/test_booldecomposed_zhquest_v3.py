import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .references import reference_candidates
from .test_logic_composition import atom, binary
from zhquest.evaluation.diagnostics import evaluate_removals
from zhquest.methods.composition.core import export_and_verify
from zhquest.methods.composition.booldecomposed import build_masks, compose, score_queries


class BoolDecomposedTests(unittest.TestCase):
    def test_difference_filters_and_subtracts_scores_below_candidate_cutoff(self):
        similarities = {
            'A': np.array([.9, .8, .7, .6, .2, .1], dtype=np.float32),
            'B': np.array([.4, .9, .1, .6, .8, .7], dtype=np.float32),
        }
        tree = binary('DIFF', atom('A'), atom('B'))
        ranks, scores, rows = score_queries({'q': tree}, similarities, [{'id': 'q'}],
                                            list('abcdef'), k=2)
        self.assertEqual(rows[0]['removed_ids'], ['b', 'd'])
        evaluate_removals(rows, {'q': {'b', 'c'}})
        np.testing.assert_array_equal(ranks[0], [2, 0])
        np.testing.assert_allclose(scores[0], [.6, .5])
        self.assertEqual(rows[0]['removed_by_difference'], 2)
        self.assertEqual(rows[0]['gold_removed_by_difference'], 1)
        self.assertTrue(rows[0]['difference_changes_order'])

    def test_independent_candidate_scores_and_order(self):
        a, b, c = map(atom, 'ABC')
        trees = {
            'atom': a,
            'and': binary('AND', a, b),
            'or': binary('OR', a, b),
            'q7': binary('DIFF', binary('AND', a, b), c),
            'q8': binary('DIFF', binary('OR', b, c), a),
            'q9': binary('DIFF', a, binary('OR', b, c)),
            'q10': binary('DIFF', a, binary('AND', b, c)),
            'q11': binary('OR', binary('AND', a, b), c),
            'q12': binary('AND', a, binary('OR', b, c)),
        }
        # Include an exact tie and a score one float32 step higher than the tie.
        sims = {t: np.array(row, np.float32) for t, row in {
            'A': [.75, .75, .75000006, .6, .4, .3, .1, -.2, -.4, -.7],
            'B': [.3, -.2, -.1, .8, .6, .7, .5, .5, .9, .4],
            'C': [.15, -.2, -.1, .3, .4, .8, .5, .6, .7, .9],
        }.items()}
        k = 3
        docs = list(range(10))
        candidates = {t: set(sorted(docs, key=lambda i: (-v[i], i))[:2*k]) for t, v in sims.items()}
        masks = build_masks(sims, 2*k)
        for term, ids in candidates.items():
            self.assertEqual(set(np.flatnonzero(masks[term])), ids)
        queries = [{'id': name} for name in trees]
        ranks, scores, _ = score_queries(trees, sims, queries, docs, k)
        for (name, tree), rank, top in zip(trees.items(), ranks, scores, strict=True):
            with self.subTest(name=name):
                ref = reference_candidates(tree, sims, candidates)
                expected = sorted(ref, key=lambda i: (-ref[i], i))[:k]
                result = compose(tree, sims, masks)
                np.testing.assert_array_equal(np.flatnonzero(result.mask), sorted(ref))
                np.testing.assert_allclose(result.scores[result.mask], [ref[i] for i in sorted(ref)],
                                           rtol=0, atol=3e-7)
                np.testing.assert_array_equal(rank, expected)
                np.testing.assert_allclose(top, [ref[i] for i in expected], rtol=0, atol=3e-7)
        np.testing.assert_array_equal(ranks[0], [2, 0, 1])

    def test_empty_and_underfilled_results_export_without_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ranking.parquet'
            self.assertEqual(export_and_verify(path, ['empty', 'short'], ['a', 'b'],
                                               [np.array([], dtype=int), np.array([1])],
                                               [np.array([], dtype=np.float32), np.array([.5], dtype=np.float32)]), 1)
            self.assertEqual(pq.read_table(path).to_pylist(), [dict(query_id='short', corpus_id='b', rank=1, score=.5, route='default')])


if __name__ == '__main__':
    unittest.main()
