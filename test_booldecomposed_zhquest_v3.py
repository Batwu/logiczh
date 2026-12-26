import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from test_logic_composition import atom, binary
from zhquest.evaluation.diagnostics import evaluate_removals
from zhquest.methods.composition.core import export_and_verify
from zhquest.methods.composition.booldecomposed import score_queries


class BoolDecomposedTests(unittest.TestCase):
    def test_difference_filters_and_subtracts_scores_below_candidate_cutoff(self):
        similarities = {
            'A': np.array([.9, .8, .7, .6, .2, .1], dtype=np.float32),
            'B': np.array([.4, .9, .1, .6, .8, .7], dtype=np.float32),
        }
        tree = binary('DIFF', atom('A'), atom('B'))
        ranks, scores, rows = score_queries({'q': tree}, similarities, [{'id': 'q'}],
                                            list('abcdef'), k=2, smoke=True)
        self.assertEqual(rows[0]['removed_ids'], ['b', 'd'])
        evaluate_removals(rows, {'q': {'b', 'c'}})
        np.testing.assert_array_equal(ranks[0], [2, 0])
        np.testing.assert_allclose(scores[0], [.6, .5])
        self.assertEqual(rows[0]['removed_by_difference'], 2)
        self.assertEqual(rows[0]['gold_removed_by_difference'], 1)
        self.assertTrue(rows[0]['difference_changes_order'])

    def test_empty_and_underfilled_results_export_without_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ranking.parquet'
            self.assertEqual(export_and_verify(path, ['empty', 'short'], ['a', 'b'],
                                               [np.array([], dtype=int), np.array([1])],
                                               [np.array([], dtype=np.float32), np.array([.5], dtype=np.float32)]), 1)
            self.assertEqual(pq.read_table(path).to_pylist(), [dict(query_id='short', corpus_id='b', rank=1, score=.5, route='default')])


if __name__ == '__main__':
    unittest.main()
