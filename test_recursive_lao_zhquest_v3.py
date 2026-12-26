import unittest

import numpy as np
from scipy.sparse import csc_matrix

from test_logic_composition import atom, binary
from zhquest.methods.composition.recursive_lao import compile_query, dynamic_scores, reference_scores


class RecursiveLAOTests(unittest.TestCase):
    def test_product_merges_permutations_and_retains_repeated_terms(self):
        atoms = {'A': {(0,): 1, (1,): 2}, 'B': {(0,): 3, (1,): 4}, 'C': {(1,): 2}}
        pair = binary('AND', atom('A'), atom('B'))
        self.assertEqual(compile_query(pair, atoms), {(0, 0): 3, (0, 1): 10, (1, 1): 8})
        self.assertEqual(compile_query(binary('AND', pair, atom('C')), atoms),
                         {(0, 0, 1): 6, (0, 1, 1): 20, (1, 1, 1): 16})

    def test_mixed_degree_union_and_difference(self):
        atoms = {'A': {(0,): 2}, 'B': {(1,): 3}, 'C': {(0,): 4}, 'D': {(0,): 5, (1,): 7}}
        pair = binary('AND', atom('A'), atom('B'))
        tree = binary('DIFF', binary('OR', pair, atom('C')), atom('D'))
        self.assertEqual(compile_query(tree, atoms), {(0, 1): 6, (0,): 4, (1,): -7})
        self.assertEqual(compile_query(binary('DIFF', atom('C'), pair), atoms), {(0,): 4, (0, 1): -6})

    def test_full_corpus_scores_apply_one_square_root_to_high_order_products(self):
        documents = csc_matrix([[.25, .25], [.25, 0], [0, .25], [0, 0]])
        query = {(0,): 2, (1,): -4, (0, 1): 8, (0, 0, 1): -4}
        expected = [1, .5, -1, 0]
        np.testing.assert_allclose(dynamic_scores(query, documents), expected)
        np.testing.assert_allclose(reference_scores(query, documents), expected)
        np.testing.assert_array_equal(dynamic_scores({}, documents), [0, 0, 0, 0])


if __name__ == '__main__':
    unittest.main()
