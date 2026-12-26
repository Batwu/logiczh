import unittest

import numpy as np
from scipy.sparse import csc_matrix

from test_logic_composition import atom, binary
from zhquest.methods.composition.recursive_lao import compile_query, dynamic_scores, reference_scores


class RecursiveLAOTests(unittest.TestCase):
    def test_q8_q9_protect_positive_terms_and_pool_exclusions(self):
        atoms = {'A': {(0,): 2}, 'B': {(0,): 3, (1,): 4}, 'C': {(0,): 1, (1,): 2, (2,): 5}}
        a, b, c = map(atom, 'ABC')
        q8 = binary('DIFF', binary('OR', a, b), c)
        q9 = binary('DIFF', a, binary('OR', b, c))
        self.assertEqual(compile_query(q8, atoms), {(0,): 3, (1,): 4, (2,): -5})
        self.assertEqual(compile_query(q9, atoms), {(0,): 2, (1,): -4, (2,): -5})
        atoms['B'] = {}
        self.assertEqual(compile_query(binary('DIFF', a, b), atoms), atoms['A'])

    def test_binary_intersection_uses_paper_weights_with_fifteen_term_cutoff(self):
        # The tied terms arrive in descending ID order. Keep the lower ID.
        a = np.array([*range(15, 0, -1), 1.], dtype=float)
        b = np.arange(1., 17.)
        atoms = {name: {(i,): row[i] for i in reversed(range(16))}
                 for name, row in [('A', a), ('B', b)]}
        query = compile_query(binary('AND', atom('A'), atom('B')), atoms)
        self.assertIn((14, 14), query)
        self.assertNotIn((15, 15), query)
        self.assertNotIn((0, 0), query)
        docs = csc_matrix(np.vstack([np.eye(16), np.ones(16)]))
        a[15] = b[0] = 0
        expected = (docs.sqrt() @ np.sqrt(a)) * (docs.sqrt() @ np.sqrt(b))
        np.testing.assert_allclose(dynamic_scores(query, docs), expected)

    def test_binary_intersection_matches_paper_cpt_when_no_terms_are_truncated(self):
        atoms = {'A': {(0,): .5, (1,): .25}, 'B': {(0,): .5, (1,): .75}}
        query = compile_query(binary('AND', atom('A'), atom('B')), atoms)
        self.assertEqual(query[0, 0], .5)
        docs = csc_matrix([[.1, .4], [1., .5], [0., 0.]])
        weights = np.sqrt(np.outer([.5, .25], [.5, .75]))
        expected = [np.sum(weights * np.sqrt(np.outer(d, d))) for d in docs.toarray()]
        np.testing.assert_allclose(dynamic_scores(query, docs), expected)

    def test_q5_prunes_each_operand_but_never_the_intermediate_product(self):
        atoms = {name: {(offset + i,): 16 - i for i in range(16)}
                 for name, offset in [('A', 0), ('B', 16), ('C', 32)]}
        a, b, c = map(atom, 'ABC')
        left = compile_query(binary('AND', binary('AND', a, b), c), atoms)
        right = compile_query(binary('AND', a, binary('AND', b, c)), atoms)
        self.assertEqual(left, right)
        self.assertEqual(len(left), 15 ** 3)
        self.assertAlmostEqual(left[14, 30, 46], np.sqrt(2 ** 3))
        self.assertNotIn((0, 16, 47), left)

    def test_q12_selects_after_union_and_leaves_other_operators_unpruned(self):
        atoms = {'A': {(20,): 2}, 'B': {(i,): i + 1 for i in range(10)},
                 'C': {(i,): i + 1 for i in range(10, 20)}}
        union = binary('OR', atom('B'), atom('C'))
        query = compile_query(binary('AND', atom('A'), union), atoms)
        self.assertEqual(query, {(i, 20): np.sqrt(2 * (i + 1)) for i in range(5, 20)})
        self.assertEqual(len(compile_query(union, atoms)), 20)
        self.assertEqual(len(compile_query(binary('DIFF', atom('A'), union), atoms)), 21)

    def test_product_merges_permutations_and_retains_repeated_terms(self):
        atoms = {'A': {(0,): 1, (1,): 4}, 'B': {(0,): 9, (1,): 16}, 'C': {(1,): 4}}
        pair = binary('AND', atom('A'), atom('B'))
        self.assertEqual(compile_query(pair, atoms), {(0, 0): 3, (0, 1): 10, (1, 1): 8})
        self.assertEqual(compile_query(binary('AND', pair, atom('C')), atoms),
                         {(0, 0, 1): 6, (0, 1, 1): 20, (1, 1, 1): 16})

    def test_q7_q10_q11_share_diagonal_but_keep_joint_evidence(self):
        atoms = {'A': {(0,): 1}, 'B': {(0,): 4, (1,): 1}, 'C': {(0,): 3, (2,): 1}}
        pair = binary('AND', atom('A'), atom('B'))
        q7 = compile_query(binary('DIFF', pair, atom('C')), atoms)
        q10 = compile_query(binary('DIFF', atom('C'), pair), atoms)
        q11 = compile_query(binary('OR', pair, atom('C')), atoms)
        self.assertEqual(q7, {(0, 0): 2, (0, 1): 1, (2, 2): -1})
        self.assertEqual(q10, {(0, 0): 3, (0, 1): -1, (2, 2): 1})
        self.assertEqual(q11, {(0, 0): 3, (0, 1): 1, (2, 2): 1})
        self.assertEqual(q11, compile_query(binary('OR', atom('C'), pair), atoms))
        docs = csc_matrix([[4., 1., 1.], [4., 0., 1.]])
        for query, expected in [(q7, [9, 7]), (q10, [11, 13]), (q11, [15, 13])]:
            np.testing.assert_allclose(dynamic_scores(query, docs), expected)

    def test_diagonal_preserves_all_singleton_scores_without_a_shared_pair(self):
        atoms = {'A': {(0,): .5}, 'B': {(1,): .5}, 'C': {(i,): .1 * (i + 1) for i in range(20)}}
        pair = binary('AND', atom('A'), atom('B'))
        query = compile_query(binary('OR', pair, atom('C')), atoms)
        self.assertEqual(query.pop((0, 1)), .5)
        self.assertEqual(len(query), 20)
        docs = csc_matrix(np.arange(60, dtype=float).reshape(3, 20) / 60)
        np.testing.assert_allclose(dynamic_scores(query, docs), dynamic_scores(atoms['C'], docs))

    def test_full_corpus_scores_apply_one_square_root_to_high_order_products(self):
        documents = csc_matrix([[.25, .25], [.25, 0], [0, .25], [0, 0]])
        query = {(0,): 2, (1,): -4, (0, 1): 8, (0, 0, 1): -4}
        expected = [1, .5, -1, 0]
        np.testing.assert_allclose(dynamic_scores(query, documents), expected)
        np.testing.assert_allclose(reference_scores(query, documents), expected)
        np.testing.assert_array_equal(dynamic_scores({}, documents), [0, 0, 0, 0])


if __name__ == '__main__':
    unittest.main()
