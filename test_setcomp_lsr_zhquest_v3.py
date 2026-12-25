import unittest

import numpy as np
from scipy.sparse import csr_matrix

from logic_composition import atom, binary
from run_setcomp_lsr_zhquest_v3 import compact_trees, compose, cpt_scores, explicit_cpt, supported_queries


class SetCompTests(unittest.TestCase):
    def test_selected_templates_and_tree_shapes(self):
        a, b, c = atom('A'), atom('B'), atom('C')
        trees = {'Q1': a, 'Q2': binary('AND', a, b), 'Q3': binary('OR', a, b),
                 'Q4': binary('DIFF', a, b), 'Q5': binary('AND', binary('AND', a, b), c),
                 'Q6': binary('OR', binary('OR', a, b), c), 'Q7': binary('DIFF', binary('AND', a, b), c),
                 'Q8': binary('DIFF', binary('OR', a, b), c), 'Q9': binary('DIFF', a, binary('OR', b, c))}
        queries = [{'id': name} for name in trees]
        metadata = {name: {'template_id': name} for name in trees}
        self.assertEqual([row['id'] for row in supported_queries(queries, metadata, trees)],
                         ['Q2', 'Q3', 'Q4', 'Q8', 'Q9'])
        trees['Q9'] = trees['Q8']
        with self.assertRaisesRegex(ValueError, 'Q9 expected tree shape'):
            supported_queries(queries, metadata, trees)

    def test_compact_leaves_preserve_the_scope_and_qualifiers_are_checked(self):
        source = binary('DIFF', {'op': 'ATOM', 'atom': 'genre'}, binary('OR',
            {'op': 'ATOM', 'atom': 'author'}, {'op': 'ATOM', 'atom': 'year'}))
        definitions = {
            'A': {'atom_id': 'genre', 'property_id': 'P136', 'value_name': '大众科学', 'scope': {}},
            'B': {'atom_id': 'author', 'property_id': 'P50', 'value_name': '史蒂芬·霍金', 'scope': {}},
            'C': {'atom_id': 'year', 'property_id': 'P577', 'value_name': '公历2000年', 'scope': {}},
        }
        plans = [{'query_id': 'q', 'ast': source}]
        metadata = {'q': {'domain': 'book', 'atom_definitions': definitions}}
        self.assertEqual(compact_trees(plans, metadata)['q'], binary('DIFF', atom('体裁：大众科学'),
            binary('OR', atom('作者：史蒂芬·霍金'), atom('首次出版或发行时间：公历2000年'))))
        definitions['C']['scope']['qualifiers'] = {'role': 'example'}
        with self.assertRaisesRegex(ValueError, 'cannot represent qualifiers'):
            compact_trees(plans, metadata)

    def test_conditional_subtraction_preserves_shared_positive_weight(self):
        vectors = {k: csr_matrix([values], dtype=np.float32)
                   for k, values in zip('ABC', ([2, 0, 0], [3, 4, 0], [1, 2, 5]))}
        q8 = binary('DIFF', binary('OR', atom('A'), atom('B')), atom('C'))
        q9 = binary('DIFF', atom('A'), binary('OR', atom('B'), atom('C')))
        np.testing.assert_array_equal(compose(q8, vectors, 'alpha').toarray(), [[4, 2, -5]])
        np.testing.assert_array_equal(compose(q8, vectors, 'beta').toarray(), [[3, 4, -5]])
        np.testing.assert_array_equal(compose(q9, vectors, 'alpha').toarray(), [[-2, -6, -5]])
        np.testing.assert_array_equal(compose(q9, vectors, 'beta').toarray(), [[2, -4, -5]])
        vectors['B'] = csr_matrix((1, 3), dtype=np.float32)
        np.testing.assert_array_equal(compose(binary('DIFF', atom('A'), atom('B')), vectors, 'beta').toarray(), [[2, 0, 0]])

    def test_cpt_matches_explicit_cartesian_scoring(self):
        left = csr_matrix([[4., 0, 1]])
        right = csr_matrix([[0., 9, 1]])
        docs = csr_matrix([[4., 1, 1], [0., 9, 0], [4., 0, 0]]).sqrt().tocsc()
        for code_variant in (False, True):
            with self.subTest(code_variant=code_variant):
                actual = cpt_scores(left, right, docs, code_variant)
                np.testing.assert_allclose(actual, explicit_cpt(left, right, docs, code_variant))
                self.assertGreater(actual[0], 0)
                np.testing.assert_array_equal(actual[1:], [0, 0])

    def test_intersection_requires_cpt_scoring(self):
        tree = binary('AND', atom('A'), atom('B'))
        for variant in ('alpha', 'beta'):
            with self.subTest(variant=variant), self.assertRaisesRegex(ValueError, 'uses CPT'):
                compose(tree, {}, variant)


if __name__ == '__main__':
    unittest.main()
