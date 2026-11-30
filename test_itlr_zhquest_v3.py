import unittest

import itlr
from run_itlr_zhquest_v3 import make_plans, render_atom


class ZhQuestITLRTests(unittest.TestCase):
    def test_templates_keep_domain_and_positive_predicate(self):
        atom = {'atom_id': 'a', 'property_id': 'P577', 'value_name': '公历2000年',
                'scope': {'kind': 'wikidata_statement', 'qualifiers': {}}}
        self.assertEqual(render_atom('film', atom), '查找于「公历2000年」首次上映或发行的电影。')
        self.assertEqual(render_atom('book', atom), '查找于「公历2000年」首次出版或发行的书面作品。')
        atom['scope']['qualifiers'] = {'role': 'example'}
        with self.assertRaisesRegex(ValueError, 'Unsupported atom scope'):
            render_atom('film', atom)

    def test_excluded_subtree_is_preserved_instead_of_using_nnf(self):
        def atom(atom_id):
            return {'op': 'ATOM', 'atom': atom_id}

        for operator, expected in [('OR', -.24), ('AND', .464)]:
            with self.subTest(operator=operator):
                source = {'op': 'DIFF', 'left': atom('A'),
                          'right': {'op': operator, 'left': atom('B'), 'right': atom('C')}}
                row = {'domain': 'book', 'bindings': {name: name for name in 'ABC'},
                       'template_id': 'Q9' if operator == 'OR' else 'Q10',
                       'ast': source, 'source_ast_nnf': {'op': 'unused'},
                       'atom_definitions': {name: {'atom_id': name, 'value_name': name,
                           'property_id': 'P50', 'scope': {'kind': 'wikidata_statement'}} for name in 'ABC'}}
                plans, texts = make_plans([{'id': 'q', 'text': '示例查询'}], {'q': row})
                plan = plans[0]
                self.assertEqual(plan['tree']['right']['child']['op'], operator)
                self.assertAlmostEqual(itlr.score(plan['tree'], dict(zip(texts.values(), [.8, .7, .6]))), expected)


if __name__ == '__main__':
    unittest.main()
