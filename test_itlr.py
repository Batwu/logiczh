import unittest
import numpy as np
import itlr
import logic_composition as lc


class ITLRTests(unittest.TestCase):
    def test_default_paper_example(self):
        t = itlr.parse_formula('("A" OR "B") AND NOT "C"')
        self.assertAlmostEqual(itlr.score(t, dict(A=.2, B=.3, C=.4)), .3)

    def test_priority(self):
        t = itlr.parse_formula('"A" OR "B" AND NOT "C"')
        self.assertAlmostEqual(itlr.score(t, dict(A=.2, B=.3, C=.4)), .38)

    def test_negative_scope_not_demorgan(self):
        t = itlr.from_canonical(lc.parse_query('查找满足“A”，但既不满足“B”也不满足“C”的电影。'))
        self.assertAlmostEqual(itlr.score(t, dict(A=.8, B=.7, C=.6)), -.24)
        # No clipping and no conversion to A*(1-B)*(1-C).
        self.assertNotAlmostEqual(itlr.score(t, dict(A=.8, B=.7, C=.6)), .096)

    def test_not_conjunction(self):
        t = itlr.from_canonical(lc.parse_query('查找满足“A”，但不同时满足“B”和“C”的电影。'))
        self.assertAlmostEqual(itlr.score(t, dict(A=.8, B=.7, C=.6)), .464)

    def test_raw_cosine_not_probability(self):
        t = itlr.parse_formula('"A" AND "B"')
        np.testing.assert_allclose(itlr.score(t, dict(A=np.array([-.3,.8]), B=np.array([-.2,.6]))), [.06,.48])

    def test_repeated_terms_not_deduplicated(self):
        self.assertEqual(itlr.score(itlr.parse_formula('"A" OR "A"'), {'A':.3}), .6)

    def test_round_trip(self):
        t = itlr.parse_formula('NOT ("中文 A" OR "B") AND "C"')
        self.assertEqual(itlr.parse_formula(itlr.formula(t)), t)

    def test_reject_malformed(self):
        for s in ['', '"A" AND', '"A" explanation', '("A" OR "B"', 'A AND B', '""', '"A" XOR "B"']:
            with self.subTest(s=s), self.assertRaises(ValueError): itlr.parse_formula(s)


if __name__ == '__main__': unittest.main()
