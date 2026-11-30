import unittest
import numpy as np
from logic_composition import parse_query, leaves, trap_text, compose, stable_order, esens


class LogicCompositionTests(unittest.TestCase):
    def test_negation_scope(self):
        a = parse_query("查找满足“甲”，但不同时满足“乙”和“丙”的电影。")
        b = parse_query("查找满足“甲”，但既不满足“乙”也不满足“丙”的电影。")
        self.assertEqual(a["right"]["op"], "AND")
        self.assertEqual(b["right"]["op"], "OR")
        self.assertEqual(trap_text(a["right"]), "同时满足“乙”和“丙”的电影")

    def test_reordered_surface_and_entity_parentheses(self):
        t = parse_query("查找满足“甲”，并且还满足“有张敏 (演员)参演”或“乙”至少一项的电影。")
        self.assertEqual(leaves(t), ["甲", "有张敏 (演员)参演", "乙"])
        self.assertEqual(t["right"]["op"], "OR")

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            parse_query("随便找找甲但不要乙")

    def test_literal_set_operations_and_scores(self):
        s = {"甲": np.array([.9, .8, .1, -.1]), "乙": np.array([.2, .7, .6, -.5])}
        m = {"甲": np.array([1, 1, 0, 0], bool), "乙": np.array([0, 1, 1, 0], bool)}
        cases = [("查找同时满足“甲”和“乙”的电影。", [1], [1.5]),
                 ("查找满足“甲”或“乙”至少一项的电影。", [0, 1, 2], [.9, .8, .6]),
                 ("查找满足“甲”但不满足“乙”的电影。", [0], [.7])]
        for text, ids, expected in cases:
            mask, scores = compose(parse_query(text), s, m)
            self.assertEqual(np.flatnonzero(mask).tolist(), ids)
            np.testing.assert_allclose(scores[mask], expected)

    def test_or_does_not_use_missing_branch_score(self):
        t = parse_query("查找满足“甲”或“乙”至少一项的电影。")
        mask, s = compose(t, {"甲": np.array([-.5]), "乙": np.array([.9])},
                          {"甲": np.array([True]), "乙": np.array([False])})
        self.assertTrue(mask[0]);self.assertEqual(s[0], -.5)

    def test_esens_normalization_ties_and_zero_beta(self):
        q = np.array([.4, .7, .7], np.float32)
        trap = np.array([1., 2., 3.], np.float32)
        np.testing.assert_array_equal(esens(q, trap, 0), q)
        np.testing.assert_array_equal(stable_order(esens(q, trap, 0)), [1, 2, 0])
        np.testing.assert_allclose(esens(q, trap, .2), [0., .9, .8], atol=1e-6)
        np.testing.assert_array_equal(esens(q, np.ones(3), .2), [0., 1., 1.])


if __name__ == "__main__":
    unittest.main()
