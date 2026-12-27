"""C-SCIR set operators on annotated atoms."""
import unittest

import numpy as np

from zhquest.data.annotations import set_trees, terms
from zhquest.methods.composition.booldecomposed import compose
from zhquest.methods.encoding import top_indices


def atom(text):
    return {"op": "ATOM", "text": text}


def binary(op, left, right):
    return {"op": op, "left": left, "right": right}


def set_view(tree):
    return set_trees([{"id": "q"}], {"q": tree})["q"]


class LogicCompositionTests(unittest.TestCase):
    def test_negation_scope(self):
        for op in ("AND", "OR"):
            right = binary(op, atom("乙"), atom("丙"))
            tree = binary("AND", atom("甲"), {"op": "NOT", "arg": right})
            self.assertEqual(set_view(tree), binary("DIFF", atom("甲"), right))

    def test_preserve_entity_parentheses(self):
        tree = binary("AND", atom("甲"), binary("OR", atom("有张敏 (演员)参演"), atom("乙")))
        self.assertEqual(terms(set_view(tree)), ["甲", "有张敏 (演员)参演", "乙"])

    def test_unbounded_negation(self):
        with self.assertRaises(ValueError):
            set_view({"op": "NOT", "arg": atom("甲")})

    def test_literal_set_operations_and_scores(self):
        s = {"甲": np.array([.9, .8, .1, -.1]), "乙": np.array([.2, .7, .6, -.5])}
        m = {"甲": np.array([1, 1, 0, 0], bool), "乙": np.array([0, 1, 1, 0], bool)}
        for op, ids, expected in [("AND", [1], [1.5]), ("OR", [0, 1, 2], [.9, .8, .6]), ("DIFF", [0], [.7])]:
            result = compose(binary(op, atom("甲"), atom("乙")), s, m)
            self.assertEqual(np.flatnonzero(result.mask).tolist(), ids)
            np.testing.assert_allclose(result.scores[result.mask], expected)

    def test_or_does_not_use_missing_branch_score(self):
        tree = binary("OR", atom("甲"), atom("乙"))
        result = compose(tree, {"甲": np.array([-.5]), "乙": np.array([.9])},
                          {"甲": np.array([True]), "乙": np.array([False])})
        self.assertTrue(result.mask[0])
        self.assertEqual(result.scores[0], -.5)

    def test_stable_tie_order(self):
        values = np.array([.4, .7, .7], np.float32)
        np.testing.assert_array_equal(top_indices(values, 3), [1, 2, 0])


if __name__ == "__main__":
    unittest.main()
