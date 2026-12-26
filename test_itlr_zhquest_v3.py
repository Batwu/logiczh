import unittest

from zhquest.methods.composition import itlr
from zhquest.methods.composition.itlr import make_plans, reference_scores


class ZhQuestITLRTests(unittest.TestCase):
    def test_uses_original_atom_text_and_preserves_not_on_either_side(self):
        a, b = ({"op": "ATOM", "atom": key, "text": text}
                for key, text in [("a", "甲演过什么？"), ("b", "乙导演过哪些电影？")])
        for left, right in ((a, {"op": "NOT", "arg": b}), ({"op": "NOT", "arg": b}, a)):
            source = {"op": "AND", "left": left, "right": right}
            plan, = make_plans([{"id": "q", "text": "组合题"}], {"q": source})
            self.assertEqual(plan["ast"], source)
            self.assertEqual(plan["atoms"], {"a": a["text"], "b": b["text"]})
            self.assertEqual(plan["tree"]["left"]["op"], left["op"])
            self.assertAlmostEqual(itlr.score(plan["tree"], {a["text"]: .8, b["text"]: .7}), .24)

    def test_q9_and_q10_are_scored_before_any_set_rewrite(self):
        a, b, c = ({"op": "ATOM", "atom": key, "text": key} for key in "ABC")
        for op, expected in [("AND", .096), ("OR", .56)]:
            source = {"op": "AND", "left": a, "right": {
                "op": op, "left": {"op": "NOT", "arg": b}, "right": {"op": "NOT", "arg": c}}}
            plan, = make_plans([{"id": "q", "text": "示例查询"}], {"q": source})
            scores = dict(A=.8, B=.7, C=.6)
            self.assertAlmostEqual(itlr.score(plan["tree"], scores), expected)
            self.assertAlmostEqual(reference_scores(source, scores), expected)


if __name__ == '__main__':
    unittest.main()
