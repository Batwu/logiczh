"""Offline contract tests on every query of the checked-in release."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

from zhquest.methods.composition import itlr
from zhquest.methods.config import DEFAULT_CONFIG, load_config
from zhquest.evaluation.grouping import evaluate
from zhquest.methods.composition.itlr import make_plans, reference_scores
from zhquest.methods.composition.setcomp import supported_queries
from zhquest.data.annotations import atoms, set_trees, terms
from zhquest.data.candidates import ranking_source
from zhquest.data.dataset import load_dataset
from zhquest.data.sampling import freeze_sample, select_pairs, select_queries


def truth(node, values):
    if node["op"] == "ATOM":
        return values[node["text"]]
    if node["op"] == "NOT":
        return not truth(node["arg"], values)
    left, right = truth(node["left"], values), truth(node["right"], values)
    if node["op"] == "DIFF":
        return left and not right
    return left and right if node["op"] == "AND" else left or right


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(DEFAULT_CONFIG)
        cls.data = load_dataset(cls.config, annotated=True)

    def test_same_release_for_plain_and_annotated_runs(self):
        plain = load_dataset(load_config("experiment_zhquest_v3_extended.json"))
        self.assertIsNone(plain.annotations)
        self.assertEqual(plain.summary, self.data.summary)
        self.assertEqual(plain.queries, self.data.queries)
        self.assertTrue(all(set(q) == {"id", "text"} for q in plain.queries))
        self.assertTrue(all(set(d) == {"id", "title", "text"} for d in plain.corpus))
        self.assertTrue(all(set(m) == {"template_id", "domain", "has_not", "depth"} for m in plain.metadata.values()))
        for rows in (plain.queries, plain.corpus):
            ids = [item["id"] for item in rows]
            self.assertEqual(ids, sorted(set(ids)))
        for runner in ("agent_search", "dci"):
            path = Path(__file__).with_name(f"experiment_zhquest_v3_{runner}.json")
            self.assertEqual(load_config(json.loads(path.read_text())["dataset_config"]), self.config)

    def test_explicit_judgments_only(self):
        data = self.data
        labels = data.labels
        self.assertEqual(sum(map(len, labels.positive.values())), 49633)
        self.assertEqual(sum(map(len, labels.negative.values())), 186769)
        self.assertEqual(sum(not v for v in labels.negative.values()), 172)
        missing = Counter(data.metadata[q]["template_id"] for q in labels.positive if not labels.negative[q])
        self.assertEqual(missing, {"Q6": 115, "Q3": 57})
        self.assertEqual(sum(len(p) * len(labels.negative[q]) for q, p in labels.positive.items()), 2806158)
        self.assertEqual(len(labels.witnesses), 51262)
        for pid, doc, a, b in labels.witnesses:
            self.assertIn(doc, labels.positive[a])
            self.assertIn(doc, labels.negative[b])
            self.assertEqual({a, b}, {labels.pairs[pid]["query_a"], labels.pairs[pid]["query_b"]})
        _, doc, _, b = next(iter(labels.witnesses))
        rows, _ = evaluate([[0]], [doc], [{"id": b}], labels.positive, data.metadata)
        self.assertEqual(rows[0]["recall_at_10"], 0)

    def test_all_set_translations_and_numerical_itlr_plans(self):
        data = self.data
        trees = set_trees(data.queries, data.annotations)
        plans = make_plans(data.queries, data.annotations)
        self.assertEqual(len(trees), 3212)
        self.assertEqual(len(plans), 3212)
        references = 0
        for plan in plans:
            qid = plan["query_id"]
            ast = data.annotations[qid]
            texts = [text for _, text in atoms(ast)]
            references += len(texts)
            self.assertEqual(itlr.terms(plan["tree"]), texts, qid)
            self.assertCountEqual(terms(trees[qid]), texts, qid)
            scores = dict(zip(texts, [.25, .4, .75]))
            self.assertAlmostEqual(itlr.score(plan["tree"], scores),
                                   reference_scores(ast, {k: scores[t] for k, t in atoms(ast)}), msg=qid)
            for bits in product((False, True), repeat=len(texts)):
                values = dict(zip(texts, bits))
                self.assertEqual(truth(trees[qid], values), truth(ast, values), qid)
        self.assertEqual(references, 8227)
        selected = supported_queries(data.queries, data.metadata, trees)
        self.assertEqual(Counter(data.metadata[q["id"]]["template_id"] for q in selected),
                         {"Q2": 312, "Q3": 265, "Q4": 300, "Q8": 345, "Q9": 266})

    def test_sample_freezes_order_and_pair_ids(self):
        data = self.data
        selected = select_queries(data.queries, data.metadata, 2, 42)
        self.assertEqual(len(selected), 24)
        self.assertEqual(selected, select_queries(data.queries[::-1], data.metadata, 2, 42))
        def supported(rows):
            return [q for q in rows if data.metadata[q["id"]]["template_id"] in {"Q2", "Q3", "Q4", "Q8", "Q9"}]

        self.assertEqual(supported(selected), select_queries(supported(data.queries), data.metadata, 2, 42))
        queries, pids = select_pairs(data.queries, data.labels.pairs, 12, 42)
        self.assertEqual(len(set(pids)), 12)
        self.assertEqual({data.labels.pairs[p]["contrast_type"] for p in pids}, {"logic"})
        self.assertEqual({q["id"] for q in queries},
                         {data.labels.pairs[p][key] for p in pids for key in ("query_a", "query_b")})
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            freeze_sample(folder, data, selected, 42, 2)
            freeze_sample(folder, data, selected, 42, 2)
            with self.assertRaisesRegex(ValueError, "Settings or inputs changed"):
                freeze_sample(folder, data, selected[::-1], 42, 2)

    def test_mismatched_release_and_legacy_candidates_rejected(self):
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            load_dataset({**self.config, "dataset_sha256": "wrong"})
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "bm25").mkdir()
            (folder / "bm25/metrics.json").write_text("{}")
            (folder / "bm25/ranking.parquet").touch()
            (folder / "dataset.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "different dataset"):
                ranking_source("bm25", [folder], self.config["dataset_sha256"])
