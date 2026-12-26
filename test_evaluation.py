"""Cross-method regression checks for ranking exports and model-free evaluation."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from zhquest.contracts import Dataset, Labels, Witness
from zhquest.evaluation.__main__ import discover, recompute
from zhquest.evaluation.contrast import evaluate_contrasts
from zhquest.evaluation.evaluator import finish_run, score_saved
from zhquest.evaluation.metrics import metrics_for_ranking, pool_metrics
from zhquest.evaluation.rankings import RANKING_SCHEMA, query_state, write_table
from zhquest.io import atomic_json, digest


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.ids = ["a", "b", "c"]
        pairs = {"p": {"query_a": "a", "query_b": "b", "contrast_type": "logic"},
                 "q": {"query_a": "c", "query_b": "b", "contrast_type": "replace"}}
        labels = Labels({"a": {"1", "2"}, "b": {"3"}, "c": {"4"}}, {"b": {"1", "2", "4"}}, pairs,
                        {Witness("p", "1", "a", "b"), Witness("p", "2", "a", "b"), Witness("q", "4", "c", "b")})
        self.data = Dataset([{"id": str(i)} for i in range(1, 52)],
                            [{"id": q, "text": q} for q in self.ids],
                            {q: {"domain": "book", "template_id": "Q1" if q == "a" else "Q2",
                                 "depth": int(q != "a"), "has_not": q == "c"} for q in self.ids},
                            labels, {"dataset_sha256": "test", "corpus_ids_sha256": "ids"})

    def export(self, entries, folder=None):
        write_table((folder or self.run) / "ranking.parquet", [
            {"query_id": q, "corpus_id": doc, "rank": rank, "score": value, "route": "default"}
            for q, doc, rank, value in entries], RANKING_SCHEMA)

    def test_short_empty_failed_and_macro(self):
        self.export([("a", "5", 2, 1), ("a", "1", 1, 0), ("c", "4", 1, None)])
        states = [query_state("a", 2), query_state("b", 0), query_state("c", 1, status="failed")]
        report = finish_run(self.run, self.data, "dci-agent-lite", self.ids, 50, states=states)
        rows = {r["group"]: r for r in report["summary"]}
        self.assertEqual(rows["Q1"]["mrr_at_10"], 1)
        self.assertEqual(rows["overall"]["recall_at_50"], 0.5 / 3)
        self.assertEqual(rows["depth_1"]["recall_at_50"], 0)
        self.assertEqual(rows["template_macro_Q1_Q2"]["recall_at_50"], 0.25)
        self.assertIsNone(rows["overall"]["map_at_100"])
        stats = report["diagnostics"][0]
        self.assertEqual(stats["failure_rate"], 1/3)
        self.assertEqual(stats["empty_rate"], 1/3)
        self.assertEqual(stats["under_50_rate"], 1)
        self.assertFalse(stats["run_failed"])
        self.assertEqual(report["contrast"][6]["pmrr"], 0)
        self.assertEqual(report["contrast"][4]["positive_hit"], 1/3)
        self.assertEqual(report["contrast"][4]["negative_hit"], 0)
        output = self.root / "copy"
        self.assertEqual(score_saved(self.run, self.data, output), report)
        for filename in ("summary.csv", "per_query.csv", "per_pair.csv", "contrast.csv", "diagnostics.csv", "report.json"):
            self.assertEqual((output / filename).read_bytes(), (self.run / filename).read_bytes())
        with (output / "per_pair.csv").open(encoding="utf-8-sig") as stream:
            failed = next(r for r in csv.DictReader(stream) if r["pair_id"] == "q")
        self.assertEqual(float(failed["pmrr_at_50"]), 0)
        self.assertEqual(float(failed["positive_hit_at_50"]), 0)

    def test_pair_rows_reconstruct_both_aggregate_weightings(self):
        self.export([("a", "1", 1, None), ("b", "4", 1, None), ("b", "1", 2, None)])
        states = [query_state("a", 1), query_state("b", 2), query_state("c", 0)]
        report = finish_run(self.run, self.data, "test", self.ids, 1000, states=states)
        with (self.run / "per_pair.csv").open(encoding="utf-8-sig") as stream:
            pairs = list(csv.DictReader(stream))
        self.assertEqual([(r["pair_id"], r["query_a"], r["query_b"], r["contrast_type"],
                           r["transition_count"], r["route"]) for r in pairs],
                         [("p", "a", "b", "logic", "2", "default"), ("q", "c", "b", "replace", "1", "default")])
        for k in (10, 50, 1000):
            self.assertEqual(float(pairs[0][f"pmrr_at_{k}"]), 0.25)
            self.assertAlmostEqual(float(pairs[1][f"pmrr_at_{k}"]), -k / (k + 1))
            overall = next(r for r in report["contrast"] if r["k"] == k and r["contrast_type"] == "overall")
            self.assertAlmostEqual(overall["pmrr"], sum(float(r[f"pmrr_at_{k}"]) for r in pairs) / 2)
            fields = ["coverage", "positive_hit", "negative_hit"] if k == 50 else ["coverage"]
            for field in fields:
                weighted = sum(float(r[f"{field}_at_{k}"]) * int(r["transition_count"]) for r in pairs)
                self.assertAlmostEqual(overall[field], weighted / overall["transitions"])

    def test_pair_rows_separate_routes_and_mask_unrequested_depths(self):
        routes = ("left", "right")
        states = [query_state(q, int(q == hit), route=route)
                  for route, hit in zip(routes, ("a", "b")) for q in ("a", "b")]
        write_table(self.run / "ranking.parquet",
                    [{"route": route, "query_id": q, "corpus_id": "1", "rank": 1}
                     for route, q in zip(routes, ("a", "b"))], RANKING_SCHEMA)
        finish_run(self.run, self.data, "test", ["a", "b"], 20, routes=routes, states=states)
        with (self.run / "per_pair.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([(r["route"], r["pair_id"]) for r in rows], [("left", "p"), ("right", "p")])
        self.assertAlmostEqual(float(rows[0]["pmrr_at_10"]), 5/11)
        self.assertAlmostEqual(float(rows[1]["pmrr_at_10"]), -5/11)
        for row in rows:
            self.assertEqual(float(row["coverage_at_10"]), 0.5)
            for field in ("pmrr_at_50", "pmrr_at_1000", "coverage_at_50", "coverage_at_1000",
                          "positive_hit_at_50", "negative_hit_at_50"):
                self.assertEqual(row[field], "")

    def test_depth_masks_and_fixed_gold(self):
        for k in (10, 20, 49, 50, 100, 1000):
            scores = metrics_for_ranking(["1"], {"1", "2"}, k)
            self.assertEqual(scores["recall_at_10"], 0.5)
            self.assertEqual(scores["ndcg_at_50"] is None, k < 50)
            self.assertEqual(scores["recall_at_1000"] is None, k < 1000)
            self.assertEqual(scores["map_at_100"] is None, k < 100)
        self.assertAlmostEqual(scores["ndcg_at_50"], 1 / (1 + 1 / 1.584962500721156))
        self.assertEqual(metrics_for_ranking([], {"1"}, 50)["ndcg_at_50"], 0)

    def test_pairwise_top50_and_unjudged_positions(self):
        positives, negatives = {"p", "q"}, {"n", "m"}
        for docs, acc, coverage in (
                (["p", "q", "n", "m"], 1, 1), (["n", "m", "p", "q"], 0, 1),
                (["p", "n", "q", "m"], 0.75, 1), (["p", "n"], 0.625, 0.75),
                (["n"], 0.25, 0.5), (["p"], 0.75, 0.5), ([], 0.5, 0),
                (list(range(49)) + ["p", "n"], 0.75, 0.5),
                (list(range(50)) + ["p", "n"], 0.5, 0)):
            with self.subTest(docs=docs):
                row = metrics_for_ranking(docs, positives, 1000, negatives=negatives)
                self.assertEqual(row["pair_acc_at_50"], acc)
                self.assertEqual(row["pair_coverage_at_50"], coverage)
                self.assertEqual(row["document_pair_count"], 4)
        for k, neg in ((49, negatives), (50, set())):
            row = metrics_for_ranking(["p"], positives, k, negatives=neg)
            self.assertIsNone(row["pair_acc_at_50"])
            self.assertIsNone(row["pair_coverage_at_50"])

    def test_pairwise_query_weighting_and_offline_reports(self):
        self.data.labels.negative["a"] = {"3"}
        self.export([("a", "1", 1, None), ("a", "2", 2, None), ("b", "1", 1, None)])
        states = [query_state("a", 2), query_state("b", 1), query_state("c", 0)]
        report = finish_run(self.run, self.data, "test", self.ids, 50, states=states)
        groups = {row["group"]: row for row in report["summary"]}
        overall, diag = groups["overall"], report["diagnostics"][0]
        # a wins both pairs. b loses one and ties two. c has no explicit negatives.
        self.assertEqual(overall["query_count"], 3)
        for row in (overall, diag):
            self.assertEqual(row["pair_query_count"], 2)
            self.assertEqual(row["document_pair_count"], 5)
        self.assertAlmostEqual(overall["pair_acc_at_50"], (1 + 1/3) / 2)
        self.assertAlmostEqual(diag["pair_coverage_at_50"], (1 + 1/3) / 2)
        self.assertAlmostEqual(groups["Q2"]["pair_acc_at_50"], 1/3)
        self.assertIsNone(groups["with_negation"]["pair_acc_at_50"])
        self.assertNotIn("pair_coverage_at_50", overall)
        output = self.root / "paired"
        recompute([self.run], self.data, output)
        with (output / "comparison.csv").open(encoding="utf-8-sig") as f:
            saved = next(csv.DictReader(f))
        self.assertEqual(float(saved["pair_acc_at_50"]), overall["pair_acc_at_50"])
        self.assertEqual(float(saved["pair_coverage_at_50"]), diag["pair_coverage_at_50"])
        self.assertEqual(saved["pair_query_count"], "2")
        self.assertEqual(saved["document_pair_count"], "5")
        self.assertEqual(saved["pair_count"], "2")  # cross-query contrast pairs
        subset = score_saved(self.run, self.data, self.root / "q2", templates=["Q2"])
        self.assertEqual(subset["diagnostics"][0]["pair_query_count"], 1)
        self.assertAlmostEqual(subset["summary"][0]["pair_acc_at_50"], 1/3)

    def test_pairwise_valid_empty_vs_failed(self):
        self.data.labels.negative["a"] = {"3"}
        self.export([("b", "3", 1, None)])
        states = [query_state("a", 0), query_state("b", 1, status="failed")]
        report = finish_run(self.run, self.data, "test", ["a", "b"], 50, states=states)
        groups = {row["group"]: row for row in report["summary"]}
        self.assertEqual(groups["Q1"]["pair_acc_at_50"], 0.5)
        self.assertEqual(groups["Q2"]["pair_acc_at_50"], 0)
        self.assertEqual(groups["overall"]["pair_acc_at_50"], 0.25)
        self.assertEqual(report["diagnostics"][0]["pair_coverage_at_50"], 0)
        self.assertEqual(report["diagnostics"][0]["failure_rate"], 0.5)

    def test_pair_macro_coverage_clipping_and_scope(self):
        rankings = {"a": ["1"], "b": ["4"] + ["x"] * 9 + ["1"], "c": []}
        scores, details = evaluate_contrasts(rankings, self.data.labels, 50)
        self.assertEqual([row["pair_id"] for row in details], ["p", "q"])
        self.assertAlmostEqual(scores[0]["pmrr"], ((10/11)/2 - 10/11)/2)
        self.assertEqual(scores[0]["coverage"], 2/3)
        self.assertEqual(scores[1]["transitions"], 2)
        self.assertEqual(scores[3]["pair_count"], 0)
        self.assertIsNone(scores[3]["coverage"])
        self.assertIsNone(scores[8]["pmrr"])
        failed, details = evaluate_contrasts(rankings, self.data.labels, 50, ["p"], {"b"})
        self.assertEqual(failed[0]["pmrr"], 0)
        self.assertEqual(details[0]["pmrr_at_50"], 0)
        empty, details = evaluate_contrasts(rankings, self.data.labels, 50, [])
        self.assertIsNone(empty[0]["pmrr"])
        self.assertEqual(details, [])

    def test_directional_hits_use_all_witnesses_and_label_direction(self):
        # Reverse the pair endpoints. The true/false sides still come from the witness.
        self.data.labels.pairs["q"].update(query_a="b", query_b="c")
        rankings = {"a": ["1"], "b": ["1", "4"], "c": []}
        rows, _ = evaluate_contrasts(rankings, self.data.labels, 1000)
        at50 = {r["contrast_type"]: r for r in rows if r["k"] == 50}
        # One hit on both sides, one miss on both sides, one negative-only hit.
        self.assertEqual(at50["overall"]["positive_hit"], 1/3)
        self.assertEqual(at50["overall"]["negative_hit"], 2/3)
        self.assertEqual(at50["overall"]["coverage"], 2/3)
        self.assertEqual(at50["logic"]["positive_hit"], 0.5)
        self.assertEqual(at50["replace"]["negative_hit"], 1)
        self.assertIsNone(at50["add_remove"]["negative_hit"])
        for row in rows:
            if row["k"] != 50:
                self.assertIsNone(row["positive_hit"])
                self.assertIsNone(row["negative_hit"])

    def test_hit_cutoff_and_requested_depth(self):
        docs = [str(i) for i in range(3, 52)] + ["1", "2"]
        rankings = {"a": docs, "b": docs[:-2] + ["2", "1"]}
        rows, _ = evaluate_contrasts(rankings, self.data.labels, 1000)
        row = rows[4]
        self.assertEqual(row["positive_hit"], 0.5)
        self.assertEqual(row["negative_hit"], 0.5)
        self.assertEqual(row["coverage"], 1)
        rows, _ = evaluate_contrasts({"a": ["1"], "b": ["2"]}, self.data.labels, 20)
        shallow = rows[4]
        self.assertIsNone(shallow["positive_hit"])
        self.assertIsNone(shallow["negative_hit"])

    def test_offline_hits_from_saved_rankings(self):
        self.export([("a", "1", 1, None), ("b", "4", 1, None)])
        states = [query_state("a", 1), query_state("b", 1), query_state("c", 0)]
        finish_run(self.run, self.data, "test", self.ids, 50, states=states, pair_ids=["p"])
        output = self.root / "offline"
        recompute(discover([self.run / "ranking.parquet"]), self.data, output)
        with (output / "comparison.csv").open(encoding="utf-8-sig") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(float(row["positive_hit_at_50"]), 0.5)
        self.assertEqual(float(row["negative_hit_at_50"]), 0)
        self.assertNotIn("positive_hit_at_10", row)
        with (output / "run-001/contrast.csv").open(encoding="utf-8-sig") as stream:
            group = next(r for r in csv.DictReader(stream) if r["k"] == "50" and r["contrast_type"] == "logic")
        self.assertEqual(group["positive_hit"], row["positive_hit_at_50"])
        self.assertEqual(group["negative_hit"], row["negative_hit_at_50"])
        with (output / "run-001/per_pair.csv").open(encoding="utf-8-sig") as stream:
            pair, = csv.DictReader(stream)
        self.assertEqual(pair["pair_id"], "p")
        self.assertEqual(pair["positive_hit_at_50"], row["positive_hit_at_50"])
        self.assertEqual(pair["pmrr_at_1000"], "")

    def test_reject_invalid_ranks_scores_states_and_hashes(self):
        states = [query_state("a", 2)]
        for bad in [("a", "1", 2, None), ("a", "2", 1, None), ("b", "2", 2, None),
                    ("a", "2", 3, None), ("a", "2", 2, float("nan")), ("a", "unknown", 2, None)]:
            with self.subTest(row=bad), self.assertRaises(ValueError):
                self.export([("a", "1", 1, None), bad])
                finish_run(self.run, self.data, "test", ["a"], 50, states=states)
        self.export([])
        for rows in ([], [query_state("a", 0)] * 2, [query_state("a", 1)], [query_state("a", 0, status="running")]):
            with self.assertRaises(ValueError):
                finish_run(self.run, self.data, "test", ["a"], 50, states=rows)
        report = finish_run(self.run, self.data, "test", ["a"], 50, states=[query_state("a", 0, status="failed")])
        self.assertTrue(report["diagnostics"][0]["run_failed"])
        self.export([("a", "1", 1, None)])
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            score_saved(self.run, self.data, self.root / "invalid")

    def test_reranker_preserves_frozen_pool_and_fallback(self):
        from zhquest.methods.base import MethodInput
        from zhquest.methods.rerank.core import run_pool
        from types import SimpleNamespace
        pool = {"a": [[str(i), -i] for i in range(2, 52)]}
        config = {"dataset_sha256": "test", "query_ids": ["a"], "top_k": 50, "base_system": "bm25",
                  "candidate_sha256": digest(pool)}
        atomic_json(self.root / "candidates.json", {"settings": config, "candidates": pool})
        scorer = SimpleNamespace(info={}, score=lambda *args: (None, {"fallback": "invalid_parse"}))
        inputs = MethodInput.for_candidates(self.data.queries[:1], self.data.corpus, pool)
        run_pool("nsir", scorer, self.run, inputs, self.data, config)
        stats = json.loads((self.run / "report.json").read_text())["diagnostics"][0]
        self.assertEqual(stats["candidate_recall"], 0.5)
        self.assertEqual(stats["pool_ndcg_at_50"], 1)
        self.assertEqual(stats["fallback_rate"], 1)
        self.data.labels.negative["a"] = {"51"}
        self.export([])
        failed = finish_run(self.run, self.data, "nsir", ["a"], 50, candidate_sha256=digest(pool),
                            states=[query_state("a", 0, status="failed")])
        self.assertEqual(failed["summary"][0]["pair_acc_at_50"], 0)
        self.assertEqual(failed["diagnostics"][0]["pair_coverage_at_50"], 0)
        self.assertEqual(failed["diagnostics"][0]["candidate_recall"], 0.5)
        self.assertIsNone(pool_metrics(["z"], {"x"}, ["z"], 1)["pool_ndcg_at_10"])
        with self.assertRaises(ValueError):
            pool_metrics(["z"], {"x"}, ["x"], 1)
        self.export([("a", str(i), 52-i, None) for i in range(2, 52)])
        with self.assertRaisesRegex(ValueError, "Fallback"):
            finish_run(self.run, self.data, "nsir", ["a"], 50, candidate_sha256=digest(pool),
                       states=[query_state("a", 50, fallback=True)])

    def test_batch_templates_atomic_output_and_pair_selection(self):
        for folder in (self.run, self.root / "agent"):
            folder.mkdir(exist_ok=True)
            self.export([], folder)
            finish_run(folder, self.data, "abseeker", self.ids, 50, pair_ids=["p"], mode="replay",
                       states=[query_state(q, 0) for q in self.ids])
        folders = discover([self.root, self.run / "ranking.parquet"])
        self.assertEqual(len(folders), 2)
        output = self.root / "reports"
        with self.assertRaises(ValueError):
            recompute(folders, self.data, output, ["Q3"])
        self.assertFalse(output.exists())
        recompute(folders, self.data, output, ["Q2"])
        with (output / "comparison.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["pair_count"] for r in rows], ["0", "0"])
        with (output / "run-001/per_pair.csv").open(encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            self.assertIn("transition_count", reader.fieldnames)
            self.assertEqual(list(reader), [])
        self.assertEqual(rows[0]["positive_hit_at_50"], "")
        self.assertEqual(rows[0]["negative_hit_at_50"], "")
        self.assertEqual(rows[0]["query_count"], "2")
        self.assertEqual(rows[0]["mode"], "replay")
        table = (output / "RESULTS.md").read_text()
        self.assertIn("replay · 2 题 · 0 对照题对", table)
        self.assertIn("[run-001](run-001/per_query.csv)", table)
        self.assertIn("PairAcc@50", table)
        self.assertIn("Pair Coverage@50", table)
        self.assertNotIn("### 组合逻辑理解", table)
        with self.assertRaises(FileExistsError):
            recompute(folders, self.data, output)

    def test_offline_requires_completed_run(self):
        self.export([("a", "1", 1, None)])
        for path in (self.run, self.run / "ranking.parquet"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "missing evaluation.json"):
                discover([path])
        complete = self.root / "complete"
        complete.mkdir()
        self.export([("a", "1", 1, None)], complete)
        finish_run(complete, self.data, "dci-agent-lite", ["a"], 20, states=[query_state("a", 1)])
        folders = discover([self.root])
        self.assertEqual(folders, [complete.resolve()])
        output = self.root / "offline"
        recompute(folders, self.data, output)
        scores = json.loads((output / "run-001/report.json").read_text())["summary"][0]
        self.assertIsNone(scores["recall_at_50"])
        self.assertEqual(scores["recall_at_10"], 0.5)
