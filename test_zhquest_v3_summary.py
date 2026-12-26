import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import summarize_zhquest_v3_base as report
from zhquest.contracts import Dataset, Labels
from run_experiment import evaluate, export_ranking


class UnifiedBaseTests(unittest.TestCase):
    def test_refresh_includes_new_results_and_rejects_incompatible_sources(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            output = root / "report"
            dataset = {"dataset_sha256": "test-sha", "manifest": {}, "corpus_count": 10,
                       "query_count": 1, "qrel_count": 1}
            queries = [{"id": "q"}]
            docs = [f"d{i}" for i in range(1, 11)]
            corpus = [{"id": doc} for doc in docs]
            gold = {"q": {"d1"}}
            metadata = {"q": {"template_id": "Q1", "domain": "book", "has_not": False}}
            ranks = np.arange(10, dtype=np.int32)[None, :]
            _, summary = evaluate(ranks, docs, queries, gold, metadata, requested_k=10)
            settings = {"top_k": 10, "document_format": "title\\ntext", "encoding_version": 2,
                        "models": {"new": {"model_id": "new/model"}}, "bm25": {"k1": 1.2}}
            original = {**settings, "output_dir": "legacy", "systems": ["bm25", "new"], "experiment_id": "legacy"}
            extended = {**settings, "output_dir": "extended", "systems": ["bm25", "new"], "experiment_id": "extended"}

            def save_result(config, name):
                source = root / config["output_dir"]
                folder = source / name
                folder.mkdir(parents=True)
                (source / "config.json").write_text(json.dumps(config))
                (source / "dataset.json").write_text(json.dumps(dataset))
                result = {"system": name, "details": {}, "summary": summary, "source_sha256": "code"}
                (folder / "metrics.json").write_text(json.dumps(result))
                export_ranking(folder / "ranking.parquet", ranks, np.arange(10, 0, -1, dtype=np.float32)[None, :],
                               docs, ["q"])

            save_result(original, "bm25")
            with (patch.object(report, "ROOT", root),
                  patch.object(report, "load_config", side_effect=lambda name: original if name == report.DEFAULT_CONFIG else extended),
                  patch.object(report, "load_dataset", return_value=Dataset(
                      corpus, queries, metadata, Labels(gold, {}, {}, set()), dataset))):
                report.summarize(output)
                self.assertEqual(report.read_json(output / "audit.json")["pending"], ["new"])
                imported = {**original, "output_dir": report.IMPORTED_QWEN,
                            "models": {"new": {"model_id": "new/model", "batch_size": 2}}}
                save_result(imported, "new")
                report.summarize(output)
                sources = report.read_json(output / "audit.json")["completed"]["new"]["validated_sources"]
                self.assertEqual(sources[0]["configured_batch_size"], 2)
                self.assertEqual(sources[0]["metrics"], f"{report.IMPORTED_QWEN}/new/metrics.json")
                save_result(extended, "new")
                report.summarize(output)
                audit = report.read_json(output / "audit.json")
                self.assertEqual(list(audit["completed"]), ["bm25", "new"])
                self.assertEqual(audit["pending"], [])
                with (output / "comparison.csv").open(encoding="utf-8-sig") as handle:
                    self.assertEqual(next(csv.DictReader(handle))["ndcg_at_10"], "100.00")
                self.assertEqual(audit["completed"]["new"]["summary"][0]["ndcg_at_10"], 1.0)
                self.assertEqual(report.percentage_score(0.275), "27.50")
                self.assertEqual(report.percentage_score(0.27565), "27.57")
                self.assertEqual(report.percentage_score(-0.000001), "0.00")
                bad = root / "extended" / "dataset.json"
                bad.write_text(json.dumps({**dataset, "dataset_sha256": "different"}))
                with self.assertRaisesRegex(ValueError, "dataset dataset_sha256 mismatch"):
                    report.summarize(output)
                self.assertEqual(report.read_json(output / "audit.json"), audit)

    def test_rejects_unknown_queries_and_changed_metrics(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "ranking.parquet"
            export_ranking(path, np.array([[0]], dtype=np.int32), np.array([[1]], dtype=np.float32),
                           ["d"], ["wrong-query"])
            with self.assertRaisesRegex(ValueError, "invalid ranking"):
                report.checked_ranks(path, ["q"], ["d"], 1)
        baseline = {"group": "overall", "query_count": 1, **dict.fromkeys(report.METRICS, 1.0)}
        with self.assertRaisesRegex(ValueError, "ndcg_at_10 mismatch"):
            report.verify_metrics("metrics.json", [{**baseline, "ndcg_at_10": 0}], [baseline])
