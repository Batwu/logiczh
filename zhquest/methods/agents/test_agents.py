"""Shared agent host checks without a model endpoint or container."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pyarrow.parquet as pq

from zhquest.contracts import Dataset, Labels
from zhquest.evaluation.evaluator import score_saved
from zhquest.io import atomic_json
from .. import QueryResult, create_method
from ..cache import directory_lock
from . import core
from .dci import runner as dci
from .abseeker_results import evaluate


def fixture():
    docs = [{"id": qid, "title": qid, "text": "正文", "private": True} for qid in ("Q1", "Q2")]
    queries = [{"id": q, "text": "题面", "private": True} for q in ("a", "b")]
    metadata = {q: {"template_id": "Q1", "domain": "film", "has_not": False} for q in ("a", "b")}
    labels = Labels({"a": {"Q1"}, "b": {"Q2"}}, {"a": {"Q2"}, "b": {"Q1"}}, {}, set())
    return Dataset(docs, queries, metadata, labels, {"dataset_sha256": "test", "corpus_ids_sha256": "docs"})


class AgentHostTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.data = fixture()

    def test_shared_selection_exposes_only_text_and_tool_fields(self):
        with patch.object(core, "load_dataset", return_value=self.data):
            samples = []
            for name in ("abseeker", "dci-agent-lite"):
                host = core.AgentRun.load(name, {"dataset_config": "experiment_zhquest_v3.json"})
                self.assertEqual(set(host.corpus[0]), {"id", "title", "text"})
                self.assertEqual(set(host.queries[0]), {"id", "text"})
                samples.append(host.select(self.folder / name, per_template=1))
            self.assertEqual(samples[0], samples[1])
            with self.assertRaises(ValueError):
                host.select(self.folder / name, per_template=2)

    def test_partial_dispatch_resumes_only_missing_and_checks_identity(self):
        store = core.TraceStore(self.folder)
        queries = self.data.queries

        def interrupted(todo):
            yield {"query_id": "b", "status": "invalid_submission"}
            raise RuntimeError("endpoint unavailable")

        with self.assertRaisesRegex(RuntimeError, "endpoint"):
            store.execute(queries, interrupted)
        resume = Mock(return_value=[{"query_id": "a", "status": "completed"}])
        self.assertEqual(store.execute(queries, resume), 1)
        resume.assert_called_once_with([queries[0]])
        self.assertEqual(store.execute(queries, self.fail), 0)
        atomic_json(store.path("a"), {"query_id": "b"})
        with self.assertRaisesRegex(ValueError, "Trace query ID"):
            store.execute(queries, self.fail)

    def test_dci_retry_policy_and_offline_scoring(self):
        store = core.TraceStore(self.folder / "runs", "launch.json")
        queries = self.data.queries
        record = dict(elapsed_seconds=1., turn_count=2, final_text="")
        for qid, status in [("a", "timeout"), ("b", "launcher_error")]:
            atomic_json(store.path(qid), dict(record, query_id=qid, status=status))
        success = dict(record, query_id="b", status="completed", final_text="Relevant Documents\n1. Q2.txt")
        with patch.object(dci, "launch", return_value=success) as launch:
            args = (store.folder, queries, self.folder, "image", {"max_concurrency": 2})
            records = dci.retrieve(*args)
            self.assertEqual(dci.retrieve(*args), records)
            launch.assert_called_once()
            self.assertEqual(launch.call_args.args[1]["id"], "b")
        dci.score_run(self.folder, records, self.data, queries, 50)
        states = pq.read_table(self.folder / "queries.parquet").to_pylist()
        self.assertEqual([(row["query_id"], row["status"], row["returned_count"]) for row in states],
                         [("a", "failed", 0), ("b", "completed", 1)])
        report = score_saved(self.folder, self.data, self.folder / "offline")
        self.assertEqual(report["diagnostics"][0]["failure_rate"], .5)

    def test_abseeker_exploration_and_submission_are_independent(self):
        store = core.TraceStore(self.folder / "traces")
        hit = {"id": "Q1"}
        record = dict(searches=[dict(query="题面", visible=[hit], backend=[hit])], reads=[],
                      input_tokens=2, output_tokens=1, seconds=1., ranking=[])
        atomic_json(store.path("a"), dict(record, query_id="a", status="invalid_submission", exploration_stop="answer"))
        atomic_json(store.path("b"), dict(record, query_id="b", status="empty_submission", exploration_stop="timeout"))
        manifest = dict(queries=["a", "b"], pairs=[], mode="replay", system="bm25")
        evaluate(self.folder, manifest, self.data)
        rows = pq.read_table(self.folder / "queries.parquet").to_pylist()
        self.assertEqual([row["status"] for row in rows], ["completed", "completed", "failed",
                                                          "failed", "failed", "completed"])
        self.assertEqual(rows[-1]["returned_count"], 0)
        report = score_saved(self.folder, self.data, self.folder / "offline")
        self.assertEqual(report["inputs"]["mode"], "replay")
        self.assertEqual(len(report["diagnostics"]), 3)

    def test_route_or_depth_error_keeps_previous_ranking(self):
        path = self.folder / "ranking.parquet"
        path.write_bytes(b"previous")
        for result in (QueryResult("a", [], route="rrf_backend"), QueryResult("a", ["Q1", "Q2"])):
            with self.assertRaises(ValueError):
                core.publish(self.folder, self.data, "dci-agent-lite", ["a"], [result], depth=1)
            self.assertEqual(path.read_bytes(), b"previous")

    def test_prepare_needs_no_service_and_refuses_concurrent_writer(self):
        output = self.folder / "prepared"
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "", "OPENAI_API_KEY": ""}), \
                patch.object(core, "load_dataset", return_value=self.data), \
                patch.object(dci, "cache_dir", return_value=self.folder / "cache"), \
                patch.object(dci, "retrieve", side_effect=AssertionError("unexpected launch")), \
                create_method("dci-agent-lite", mode="prepare", output=output, per_template=1) as method:
            self.assertEqual(method.run(), output.resolve())
            self.assertEqual(len(json.loads((output / "sample.json").read_text())["query_ids"]), 1)
            with directory_lock(output), self.assertRaises(BlockingIOError):
                method.run()
